# M3 report section: the GA and the hybrid system (draft)

## Why a genetic algorithm fits this problem

Training the network with backpropagation finds good **weights**, but it cannot choose
its own **settings**: how many layers and neurons, which activation, the learning rate,
the batch size, the number of epochs, and which input features to use. These choices:

- are **discrete** (8 or 16 neurons, relu or tanh, feature on or off), so there is no
  gradient to follow;
- **interact** (a good learning rate depends on the batch size and activation);
- form a big search space: 2 × 4 × 4 × 3 × 5 × 4 × 3 × 2^13 ≈ 47 million combinations,
  too many to try them all.

A GA only needs a score for each candidate, which the network gives us (validation
accuracy). It searches many candidates in parallel and combines good parts of
different solutions through crossover. This makes it a good fit for tuning the NN.

## Integration strategy: auxiliary

The GA **supports** the neural network: it never makes predictions itself. It searches
for the settings and features, and the final predictions come from the network it picks.

## The GA toolbox

We reuse our Assignment 1 GA toolbox. It was written in C++, and the neural network is
in Python, so we ported it to Python (`ga/` package) with the same design:

| C++ (Assignment 1) | Python (`ga/`) |
|---|---|
| `Chromosome.h`, `isBetter` | `chromosome.py` |
| `Config.h` (`GAConfig`, defaults) | `config.py` |
| `Representation.h` (binary, integer, float) | `representation.py` |
| `Population.h` | `population.py` |
| `TournamentSelection`, `RouletteWheelSelection` | `selection.py` |
| `MultiPointCrossover`, `OrderCrossover` | `crossover.py` |
| `Swap`, `Insertion`, `InversionMutation` | `mutation.py` |
| `GenerationalReplacement`, `SteadyStateReplacement` | `replacement.py` |
| `GeneticAlgorithm.h` (loop, penalty, repair) | `algorithm.py` |

One operator is new: **RandomResetMutation**. The Assignment 1 mutations move genes
around inside a permutation (for CVRP routes). In our chromosome each position means
something different (gene 3 is the activation, gene 4 the learning rate), so moving
genes makes no sense. Random reset gives a gene a new random value within its bounds.

## Chromosome design

Integer chromosome of 7 + 13 = 20 genes:

| Gene | Meaning | Options (the gene is the index) |
|---|---|---|
| 0 | hidden layers | 1, 2 |
| 1 | neurons in layer 1 | 4, 8, 16, 32 |
| 2 | neurons in layer 2 | 4, 8, 16, 32 (ignored with 1 layer) |
| 3 | activation | relu, sigmoid, tanh |
| 4 | learning rate | 0.001, 0.01, 0.05, 0.1, 0.3 |
| 5 | batch size | 8, 16, 32, 64 |
| 6 | epochs | 20, 50, 100 |
| 7-19 | feature mask | 0 = drop the feature, 1 = use it |

Storing an index instead of the real value means every gene stays inside its bounds
after crossover and mutation, so every chromosome decodes into a network we can build.

`neuro_ga.decode()` turns genes into the NN's `Config` (from M1) and a list of input
columns. Example: `[1, 0, 0, 1, 4, 3, 1, ...]` → 2 hidden layers of 4 neurons, sigmoid,
learning rate 0.3, batch 64, 50 epochs.

## Fitness and constraint handling

```
fitness = validation accuracy - 0.02 × (features used / 13)
```

- The network is trained on the **training** set and scored on the **validation** set.
  The test set is never seen by the GA, so the final test score is fair.
- The small feature penalty means that when two networks have the same accuracy, the
  one that needs fewer patient measurements wins.
- Results are cached: if the same chromosome appears again, it is not retrained.
- **Infeasible solution:** a mask with every feature off (nothing to train on). The
  toolbox's repair hook switches one random feature back on. Anything still infeasible
  would get the toolbox's penalty of -10^9.

## GA settings

| Setting | Value | Why |
|---|---|---|
| Population | 30 | enough variety; each network trains in about 0.04 s |
| Generations | 30, stop after 10 without improvement | the best usually settles by generation 15 |
| Selection | tournament, size 3 | simple, works with any fitness values |
| Crossover | 2-point, rate 0.9 | mixes the settings part and the feature part |
| Mutation | random reset, rate 0.3 | keeps exploring new values |
| Replacement | generational, 2 elites | the best two are never lost |

## System flow

```
 Heart Disease data ──> preprocess (M4) ──> train / validation / test
                                                 │
        ┌────────────────────────────────────────┘
        ▼
 ┌─────────────── GA (ga/) ───────────────┐
 │ random population of 30 chromosomes     │
 │        │                                │
 │        ▼                                │       ┌──────── NN (nn/) ─────────┐
 │  for each chromosome:  decode ──────────┼──────>│ build Network(Config)      │
 │                                         │       │ train on TRAIN (backprop)  │
 │  fitness <── validation accuracy <──────┼───────│ evaluate on VALIDATION     │
 │        │                                │       └────────────────────────────┘
 │  selection → crossover → mutation       │
 │  → replacement (keep 2 best)            │
 │  repeat until 30 generations / no gain  │
 └────────┬────────────────────────────────┘
          ▼
 best chromosome → final network → TEST accuracy → save model (JSON)
```

## Example run (`python main.py`, seed 1)

- 21 generations (stopped after 10 without improvement), 318 networks trained, about 12 s
- Best: 2 hidden layers [4, 4], sigmoid, lr 0.3, batch 64, 50 epochs
- Features kept (6 of 13): `cp, thalach, exang, slope, ca, thal`
- Validation accuracy 0.889, **test accuracy 0.848**
- Fitness curve: `results/ga_history.png`

The GA kept chest-pain type, maximum heart rate, exercise-induced angina, ST slope,
vessel count and thallium result. It dropped age, sex, blood pressure, cholesterol,
fasting blood sugar, resting ECG and `oldpeak`, with no loss in accuracy.

Note: this run uses `temp_data.py` (a minimal loader). The numbers will change once
M4's `preprocess.py` is plugged in.
