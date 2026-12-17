# SC Project: Hybrid Soft Computing System

Neural network from scratch (Part 1) + Genetic Algorithm that tunes it (Part 2).
Python + NumPy only.

## Files

```
nn/config.py       all settings (layer sizes, activations, learning rate...)   M1
nn/activations.py  relu, sigmoid, tanh, softmax + their derivatives             M1
nn/layer.py        one layer:  Z = X @ W + b,  A = activation(Z)                M1
nn/network.py      list of layers + forward()                                   M1
                   backward, train, evaluate, predict, save, load (to do)       M2
ga/                GA toolbox: Python port of our Assignment 1 C++ toolbox     M3
                   chromosome, config, representation, population,
                   selection, crossover, mutation, replacement, algorithm
neuro_ga.py        chromosome <-> NN settings + feature mask, fitness, repair  M3
main.py            GA tunes the NN end to end, saves best model                 M3
temp_data.py       TEMPORARY Heart Disease loader until M4's preprocess.py      M3
data/heart.csv     UCI Heart Disease (Cleveland), 303 patients, 13 features
report/            report drafts
demo_m1.py         small example you can run
tests/             simple checks
```

## Run

```
pip install -r requirements.txt
python demo_m1.py
python tests/test_m1_forward.py
python tests/test_m3_ga.py
python main.py                     # GA tunes the NN (about 15 seconds)
```

## How the other parts connect

- **M2 (training):** after `net.forward(X)`, every layer keeps `layer.X`, `layer.Z`, `layer.A`.
  Use `DERIVATIVES[layer.activation](layer.Z)` from `nn/activations.py` in backprop.
  With softmax + cross-entropy, the output error is `prediction - true_label`.
  For save/load use `config.to_dict()`, `Config.from_dict()`, `net.get_weights()`, `net.set_weights()`.
- **M3 (GA):** turn a chromosome into settings and build a network:
  `Network(Config(layer_sizes=[n_features, 16, n_classes], hidden_activation="tanh", learning_rate=0.1))`
- **M4 (data):** first number in `layer_sizes` = number of features, last number = number of classes.

## Hybrid system (M3)

GA = Python port of our Assignment 1 toolbox (same classes as the C++ version).
One chromosome = 7 hyperparameter genes + 1 bit per feature:

```
layers  n1  n2  activation  lr  batch  epochs | f1 f2 ... f13
```

Fitness = validation accuracy - 0.02 x (share of features used).
Operators: tournament selection, 2-point crossover, random-reset mutation,
generational replacement with 2 elites. An all-zero feature mask is infeasible
and gets repaired (one feature switched back on).

**For M4:** replace `temp_data.load_data` in `main.py` with your loader. It must return
a dict with `X_train, y_train, X_val, y_val, X_test, y_test, feature_names`.
If you one-hot encode, also return `groups` (columns of each original feature),
so the GA drops a whole feature at once. The GA writes `results/ga_best.json`
(config + feature mask) for the experiments.
