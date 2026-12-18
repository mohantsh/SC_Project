# Hybrid Soft Computing System

Neural Network with Genetic Algorithm Optimization · Course Project · Fall 2026

## Abstract

This project builds a feed-forward neural network from scratch and connects it to a Genetic Algorithm (GA). The network learns model weights with backpropagation. The GA searches discrete architecture and training choices and selects groups of input features. Across three paired splits, the fixed baseline mean test accuracy was 83.0% ± 1.3 pp; the GA-tuned model achieved 81.5% ± 9.0 pp. The GA did not improve the mean test accuracy in this experiment.

## Problem and dataset

The task is binary classification on the Cleveland subset of the UCI Heart Disease dataset: 303 records, 13 original inputs, and a target mapped to absence (`num=0`) or presence (`num>0`). UCI identifies it as a classification dataset and notes missing values. Source: [UCI Machine Learning Repository: Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease).

Each seed creates stratified training, validation, and test partitions of 212, 46, and 45 records. Continuous missing values use the training median; categorical missing values use the training mode. Continuous measurements use training-only standardization. Categorical inputs are one-hot encoded to 28 model columns, grouped under their 13 original features for GA feature selection. The validation set determines GA fitness. The test set is held out from model search.

## Model and GA

The NumPy neural network uses affine layers, hidden ReLU/sigmoid/tanh activations, softmax output, mini-batch gradient descent, and backpropagation with cross-entropy. It supports evaluation, prediction, and JSON save/load.

The GA reuses the design of the Assignment 1 C++ toolbox, ported to Python. Its integer chromosome encodes architecture, activation, learning rate, batch size, epoch count, and a binary mask over the 13 original features. Operators are tournament selection, two-point crossover, random-reset mutation, generational replacement, and two elites. Fitness is validation accuracy minus 0.02 times the share of original features selected. The neural network performs prediction; GA searches its settings.

## Results

The fixed baseline uses one hidden layer with 16 ReLU units, learning rate 0.01, batch size 16, and 100 epochs. GA settings: population 20, at most 20 generations.

| Seed | Baseline accuracy | GA accuracy | Baseline F1 | GA F1 | GA features |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.822 | 0.733 | 0.810 | 0.684 | 5/13 |
| 2 | 0.844 | 0.911 | 0.837 | 0.900 | 8/13 |
| 3 | 0.822 | 0.800 | 0.818 | 0.769 | 7/13 |

| Metric | Fixed NN mean ± SD | GA-tuned NN mean ± SD |
|---|---:|---:|
| Test accuracy | 83.0% ± 1.3 pp | 81.5% ± 9.0 pp |
| Test precision | 80.3% ± 1.9 pp | 84.8% ± 9.2 pp |
| Test recall | 84.1% ± 2.7 pp | 73.0% ± 12.0 pp |
| Test F1 | 82.2% ± 1.4 pp | 78.4% ± 10.9 pp |

![Test accuracy across splits](screenshots/test_accuracy_comparison.svg)

![GA feature selections](screenshots/ga_feature_selection.svg)

![Hybrid architecture](screenshots/hybrid_architecture.svg)

![Baseline training loss, seed 1](screenshots/nn_training_loss_seed_1.svg)

The GA improved accuracy in one split and scored below the baseline in two. Its mean accuracy was 1.5 percentage points lower, with higher variation. The results do not support a claim of consistent improvement. The dataset and test sets are small, and three runs are limited evidence; stronger evaluation would require more repeated stratified splits or nested cross-validation. The baseline is one fixed configuration rather than a separately tuned model, while the GA receives an additional search budget.

## Conclusion

The project demonstrates an integrated GA and neural-network workflow. In the current comparison, a fixed network performed slightly better on average and more consistently. All per-run outputs are retained in `results/` for review and reproduction.

## Team task split

| Member | Assigned work |
|---|---|
| M1 | Network architecture, configuration, initialization, forward propagation and activations |
| M2 | Backpropagation, losses, training, evaluation, prediction, saving/loading and gradient check |
| M3 | Adapt the Assignment 1 GA toolbox, encode settings/features, define fitness/operators and integrate the hybrid |
| M4 | Select the application/dataset, preprocess and split data, compare plain and GA-tuned NN, prepare screenshots, assemble report/appendix and ZIP |
| All | Understand the complete implementation and provide an AI-use entry |

## AI-use disclosure

### Initial M4 plan before implementation assistance

The team task split assigned M4 to choose and justify the dataset, preprocess it, create training/validation/test splits, compare the plain NN with the GA-tuned NN, capture runs, assemble report sections, collect AI-use entries, and package the submission. The project already contained the Cleveland Heart Disease CSV and a temporary loader, so the implementation plan was to replace that loader and keep the expected data interface.

### M4 AI use and prompts

AI assistance was used incrementally to interpret the assigned M4 tasks, implement the preprocessing and comparison workflow, review data leakage and results, and assemble the report. The English translations of prompts used in this conversation are: “How can we do this work?”; “Please complete these M4 tasks”; “Review the work and verify that everything is correct”; and “Try exporting the PDF again, omit the footer, and follow the project requirements and task split.” The original Arabic wording is in `ai_usage_appendix_m4.md`.

M1, M2 and M3 should each add their own initial design, AI-use description, and actual prompts. Do not submit this appendix as complete until those entries are collected.

Reproduce with: `python experiments.py --population 20 --generations 20 --seeds 1 2 3`.
