# Member 4: Dataset, preprocessing, and experiments

## Dataset and task

The project uses the Cleveland subset of the UCI Heart Disease dataset. The local
CSV has 303 patient records, 13 input features, and the `num` target. We formulate
the task as binary classification: `num = 0` is absence of disease and `num > 0`
is presence. The UCI repository describes the source as a classification dataset
with 303 instances, 13 features, and missing values. Source: [UCI Machine Learning
Repository, Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease).

## Preprocessing

`preprocess.py` creates stratified train, validation, and test partitions in a
70/15/15 ratio. The split is deterministic for a supplied seed. Missing continuous
values are filled with the training-set median; missing coded categorical values
are filled with the training-set mode. Numeric measurements are standardized using
only the training-set mean and standard deviation. Categorical inputs are one-hot
encoded. Each original input remains one GA feature group, so a chromosome either
keeps or removes the complete one-hot group. The resulting model input has 28
columns representing the original 13 features.

The GA scores candidate networks using validation accuracy with the existing
feature-count penalty. The test partition is not used for fitness or model choice.

## Comparison design

The baseline is a fixed one-hidden-layer neural network with 16 ReLU units, softmax
output, learning rate 0.01, batch size 16, and 100 epochs. The hybrid model uses the
existing GA search over architecture, activation, learning rate, batch size, epoch
count, and original-feature selection. Each method uses the same seeded data split
within a run. Three seeds are used. We report test accuracy, precision, recall, F1,
and the number of original features selected by the GA.

The dataset is small, so three holdout runs provide a comparison for this course
project rather than a broad claim about clinical performance. The test results
remain separate from the GA's validation-based search.
The baseline is one fixed configuration, not a separately tuned baseline, and the
GA is given an additional search budget. Interpret this as a comparison of the
current GA workflow against this fixed reference model, not as proof that every GA
configuration is better or worse than every neural network.

## Results

See `../results/experiment_results.csv` for each run and
`../results/experiment_summary.json` for means and standard deviations. The figures
are in `screenshots/`.

| Test metric | Fixed NN mean ± SD | GA-tuned NN mean ± SD |
|---|---:|---:|
| Accuracy | 82.96% ± 1.28 pp | 81.48% ± 8.98 pp |
| Precision | 80.34% ± 1.86 pp | 84.85% ± 9.23 pp |
| Recall | 84.13% ± 2.75 pp | 73.02% ± 11.98 pp |
| F1 | 82.16% ± 1.42 pp | 78.45% ± 10.87 pp |

The GA improved accuracy for seed 2 and was below the baseline for seeds 1 and 3.
Its mean accuracy was 1.48 percentage points lower. The three-run results do not
show a consistent generalization improvement, and the GA scores vary more across
these small test partitions.

## Reproduction

From the project directory, run:

```text
python experiments.py --population 20 --generations 20 --seeds 1 2 3
```

This writes run logs and model snapshots to `results/runs/`, the comparison table
to `results/experiment_results.csv`, and figures to `report/screenshots/`.
