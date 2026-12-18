"""Preprocessing pipeline for the Cleveland Heart Disease dataset.

All learned preprocessing values (missing-value modes and scaling statistics)
are fitted on the training partition only. The returned feature groups let the
GA turn an original input feature on/off as one unit, including one-hot columns.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


DATA_PATH = Path(__file__).resolve().parent / "data" / "heart.csv"
NUMERIC_FEATURES = {"age", "trestbps", "chol", "thalach", "oldpeak"}


def _read_csv(path: Path):
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        names = list(reader.fieldnames or [])
        rows = list(reader)
    if not names or "num" not in names:
        raise ValueError("Expected the Cleveland dataset with a 'num' target column")
    feature_names = [name for name in names if name != "num"]
    X = np.full((len(rows), len(feature_names)), np.nan, dtype=float)
    y = np.full(len(rows), np.nan, dtype=float)
    for i, row in enumerate(rows):
        for j, name in enumerate(feature_names):
            value = (row.get(name) or "").strip()
            if value and value != "?":
                X[i, j] = float(value)
        target = (row.get("num") or "").strip()
        if target and target != "?":
            y[i] = float(target)
    if np.isnan(y).any():
        raise ValueError("The dataset contains a missing target label")
    return feature_names, X, (y > 0).astype(int)


def _stratified_split(y, seed):
    """Create deterministic 70/15/15 partitions while preserving class ratios."""
    rng = np.random.RandomState(seed)
    train, val, test = [], [], []
    for label in np.unique(y):
        indices = np.flatnonzero(y == label)
        rng.shuffle(indices)
        n_train = int(round(0.70 * len(indices)))
        n_val = int(round(0.15 * len(indices)))
        train.extend(indices[:n_train])
        val.extend(indices[n_train:n_train + n_val])
        test.extend(indices[n_train + n_val:])
    for part in (train, val, test):
        rng.shuffle(part)
    return np.asarray(train), np.asarray(val), np.asarray(test)


def load_heart_data(path=DATA_PATH, seed=42):
    """Return the train/validation/test dictionary consumed by ``main.py``."""
    path = Path(path)
    feature_names, raw_X, y = _read_csv(path)
    train_idx, val_idx, test_idx = _stratified_split(y, seed)

    # Fit imputation on training rows only. Coded categorical columns use the
    # training mode; continuous columns use the training median.
    X = raw_X.copy()
    categorical = []
    for j, name in enumerate(feature_names):
        missing = np.isnan(X[:, j])
        observed_train = X[train_idx, j]
        observed_train = observed_train[~np.isnan(observed_train)]
        if observed_train.size == 0:
            raise ValueError(f"Feature {name!r} is entirely missing in training data")
        if name in NUMERIC_FEATURES:
            fill = float(np.median(observed_train))
        else:
            values, counts = np.unique(observed_train, return_counts=True)
            fill = float(values[np.argmax(counts)])
            categorical.append(j)
        X[missing, j] = fill

    # Fit category levels on the training partition only. An unseen validation
    # or test category is represented by an all-zero block for that source input.
    encoded_parts, groups = [], []
    next_col = 0
    categorical_set = set(categorical)
    for j, name in enumerate(feature_names):
        if j in categorical_set:
            categories = np.unique(X[train_idx, j])
            if categories.size == 0:
                categories = np.unique(X[:, j])
            block = np.column_stack([(X[:, j] == value).astype(float)
                                     for value in categories])
            encoded_parts.append(block)
            groups.append(list(range(next_col, next_col + block.shape[1])))
            next_col += block.shape[1]
        else:
            encoded_parts.append(X[:, j:j + 1])
            groups.append([next_col])
            next_col += 1
    X = np.concatenate(encoded_parts, axis=1)

    # Standardize continuous feature columns using training mean/std.
    for original_j, name in enumerate(feature_names):
        if name not in NUMERIC_FEATURES:
            continue
        col = groups[original_j][0]
        mean = float(X[train_idx, col].mean())
        std = float(X[train_idx, col].std())
        X[:, col] = (X[:, col] - mean) / (std if std > 1e-12 else 1.0)

    return {
        "X_train": X[train_idx], "y_train": y[train_idx],
        "X_val": X[val_idx], "y_val": y[val_idx],
        "X_test": X[test_idx], "y_test": y[test_idx],
        "feature_names": feature_names, "groups": groups,
    }
