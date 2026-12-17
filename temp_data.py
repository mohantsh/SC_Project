# TEMPORARY data loader so the GA can run now.
# M4 replaces this with preprocess.py (cleaning, encoding, scaling, split).
# main.py only needs: X_train, y_train, X_val, y_val, X_test, y_test, feature_names
# (and optionally `groups` if M4 one-hot encodes features).
#
# What it does (kept minimal on purpose):
#   - UCI Heart Disease (Cleveland), 303 patients, 13 features
#   - "?" -> most common value of the column
#   - target: 0 = healthy, 1..4 -> 1 = disease
#   - random 70/15/15 split, then (x - mean) / std with TRAIN mean/std

import os
import numpy as np

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "heart.csv")


def load_data(path=PATH, seed=42):
    with open(path) as f:
        names = f.readline().strip().split(",")[:-1]
    table = np.genfromtxt(path, delimiter=",", skip_header=1,
                          missing_values="?", filling_values=np.nan)
    X, y = table[:, :-1], (table[:, -1] > 0).astype(int)

    for j in range(X.shape[1]):                       # fill missing values
        col = X[:, j]
        values, counts = np.unique(col[~np.isnan(col)], return_counts=True)
        col[np.isnan(col)] = values[np.argmax(counts)]

    idx = np.random.RandomState(seed).permutation(len(y))
    n_train, n_val = int(0.70 * len(y)), int(0.15 * len(y))
    tr, va, te = idx[:n_train], idx[n_train:n_train + n_val], idx[n_train + n_val:]

    mean, std = X[tr].mean(axis=0), X[tr].std(axis=0) + 1e-8
    X = (X - mean) / std
    return {"X_train": X[tr], "y_train": y[tr], "X_val": X[va], "y_val": y[va],
            "X_test": X[te], "y_test": y[te], "feature_names": names}
