"""Loss functions used by the neural network (Member 2)."""
import numpy as np


def mse_loss(y_true, y_pred):
    return float(np.mean((y_pred - y_true) ** 2))


def mse_derivative(y_true, y_pred):
    return 2.0 * (y_pred - y_true) / y_true.size


def cross_entropy_loss(y_true, y_pred, eps=1e-12):
    """Categorical cross-entropy. y_true is one-hot encoded."""
    y_pred = np.clip(y_pred, eps, 1.0 - eps)
    return float(-np.sum(y_true * np.log(y_pred)) / y_true.shape[0])


def cross_entropy_derivative(y_true, y_pred):
    """Combined dL/dZ for softmax + categorical cross-entropy."""
    return (y_pred - y_true) / y_true.shape[0]


def get_loss(y_true, y_pred, loss_name):
    if loss_name == "mse":
        return mse_loss(y_true, y_pred)
    if loss_name in ("cross_entropy", "ce"):
        return cross_entropy_loss(y_true, y_pred)
    raise ValueError("loss_name must be 'mse' or 'cross_entropy'")
