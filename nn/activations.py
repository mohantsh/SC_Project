# Activation functions and their derivatives.
#
# Example with z = [-2, 0, 3]:
#   relu(z)    = [0, 0, 3]
#   sigmoid(z) = [0.12, 0.5, 0.95]
#   tanh(z)    = [-0.96, 0, 0.995]
#   softmax(z) = [0.006, 0.047, 0.946]   (adds up to 1 = probabilities)
#
# The derivatives are used in backpropagation (M2).

import numpy as np
import json



def relu(z):
    return np.maximum(0, z)

def relu_derivative(z):
    return (z > 0).astype(float)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def sigmoid_derivative(z):
    s = sigmoid(z)
    return s * (1 - s)


def tanh(z):
    return np.tanh(z)

def tanh_derivative(z):
    return 1 - np.tanh(z) ** 2


def linear(z):
    return z

def linear_derivative(z):
    return np.ones_like(z)


def softmax(z):
    # subtract the max of each row so exp() never gets too big (same result)
    e = np.exp(z - np.max(z, axis=1, keepdims=True))
    return e / np.sum(e, axis=1, keepdims=True)
# softmax has no derivative function here: with cross-entropy loss,
# the output error is simply (prediction - true_label).


# --- Activation Functions & Derivatives ---
def relu(z):
    return np.maximum(0.0, z)

def relu_derivative(z):
    return (z > 0).astype(float)

def sigmoid(z):
    z_clipped = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z_clipped))

def sigmoid_derivative(z):
    s = sigmoid(z)
    return s * (1.0 - s)

def tanh(z):
    return np.tanh(z)

def tanh_derivative(z):
    t = np.tanh(z)
    return 1.0 - t ** 2

def softmax(z):
    z_shifted = z - np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(z_shifted)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)

ACTIVATIONS = {
    "relu": (relu, relu_derivative),
    "sigmoid": (sigmoid, sigmoid_derivative),
    "tanh": (tanh, tanh_derivative),
    "softmax": (softmax, None),
    "linear": (lambda z: z, lambda z: np.ones_like(z)),
}


# --- Loss Functions & Derivatives ---
def mse_loss(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)

def mse_derivative(y_true, y_pred):
    n = y_true.shape[0]
    return (2.0 / (n * y_true.shape[1])) * (y_pred - y_true)

def cross_entropy_loss(y_true, y_pred, eps=1e-12):
    y_pred_clipped = np.clip(y_pred, eps, 1.0 - eps)
    n = y_true.shape[0]
    return -np.sum(y_true * np.log(y_pred_clipped)) / n

def cross_entropy_softmax_derivative(y_true, y_pred):
    # Combined gradient dL/dZ for Softmax + Cross-Entropy
    n = y_true.shape[0]
    return (y_pred - y_true) / n


# Look up a function by its name, e.g. ACTIVATIONS["relu"]
ACTIVATIONS = {
    "relu": relu,
    "sigmoid": sigmoid,
    "tanh": tanh,
    "linear": linear,
    "softmax": softmax,
}

DERIVATIVES = {
    "relu": relu_derivative,
    "sigmoid": sigmoid_derivative,
    "tanh": tanh_derivative,
    "linear": linear_derivative,
}
