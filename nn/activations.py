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
