"""Weight initialization (M1).

Why not start all weights at 0? Every neuron in a layer would compute the same
thing and get the same gradient, so they would never become different.
Small random numbers break that symmetry.

Example for a layer with 4 inputs and 8 neurons (W has shape 4 x 8):
    xavier: std = sqrt(2 / (4 + 8)) = 0.41   good for sigmoid / tanh
    he:     std = sqrt(2 / 4)       = 0.71   good for relu (relu zeroes half the values)
"""
import numpy as np


def zeros(n_in, n_out, rng):
    return np.zeros((n_in, n_out))


def random_small(n_in, n_out, rng):
    return rng.normal(0.0, 0.01, size=(n_in, n_out))


def xavier(n_in, n_out, rng):
    std = np.sqrt(2.0 / (n_in + n_out))
    return rng.normal(0.0, std, size=(n_in, n_out))


def he(n_in, n_out, rng):
    std = np.sqrt(2.0 / n_in)
    return rng.normal(0.0, std, size=(n_in, n_out))


INITIALIZERS = {
    "zeros": zeros,
    "random": random_small,
    "xavier": xavier,
    "he": he,
}


def get_initializer(name):
    if name not in INITIALIZERS:
        raise ValueError(f"unknown initializer '{name}', choose from {list(INITIALIZERS)}")
    return INITIALIZERS[name]
