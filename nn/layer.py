# One layer of neurons.
#
# Example: a layer with 3 inputs and 2 neurons
#   W has shape (3, 2)   one weight for every input -> neuron connection
#   b has shape (1, 2)   one bias for every neuron
#
#   Z = X @ W + b        weighted sum
#   A = activation(Z)    output of the layer

import numpy as np
from .activations import ACTIVATIONS


class Layer:
    def __init__(self, n_inputs, n_neurons, activation):
        self.activation = activation

        # Start with small random weights (not zeros, or all neurons learn the same thing).
        # He init for relu, Xavier init for the others.
        if activation == "relu":
            std = np.sqrt(2 / n_inputs)
        else:
            std = np.sqrt(2 / (n_inputs + n_neurons))
        self.W = np.random.randn(n_inputs, n_neurons) * std
        self.b = np.zeros((1, n_neurons))

        # Saved during forward(), needed later by backpropagation (M2)
        self.X = None
        self.Z = None
        self.A = None

    def forward(self, X):
        self.X = X
        self.Z = X @ self.W + self.b
        self.A = ACTIVATIONS[self.activation](self.Z)
        return self.A
