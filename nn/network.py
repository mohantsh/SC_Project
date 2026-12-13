# The neural network: a list of layers.
#
# Example: Config(layer_sizes=[4, 8, 3]) builds 2 layers:
#   Layer 1:  4 -> 8   (hidden, relu)
#   Layer 2:  8 -> 3   (output, softmax)
#
# forward(X) passes X through layer 1, then layer 2.

import numpy as np
from .config import Config
from .layer import Layer


class Network:
    def __init__(self, config):
        self.config = config
        np.random.seed(config.seed)

        self.layers = []
        sizes = config.layer_sizes
        for i in range(len(sizes) - 1):
            is_last = (i == len(sizes) - 2)
            if is_last:
                activation = config.output_activation
            else:
                activation = config.hidden_activation
            self.layers.append(Layer(sizes[i], sizes[i + 1], activation))

    def forward(self, X):
        A = np.array(X, dtype=float)
        for layer in self.layers:
            A = layer.forward(A)
        return A

    def summary(self):
        print("Network:", " -> ".join(str(n) for n in self.config.layer_sizes))
        for i, layer in enumerate(self.layers, start=1):
            n_in, n_out = layer.W.shape
            print(f"  Layer {i}: {n_in} -> {n_out}, {layer.activation}")

    # ----- Weights as plain lists (for save/load in JSON) -----
    def get_weights(self):
        return [{"W": layer.W.tolist(), "b": layer.b.tolist()} for layer in self.layers]

    def set_weights(self, weights):
        for layer, w in zip(self.layers, weights):
            layer.W = np.array(w["W"])
            layer.b = np.array(w["b"])

    # ----- M2: training side (to do) -----
    def backward(self, y_true):
        raise NotImplementedError("M2: backpropagation")

    def train(self, X_train, y_train, X_val, y_val):
        raise NotImplementedError("M2: training loop, return validation accuracy")

    def evaluate(self, X, y):
        raise NotImplementedError("M2: return loss and accuracy")

    def predict(self, X):
        raise NotImplementedError("M2: return predicted classes")

    def save(self, path):
        raise NotImplementedError("M2: save config + weights to JSON")

    @staticmethod
    def load(path):
        raise NotImplementedError("M2: load from JSON")
