"""Activation functions (M1).

Each activation has:
  forward(z)    -> a = f(z)        used in forward propagation (M1)
  derivative(z) -> f'(z)           used in backpropagation (M2)

Example with z = [-2, 0, 3]:
    relu    -> [0, 0, 3]
    sigmoid -> [0.12, 0.5, 0.95]
    tanh    -> [-0.96, 0, 0.995]
    softmax -> [0.006, 0.047, 0.946]  (sums to 1, read as class probabilities)
"""
import numpy as np


class Activation:
    name = "base"

    def forward(self, z):
        raise NotImplementedError

    def derivative(self, z):
        raise NotImplementedError


class Linear(Activation):
    name = "linear"

    def forward(self, z):
        return z

    def derivative(self, z):
        return np.ones_like(z)


class Sigmoid(Activation):
    name = "sigmoid"

    def forward(self, z):
        z = np.clip(z, -500, 500)            # avoid overflow in exp
        return 1.0 / (1.0 + np.exp(-z))

    def derivative(self, z):
        s = self.forward(z)
        return s * (1.0 - s)


class Tanh(Activation):
    name = "tanh"

    def forward(self, z):
        return np.tanh(z)

    def derivative(self, z):
        return 1.0 - np.tanh(z) ** 2


class ReLU(Activation):
    name = "relu"

    def forward(self, z):
        return np.maximum(0.0, z)

    def derivative(self, z):
        return (z > 0).astype(float)


class Softmax(Activation):
    """Turns each row of scores into probabilities that sum to 1.

    For backprop, softmax is paired with cross-entropy loss: the combined
    gradient is simply (y_pred - y_true), so M2 does not need derivative() here.
    """
    name = "softmax"

    def forward(self, z):
        shifted = z - np.max(z, axis=1, keepdims=True)   # same result, no overflow
        e = np.exp(shifted)
        return e / np.sum(e, axis=1, keepdims=True)

    def derivative(self, z):
        # Diagonal of the Jacobian, only valid if used element-wise.
        # Use the softmax + cross-entropy shortcut instead (see docstring).
        s = self.forward(z)
        return s * (1.0 - s)


ACTIVATIONS = {
    "linear": Linear,
    "sigmoid": Sigmoid,
    "tanh": Tanh,
    "relu": ReLU,
    "softmax": Softmax,
}


def get_activation(name):
    if name not in ACTIVATIONS:
        raise ValueError(f"unknown activation '{name}', choose from {list(ACTIVATIONS)}")
    return ACTIVATIONS[name]()
