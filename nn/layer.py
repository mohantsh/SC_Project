"""One fully connected (dense) layer (M1).

Shapes, with a batch of m samples:
    X  (m, n_in)      input to the layer
    W  (n_in, n_out)  weights
    b  (1, n_out)     biases
    Z = X @ W + b     (m, n_out)  weighted sum
    A = f(Z)          (m, n_out)  output after the activation

Example: 2 samples, 3 inputs, 2 neurons
    X (2,3) @ W (3,2) = (2,2), + b (1,2) is added to each row -> Z (2,2)

forward() keeps X, Z and A in the layer (the "cache") because M2's
backpropagation needs them to compute the gradients dW and db.
"""
import numpy as np

from .activations import get_activation
from .initializers import get_initializer


class Layer:
    def __init__(self, n_in, n_out, activation="relu", init="he", rng=None):
        rng = rng if rng is not None else np.random.default_rng()
        self.n_in = n_in
        self.n_out = n_out
        self.activation_name = activation
        self.activation = get_activation(activation)
        self.init_name = init

        self.W = get_initializer(init)(n_in, n_out, rng)
        self.b = np.zeros((1, n_out))

        # Gradients, filled by M2's backward()
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)

        # Cache from the last forward pass
        self.X = None
        self.Z = None
        self.A = None

    def forward(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)               # a single sample -> batch of 1
        if X.shape[1] != self.n_in:
            raise ValueError(f"layer expects {self.n_in} inputs, got {X.shape[1]}")
        self.X = X
        self.Z = X @ self.W + self.b
        self.A = self.activation.forward(self.Z)
        return self.A

    def n_params(self):
        return self.W.size + self.b.size

    def get_params(self):
        """Everything needed to rebuild this layer (used by M2's save())."""
        return {
            "n_in": self.n_in,
            "n_out": self.n_out,
            "activation": self.activation_name,
            "init": self.init_name,
            "W": self.W.tolist(),
            "b": self.b.tolist(),
        }

    def set_params(self, params):
        """Load weights back (used by M2's load())."""
        W = np.array(params["W"], dtype=float)
        b = np.array(params["b"], dtype=float).reshape(1, -1)
        if W.shape != self.W.shape or b.shape != self.b.shape:
            raise ValueError(f"shape mismatch: expected W{self.W.shape} b{self.b.shape}, "
                             f"got W{W.shape} b{b.shape}")
        self.W, self.b = W, b

    def __repr__(self):
        return f"Layer({self.n_in} -> {self.n_out}, {self.activation_name}, init={self.init_name})"
