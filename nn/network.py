"""The Network class (M1: architecture + forward propagation).

Example: HyperParams(layer_sizes=[4, 8, 3]) builds
    Layer 1: 4 -> 8  (hidden, relu)
    Layer 2: 8 -> 3  (output, softmax)

forward(X) passes X through every layer in order:
    X (m,4) -> layer 1 -> (m,8) -> layer 2 -> (m,3) class probabilities

The methods marked "M2" are the training side, implemented by Member 2.
They are listed here so everyone can see the full interface in one place.
"""
import numpy as np

from .config import HyperParams
from .layer import Layer


class Network:
    def __init__(self, config=None):
        if config is None:
            config = HyperParams()
        elif isinstance(config, dict):
            config = HyperParams.from_dict(config)
        self.config = config
        self.rng = np.random.default_rng(config.seed)
        self.layers = []
        self._build()

    # ---------- architecture (M1) ----------
    def _build(self):
        sizes = self.config.layer_sizes
        n_layers = len(sizes) - 1
        for i in range(n_layers):
            is_output = (i == n_layers - 1)
            act = self.config.output_activation if is_output else self.config.hidden_activation
            init = self.config.init_for(act)
            self.layers.append(Layer(sizes[i], sizes[i + 1], act, init, self.rng))

    @property
    def n_inputs(self):
        return self.config.layer_sizes[0]

    @property
    def n_outputs(self):
        return self.config.layer_sizes[-1]

    def n_params(self):
        return sum(layer.n_params() for layer in self.layers)

    def summary(self):
        lines = ["Network summary", "-" * 52]
        lines.append(f"{'#':<4}{'layer':<14}{'activation':<12}{'init':<9}{'params':>10}")
        for i, layer in enumerate(self.layers, 1):
            kind = "output" if i == len(self.layers) else "hidden"
            lines.append(f"{i:<4}{f'{layer.n_in} -> {layer.n_out}':<14}"
                         f"{layer.activation_name:<12}{layer.init_name:<9}{layer.n_params():>10}"
                         f"  ({kind})")
        lines.append("-" * 52)
        lines.append(f"Total trainable parameters: {self.n_params()}")
        return "\n".join(lines)

    # ---------- forward propagation (M1) ----------
    def forward(self, X):
        """Run X through all layers and return the output layer's activations."""
        A = np.asarray(X, dtype=float)
        if A.ndim == 1:
            A = A.reshape(1, -1)
        for layer in self.layers:
            A = layer.forward(A)
        return A

    def predict_proba(self, X):
        """Raw network output (probabilities when the output is softmax)."""
        return self.forward(X)

    # ---------- parameters, used by save/load (M2) and the GA (M3) ----------
    def get_params(self):
        return [layer.get_params() for layer in self.layers]

    def set_params(self, params):
        if len(params) != len(self.layers):
            raise ValueError(f"expected {len(self.layers)} layers, got {len(params)}")
        for layer, p in zip(self.layers, params):
            layer.set_params(p)

    # ---------- training side (M2) ----------
    def backward(self, y_true):
        """M2: backpropagation. Fill layer.dW and layer.db for every layer."""
        raise NotImplementedError("M2: implement backpropagation")

    def train(self, X_train, y_train, X_val=None, y_val=None):
        """M2: training loop. Should return validation accuracy (M3 uses it as GA fitness)."""
        raise NotImplementedError("M2: implement the training loop")

    def evaluate(self, X, y):
        """M2: return loss and accuracy on (X, y)."""
        raise NotImplementedError("M2: implement evaluate()")

    def predict(self, X):
        """M2: return predicted class labels (or values for regression)."""
        raise NotImplementedError("M2: implement predict()")

    def save(self, path):
        """M2: save config + get_params() to a JSON file."""
        raise NotImplementedError("M2: implement save()")

    @classmethod
    def load(cls, path):
        """M2: rebuild a Network from a JSON file made by save()."""
        raise NotImplementedError("M2: implement load()")

    def __repr__(self):
        return f"Network({' -> '.join(map(str, self.config.layer_sizes))})"
