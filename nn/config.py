"""Hyperparameter configuration (M1).

One object holds every setting the network needs, so:
  - M2's training loop reads learning_rate / epochs / batch_size from it,
  - M3's GA can build one from a chromosome (a plain dict) with HyperParams.from_dict().

Example:
    cfg = HyperParams(layer_sizes=[4, 8, 3], hidden_activation="relu",
                      output_activation="softmax", learning_rate=0.05)
    -> 4 input features, one hidden layer of 8 neurons, 3 output classes.
"""
from dataclasses import dataclass, field, asdict

from .activations import ACTIVATIONS
from .initializers import INITIALIZERS


@dataclass
class HyperParams:
    # Architecture: [n_inputs, hidden_1, ..., hidden_k, n_outputs]
    layer_sizes: list = field(default_factory=lambda: [4, 8, 3])
    hidden_activation: str = "relu"
    output_activation: str = "softmax"   # softmax for classification, linear for regression
    weight_init: str = "auto"            # auto = He for relu, Xavier otherwise

    # Training settings (used by M2's train())
    learning_rate: float = 0.01
    epochs: int = 100
    batch_size: int = 32
    loss: str = "cross_entropy"          # or "mse"

    seed: int = 42                       # same seed -> same starting weights

    def __post_init__(self):
        self.validate()

    def validate(self):
        if len(self.layer_sizes) < 2:
            raise ValueError("layer_sizes needs at least [n_inputs, n_outputs]")
        if any(int(n) < 1 for n in self.layer_sizes):
            raise ValueError("every layer needs at least 1 neuron")
        for name in (self.hidden_activation, self.output_activation):
            if name not in ACTIVATIONS:
                raise ValueError(f"unknown activation '{name}', choose from {list(ACTIVATIONS)}")
        if self.weight_init != "auto" and self.weight_init not in INITIALIZERS:
            raise ValueError(f"unknown weight_init '{self.weight_init}', choose from {list(INITIALIZERS)}")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be > 0")
        if self.epochs < 1 or self.batch_size < 1:
            raise ValueError("epochs and batch_size must be >= 1")
        self.layer_sizes = [int(n) for n in self.layer_sizes]

    def init_for(self, activation_name):
        """Pick the weight-init method for a layer with this activation."""
        if self.weight_init != "auto":
            return self.weight_init
        return "he" if activation_name == "relu" else "xavier"

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        """Build from a dict. Unknown keys are ignored, missing keys use defaults."""
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)
