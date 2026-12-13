"""Neural network from scratch (Part 1 of the SC hybrid project).

Only NumPy is used, for arrays and matrix multiplication.
No ready-made NN library (no PyTorch, TensorFlow, Keras, scikit-learn MLP).
"""
from .config import HyperParams
from .activations import get_activation, ACTIVATIONS
from .initializers import get_initializer, INITIALIZERS
from .layer import Layer
from .network import Network

__all__ = ["HyperParams", "get_activation", "ACTIVATIONS",
           "get_initializer", "INITIALIZERS", "Layer", "Network"]
