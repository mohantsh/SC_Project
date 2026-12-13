"""M1 demo: build a network from a config and run forward propagation.

Run:  python demo_m1.py
"""
import numpy as np
from nn import HyperParams, Network

# 1) Hyperparameter configuration
cfg = HyperParams(layer_sizes=[4, 8, 6, 3],
                  hidden_activation="relu",
                  output_activation="softmax",
                  learning_rate=0.05, epochs=50, batch_size=16, seed=7)
print("Config:", cfg.to_dict(), "\n")

# 2) Architecture definition
net = Network(cfg)
print(net.summary(), "\n")

# 3) Forward propagation on a small batch (3 samples, 4 features each)
X = np.array([[5.1, 3.5, 1.4, 0.2],
              [6.2, 2.9, 4.3, 1.3],
              [7.7, 3.0, 6.1, 2.3]])
probs = net.forward(X)
print("Output shape:", probs.shape)
print("Class probabilities (each row sums to 1):")
for row in probs:
    print("  ", np.round(row, 3), " sum =", round(row.sum(), 6))

# 4) The same config as a dict, like M3's GA will produce from a chromosome
chromosome_like = {"layer_sizes": [4, 16, 3], "hidden_activation": "tanh",
                   "learning_rate": 0.1}
net2 = Network(chromosome_like)
print("\nBuilt from a dict:", net2, "| params:", net2.n_params())
