# M1 demo: build a network and run forward propagation.
# Run:  python demo_m1.py

import numpy as np
from nn import Config, Network

config = Config(layer_sizes=[4, 8, 3], hidden_activation="relu", output_activation="softmax")
net = Network(config)
net.summary()

# 3 samples, 4 features each
X = np.array([[5.1, 3.5, 1.4, 0.2],
              [6.2, 2.9, 4.3, 1.3],
              [7.7, 3.0, 6.1, 2.3]])

output = net.forward(X)
print("\nOutput (one row per sample, each row adds up to 1):")
print(np.round(output, 3))
