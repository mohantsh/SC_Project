# SC Project: Hybrid Soft Computing System

Neural network from scratch (Part 1) + Genetic Algorithm that tunes it (Part 2).
Python + NumPy only.

## Files

```
nn/config.py       all settings (layer sizes, activations, learning rate...)   M1
nn/activations.py  relu, sigmoid, tanh, softmax + their derivatives             M1
nn/layer.py        one layer:  Z = X @ W + b,  A = activation(Z)                M1
nn/network.py      list of layers + forward()                                   M1
                   backward, train, evaluate, predict, save, load (to do)       M2
demo_m1.py         small example you can run
tests/             simple checks
```

## Run

```
pip install numpy
python demo_m1.py
python tests/test_m1_forward.py
```

## How the other parts connect

- **M2 (training):** after `net.forward(X)`, every layer keeps `layer.X`, `layer.Z`, `layer.A`.
  Use `DERIVATIVES[layer.activation](layer.Z)` from `nn/activations.py` in backprop.
  With softmax + cross-entropy, the output error is `prediction - true_label`.
  For save/load use `config.to_dict()`, `Config.from_dict()`, `net.get_weights()`, `net.set_weights()`.
- **M3 (GA):** turn a chromosome into settings and build a network:
  `Network(Config(layer_sizes=[n_features, 16, n_classes], hidden_activation="tanh", learning_rate=0.1))`
- **M4 (data):** first number in `layer_sizes` = number of features, last number = number of classes.
