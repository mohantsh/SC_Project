# SC Project: Hybrid Soft Computing System

Neuro-Genetic hybrid (assumed, editable): a neural network built from scratch (Part 1),
tuned by our GA toolbox from Assignment 1 (Part 2, auxiliary integration). Python + NumPy only.

## Structure

```
nn/
  config.py        M1  HyperParams: architecture + training settings in one object
  initializers.py  M1  zeros, random, xavier, he
  activations.py   M1  linear, sigmoid, tanh, relu, softmax (forward + derivative)
  layer.py         M1  Layer: Z = X @ W + b, A = f(Z), keeps X/Z/A cache for backprop
  network.py       M1  Network: builds layers from config, forward(), summary()
                   M2  backward(), train(), evaluate(), predict(), save(), load()  (stubs)
demo_m1.py         M1  build a network and run a forward pass
tests/             unit tests
```

## Run

```
pip install -r requirements.txt
python demo_m1.py
python -m pytest tests -q
```

## Interface for the other members

- **M2 (training):** after `net.forward(X)`, each `layer` has `layer.X`, `layer.Z`, `layer.A`.
  Use `layer.activation.derivative(layer.Z)` in backprop and fill `layer.dW`, `layer.db`.
  With softmax + cross-entropy the output gradient is `y_pred - y_true`.
  `net.get_params()` / `net.set_params()` and `config.to_dict()` / `HyperParams.from_dict()`
  are ready for `save()` / `load()` to JSON.
- **M3 (GA):** decode a chromosome into a dict and call `Network(dict)`, e.g.
  `Network({"layer_sizes": [n_features, 16, n_classes], "hidden_activation": "tanh", "learning_rate": 0.1})`.
  Invalid values raise `ValueError`.
- **M4 (data):** `layer_sizes[0]` must equal the number of features after preprocessing,
  and `layer_sizes[-1]` the number of classes (one-hot labels).

## Work split

See the team sheet "SC Project - Team Task Split".
