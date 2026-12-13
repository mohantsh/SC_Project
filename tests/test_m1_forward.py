"""Tests for M1 (config, init, activations, layer, network forward).

Run:  python -m pytest tests -q      (or: python tests/test_m1_forward.py)
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from nn import HyperParams, Network, Layer, get_activation


def test_activations_values():
    z = np.array([[-2.0, 0.0, 3.0]])
    assert np.allclose(get_activation("relu").forward(z), [[0, 0, 3]])
    assert np.allclose(get_activation("sigmoid").forward(z)[0, 1], 0.5)
    assert np.allclose(get_activation("tanh").forward(z)[0, 1], 0.0)
    s = get_activation("softmax").forward(z)
    assert np.allclose(s.sum(axis=1), 1.0)
    assert np.allclose(get_activation("linear").forward(z), z)


def test_softmax_no_overflow():
    s = get_activation("softmax").forward(np.array([[1000.0, 1001.0]]))
    assert np.all(np.isfinite(s)) and np.allclose(s.sum(), 1.0)


def test_derivatives_match_numeric():
    z = np.array([[-1.5, -0.3, 0.4, 2.0]])
    eps = 1e-6
    for name in ["sigmoid", "tanh", "relu", "linear"]:
        act = get_activation(name)
        numeric = (act.forward(z + eps) - act.forward(z - eps)) / (2 * eps)
        assert np.allclose(act.derivative(z), numeric, atol=1e-5), name


def test_layer_forward_matches_hand_calculation():
    layer = Layer(2, 2, activation="linear", init="zeros")
    layer.W = np.array([[1.0, 2.0], [3.0, 4.0]])
    layer.b = np.array([[0.5, -0.5]])
    out = layer.forward(np.array([[1.0, 1.0]]))
    # [1*1 + 1*3 + 0.5, 1*2 + 1*4 - 0.5] = [4.5, 5.5]
    assert np.allclose(out, [[4.5, 5.5]])
    assert layer.X is not None and layer.Z is not None   # cache kept for M2


def test_network_shapes_and_params():
    net = Network(HyperParams(layer_sizes=[4, 8, 3]))
    assert len(net.layers) == 2
    assert net.n_params() == (4 * 8 + 8) + (8 * 3 + 3)
    out = net.forward(np.random.rand(10, 4))
    assert out.shape == (10, 3)
    assert np.allclose(out.sum(axis=1), 1.0)


def test_single_sample_input():
    net = Network(HyperParams(layer_sizes=[4, 5, 2]))
    assert net.forward([1, 2, 3, 4]).shape == (1, 2)


def test_same_seed_same_weights():
    a = Network(HyperParams(layer_sizes=[3, 4, 2], seed=1))
    b = Network(HyperParams(layer_sizes=[3, 4, 2], seed=1))
    assert np.allclose(a.layers[0].W, b.layers[0].W)


def test_auto_init_choice():
    net = Network(HyperParams(layer_sizes=[3, 4, 2], hidden_activation="relu",
                              output_activation="softmax"))
    assert net.layers[0].init_name == "he"
    assert net.layers[1].init_name == "xavier"


def test_config_from_dict_and_validation():
    cfg = HyperParams.from_dict({"layer_sizes": [5, 7, 2], "learning_rate": 0.2, "junk": 1})
    assert cfg.layer_sizes == [5, 7, 2] and cfg.learning_rate == 0.2
    for bad in [{"layer_sizes": [3]}, {"hidden_activation": "nope"}, {"learning_rate": 0}]:
        try:
            HyperParams.from_dict(bad)
            assert False, bad
        except ValueError:
            pass


def test_get_set_params_roundtrip():
    a = Network(HyperParams(layer_sizes=[3, 4, 2], seed=1))
    b = Network(HyperParams(layer_sizes=[3, 4, 2], seed=2))
    b.set_params(a.get_params())
    X = np.random.rand(5, 3)
    assert np.allclose(a.forward(X), b.forward(X))


def test_wrong_input_size_raises():
    net = Network(HyperParams(layer_sizes=[4, 3, 2]))
    try:
        net.forward(np.zeros((2, 5)))
        assert False
    except ValueError:
        pass


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)
