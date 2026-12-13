# Simple checks for M1.
# Run:  python tests/test_m1_forward.py

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from nn import Config, Network, Layer
from nn.activations import relu, sigmoid, softmax


def test_activations():
    z = np.array([[-2.0, 0.0, 3.0]])
    assert np.allclose(relu(z), [[0, 0, 3]])
    assert np.isclose(sigmoid(z)[0, 1], 0.5)
    assert np.isclose(softmax(z).sum(), 1.0)


def test_layer_by_hand():
    layer = Layer(2, 2, "linear")
    layer.W = np.array([[1.0, 2.0], [3.0, 4.0]])
    layer.b = np.array([[0.5, -0.5]])
    # [1*1 + 1*3 + 0.5,  1*2 + 1*4 - 0.5] = [4.5, 5.5]
    assert np.allclose(layer.forward(np.array([[1.0, 1.0]])), [[4.5, 5.5]])


def test_network_output_shape():
    net = Network(Config(layer_sizes=[4, 8, 3]))
    out = net.forward(np.random.rand(10, 4))
    assert out.shape == (10, 3)
    assert np.allclose(out.sum(axis=1), 1.0)


def test_get_set_weights():
    a = Network(Config(layer_sizes=[3, 4, 2], seed=1))
    b = Network(Config(layer_sizes=[3, 4, 2], seed=2))
    b.set_weights(a.get_weights())
    X = np.random.rand(5, 3)
    assert np.allclose(a.forward(X), b.forward(X))


def test_config_dict():
    c = Config.from_dict(Config(layer_sizes=[5, 2]).to_dict())
    assert c.layer_sizes == [5, 2]


if __name__ == "__main__":
    test_activations()
    test_layer_by_hand()
    test_network_output_shape()
    test_get_set_weights()
    test_config_dict()
    print("All M1 tests passed")
