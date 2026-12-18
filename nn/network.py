# The neural network: a list of layers.
#
# Example: Config(layer_sizes=[4, 8, 3]) builds 2 layers:
#   Layer 1:  4 -> 8   (hidden, relu)
#   Layer 2:  8 -> 3   (output, softmax)
#
# forward(X) passes X through layer 1, then layer 2.

import json

from nn.activations import cross_entropy_loss, mse_loss
import numpy as np
from .config import Config
from .layer import Layer
from .activations import DERIVATIVES
from .losses import (
    mse_loss, mse_derivative,
    cross_entropy_loss, cross_entropy_derivative
)



class Network:
    def __init__(self, config):
        self.config = config
        np.random.seed(config.seed)

        self.layers = []
        sizes = config.layer_sizes
        for i in range(len(sizes) - 1):
            is_last = (i == len(sizes) - 2)
            if is_last:
                activation = config.output_activation
            else:
                activation = config.hidden_activation
            self.layers.append(Layer(sizes[i], sizes[i + 1], activation))

    def forward(self, X):
        A = np.array(X, dtype=float)
        for layer in self.layers:
            A = layer.forward(A)
        return A

    def summary(self):
        print("Network:", " -> ".join(str(n) for n in self.config.layer_sizes))
        for i, layer in enumerate(self.layers, start=1):
            n_in, n_out = layer.W.shape
            print(f"  Layer {i}: {n_in} -> {n_out}, {layer.activation}")

    # ----- Weights as plain lists (for save/load in JSON) -----
    def get_weights(self):
        return [{"W": layer.W.tolist(), "b": layer.b.tolist()} for layer in self.layers]

    def set_weights(self, weights):
        for layer, w in zip(self.layers, weights):
            layer.W = np.array(w["W"])
            layer.b = np.array(w["b"])
    def _prepare_targets(self, y, n_classes=None):
        y = np.asarray(y)
        if y.ndim == 1:
            if n_classes is None:
                n_classes = self.config.layer_sizes[-1]
            if n_classes == 1:
                return y.astype(float).reshape(-1, 1)
            if np.any(y < 0) or np.any(y >= n_classes):
                raise ValueError("Class labels must be in [0, output_size - 1]")
            return np.eye(n_classes)[y.astype(int)]
        if y.ndim == 2:
            return y.astype(float)
        raise ValueError("y must be a 1D class-label array or 2D target array")

    def _loss_name(self, loss):
        if loss is None:
            return ("cross_entropy"
                    if self.layers[-1].activation == "softmax"
                    else "mse")
        if loss in ("ce", "cross_entropy", "mse"):
            return "cross_entropy" if loss == "ce" else loss
        raise ValueError("loss must be 'mse' or 'cross_entropy'")

    def _loss_and_output_delta(self, y_true, y_pred, loss):
        output_activation = self.layers[-1].activation

        if loss == "cross_entropy":
            if output_activation != "softmax":
                raise ValueError(
                    "cross_entropy currently requires softmax output activation"
                )
            return cross_entropy_loss(y_true, y_pred), \
                   cross_entropy_derivative(y_true, y_pred)

        # MSE: dL/dA, then apply the output activation derivative.
        loss_value = mse_loss(y_true, y_pred)
        dA = mse_derivative(y_true, y_pred)
        if output_activation == "softmax":
            # Jacobian-vector product for softmax: dZ = A * (dA - sum(dA*A)).
            dZ = y_pred * (dA - np.sum(dA * y_pred, axis=1, keepdims=True))
        else:
            dZ = dA * DERIVATIVES[output_activation](self.layers[-1].Z)
        return loss_value, dZ

    def _compute_gradients(self, y_true, loss="cross_entropy"):
        """Calculate gradients without changing weights (also used by gradient check)."""
        y_true = np.asarray(y_true, dtype=float)
        y_pred = self.layers[-1].A
        _, delta = self._loss_and_output_delta(y_true, y_pred, loss)

        gradients = [None] * len(self.layers)
        for i in range(len(self.layers) - 1, -1, -1):
            layer = self.layers[i]
            dW = layer.X.T @ delta
            db = np.sum(delta, axis=0, keepdims=True)
            gradients[i] = {"W": dW, "b": db}

            if i > 0:
                previous_layer = self.layers[i - 1]
                dA_prev = delta @ layer.W.T
                delta = dA_prev * DERIVATIVES[previous_layer.activation](
                    previous_layer.Z
                )
        self._last_gradients = gradients
        return gradients

    # ----- M2: training side (to do) -----
    def backward(self, y_true, loss=None):
        """Backpropagate and update weights using the configured learning rate."""
        loss = self._loss_name(loss)
        y_true = self._prepare_targets(y_true, self.config.layer_sizes[-1])
        gradients = self._compute_gradients(y_true, loss)

        for layer, grad in zip(self.layers, gradients):
            layer.W -= self.config.learning_rate * grad["W"]
            layer.b -= self.config.learning_rate * grad["b"]
        return gradients


    def train(self, X_train, y_train, X_val=None, y_val=None, loss=None,verbose=True):
        X_train = np.asarray(X_train, dtype=float)
        y_train = self._prepare_targets(y_train, self.config.layer_sizes[-1])
        if X_train.ndim != 2 or len(X_train) != len(y_train):
            raise ValueError("X_train and y_train must have matching sample counts")
        if X_train.shape[1] != self.config.layer_sizes[0]:
            raise ValueError("X_train feature count does not match input layer")

        loss = self._loss_name(loss)
        batch_size = max(1, int(self.config.batch_size))
        self.history = {"loss": [], "val_loss": [],
                        "accuracy": [], "val_accuracy": []}

        for epoch in range(int(self.config.epochs)):
            indices = np.random.permutation(len(X_train))
            for start in range(0, len(X_train), batch_size):
                batch_indices = indices[start:start + batch_size]
                xb = X_train[batch_indices]
                yb = y_train[batch_indices]
                self.forward(xb)
                self.backward(yb, loss=loss)

            train_loss, train_accuracy = self.evaluate(X_train, y_train, loss=loss)
            self.history["loss"].append(train_loss)
            self.history["accuracy"].append(train_accuracy)

            if X_val is not None and y_val is not None:
                val_loss, val_accuracy = self.evaluate(X_val, y_val, loss=loss)
                self.history["val_loss"].append(val_loss)
                self.history["val_accuracy"].append(val_accuracy)
            else:
                val_loss, val_accuracy = None, None

            if verbose and (epoch == 0 or (epoch + 1) % 10 == 0
                            or epoch == int(self.config.epochs) - 1):
                msg = f"Epoch {epoch + 1}/{self.config.epochs} - loss: {train_loss:.6f}"
                if train_accuracy is not None:
                    msg += f" - accuracy: {train_accuracy:.4f}"
                if val_loss is not None:
                    msg += f" - val_loss: {val_loss:.6f}"
                    if val_accuracy is not None:
                        msg += f" - val_accuracy: {val_accuracy:.4f}"
                print(msg)

        # Preserve the original contract: return validation accuracy when available.
        if X_val is not None and y_val is not None:
            return self.history["val_accuracy"][-1]
        return self.history["accuracy"][-1]

    def evaluate(self, X, y, loss=None):
        loss = self._loss_name(loss)
        y_true = self._prepare_targets(y, self.config.layer_sizes[-1])
        y_pred = self.forward(X)
        if len(y_true) != len(y_pred):
            raise ValueError("X and y must have matching sample counts")

        if loss == "cross_entropy":
            loss_value = cross_entropy_loss(y_true, y_pred)
        else:
            loss_value = mse_loss(y_true, y_pred)

        if self.layers[-1].activation == "softmax" and y_true.shape[1] > 1:
            accuracy = float(np.mean(np.argmax(y_pred, axis=1)== np.argmax(y_true, axis=1)))
        elif self.layers[-1].activation == "sigmoid" and y_true.shape[1] == 1:
            accuracy = float(np.mean((y_pred >= 0.5).astype(int)== (y_true >= 0.5).astype(int)))
        else:
            accuracy = None  # Regression has no classification accuracy.
        return loss_value, accuracy

    def predict(self, X):
        probabilities = self.forward(X)
        if self.layers[-1].activation == "softmax":
            return np.argmax(probabilities, axis=1)
        if self.layers[-1].activation == "sigmoid" and probabilities.shape[1] == 1:
            return (probabilities >= 0.5).astype(int).ravel()
        return probabilities


    def save(self, path):
            """Save architecture, hyperparameters and weights to a JSON file."""
            data = {
                "config": self.config.to_dict(),
                "weights": self.get_weights()
            }
            with open(path, "w", encoding="utf-8", newline="\n") as file:
                json.dump(data, file, indent=4)
    
    @staticmethod
    def load(path):
        """Load architecture, hyperparameters and weights from a JSON file."""
        with open(path, "r", encoding="utf-8") as file:
            data = json.load(file)
        config = Config.from_dict(data["config"])
        network = Network(config)
        network.set_weights(data["weights"])
        return network
