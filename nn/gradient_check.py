"""Numerical gradient checking for Member 2."""
import numpy as np


def gradient_check(model, X, y, loss=None, epsilon=1e-5,
                   tolerance=1e-4, max_parameters=100):
    """
    Compare analytical backprop gradients with finite-difference gradients.
    Returns a dictionary containing relative_error and passed.
    """
    loss_name = model._loss_name(loss)
    X = np.asarray(X, dtype=float)
    y = model._prepare_targets(y, model.config.layer_sizes[-1])

    model.forward(X)
    analytical = model._compute_gradients(y, loss_name)

    original = []
    numerical = []
    checked = 0

    for layer_index, layer in enumerate(model.layers):
        for parameter_name in ("W", "b"):
            parameter = getattr(layer, parameter_name)
            for index in np.ndindex(parameter.shape):
                if checked >= max_parameters:
                    break

                original_value = parameter[index]
                parameter[index] = original_value + epsilon
                plus_prediction = model.forward(X)
                plus_loss = model._loss_and_output_delta(
                    y, plus_prediction, loss_name
                )[0]

                parameter[index] = original_value - epsilon
                minus_prediction = model.forward(X)
                minus_loss = model._loss_and_output_delta(
                    y, minus_prediction, loss_name
                )[0]

                parameter[index] = original_value
                numerical_gradient = (plus_loss - minus_loss) / (2 * epsilon)
                analytical_gradient = analytical[layer_index][parameter_name][index]

                numerical.append(numerical_gradient)
                original.append(analytical_gradient)
                checked += 1

            if checked >= max_parameters:
                break
        if checked >= max_parameters:
            break

    # Restore the normal forward-pass cache after perturbing parameters.
    model.forward(X)
    a = np.asarray(original)
    n = np.asarray(numerical)
    denominator = np.linalg.norm(a) + np.linalg.norm(n) + 1e-12
    relative_error = float(np.linalg.norm(a - n) / denominator)

    return {
        "relative_error": relative_error,
        "passed": relative_error < tolerance,
        "checked_parameters": checked,
        "tolerance": tolerance
    }
