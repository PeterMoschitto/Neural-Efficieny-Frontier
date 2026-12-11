"""Backpropagation through the whole multilayer perceptron.

The local factors from module 1.7 are applied from the loss backward to the
first layer. Hidden layers pass the upstream gradient through ReLU before it
enters the linear backward. The last layer has no ReLU, so its upstream
gradient is the softmax cross-entropy gradient itself.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nef.nn.activations import relu_grad
from nef.nn.linear import linear_backward
from nef.nn.loss import mean_cross_entropy_from_logits, softmax_cross_entropy_backward
from nef.nn.mlp import MLPParameters, forward, layer_activations

Array = np.ndarray


@dataclass(frozen=True)
class ParameterGradients:
    """∂L/∂W and ∂L/∂b for every layer, in forward order.

    ``weights[i]`` has the same shape as the layer's weight matrix.
    ``biases[i]`` has the same shape as the layer's bias. These are gradients
    of the mean cross-entropy, so the 1/batch factor is already included.
    """

    weights: tuple[Array, ...]
    biases: tuple[Array, ...]


def backward(x: Array, labels: Array, params: MLPParameters) -> tuple[float, ParameterGradients]:
    """Return the mean cross-entropy and the gradient of every parameter.

    Parameters
    ----------
    x : (batch, in_features)
        The same batch the forward pass consumes.
    labels : (batch,)
        Integer class ids.
    params :
        The network that produced the prediction. This function does not
        change it.

    The walk, from the logits back to layer 0:

    1. ∂L/∂Z_last comes from softmax cross-entropy.
    2. That gradient enters ``linear_backward`` and produces ∂L/∂W, ∂L/∂b,
       and ∂L/∂A of the previous hidden layer.
    3. On a hidden layer, ∂L/∂Z = ∂L/∂A ⊙ relu_grad(Z). Units with a negative
       pre-activation contribute nothing further down.
    4. Repeat until the input layer. The gradient with respect to the pixels
       is computed and then discarded: the images are not parameters.
    """
    result = forward(x, params)
    loss = mean_cross_entropy_from_logits(result.logits, labels)
    upstream = softmax_cross_entropy_backward(result.logits, labels)
    inputs = np.asarray(x, dtype=np.float64)
    n_layers = len(params.weights)
    activations = layer_activations(params)
    grad_weights: list[Array] = [np.empty(0) for _ in range(n_layers)]
    grad_biases: list[Array] = [np.empty(0) for _ in range(n_layers)]

    for layer in range(n_layers - 1, -1, -1):
        if layer == 0:
            incoming = inputs
        else:
            incoming = result.hidden_activations[layer - 1]
        grad_w, grad_b, grad_input = linear_backward(
            incoming, params.weights[layer], upstream
        )
        grad_weights[layer] = grad_w
        grad_biases[layer] = grad_b
        if layer > 0:
            if activations[layer - 1] == "relu":
                upstream = grad_input * relu_grad(result.pre_activations[layer - 1])
            else:
                upstream = grad_input

    return loss, ParameterGradients(tuple(grad_weights), tuple(grad_biases))
