"""Network primitives.

The Fashion-MNIST MLP is a stack of linear layers, ReLU on every hidden
pre-activation, and a softmax cross-entropy on the final logits. ``backward``
walks that loss to every weight. SGD and Adam return updated parameters.
Conversions do not live here.
"""

from nef.nn.activations import relu, relu_grad, softmax
from nef.nn.backward import ParameterGradients, backward
from nef.nn.linear import linear, linear_backward
from nef.nn.loss import (
    mean_cross_entropy,
    mean_cross_entropy_from_logits,
    softmax_cross_entropy_backward,
)
from nef.nn.mlp import (
    INPUT_SIZE,
    OUTPUT_SIZE,
    ForwardResult,
    MLPParameters,
    count_parameters,
    forward,
    initialize_mlp,
    initialize_parameters,
    layer_sizes,
)
from nef.nn.neuron import pre_activation
from nef.nn.optim import Adam, SGD

__all__ = [
    "INPUT_SIZE",
    "OUTPUT_SIZE",
    "Adam",
    "ForwardResult",
    "MLPParameters",
    "ParameterGradients",
    "SGD",
    "backward",
    "count_parameters",
    "forward",
    "initialize_mlp",
    "initialize_parameters",
    "layer_sizes",
    "linear",
    "linear_backward",
    "mean_cross_entropy",
    "mean_cross_entropy_from_logits",
    "pre_activation",
    "relu",
    "relu_grad",
    "softmax",
    "softmax_cross_entropy_backward",
]
