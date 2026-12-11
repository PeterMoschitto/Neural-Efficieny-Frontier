"""Network primitives.

Layers, activations, loss, and optimizers land here as each learning module
introduces them. Module 1.1 is one neuron: a dot product plus a bias, then
an activation applied to that pre-activation.
"""

from nef.nn.neuron import pre_activation, relu

__all__ = ["pre_activation", "relu"]
