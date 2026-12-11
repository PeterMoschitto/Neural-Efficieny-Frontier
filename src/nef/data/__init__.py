"""Dataset loading.

Fashion-MNIST is the version-1 workload. The loader returns the official
60,000/10,000 split. The trainer holds out a validation slice from the
training images.
"""

from nef.data.fashion_mnist import CLASS_NAMES, FashionMNIST, load_fashion_mnist

__all__ = ["CLASS_NAMES", "FashionMNIST", "load_fashion_mnist"]
