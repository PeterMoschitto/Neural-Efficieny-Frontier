"""Run the version-1 conversions on a dense PyTorch kernel.

The NumPy network remains the source of the converted weights. This package
times those same shapes under PyTorch on CPU so a speed claim can be checked
against a second matmul.
"""
