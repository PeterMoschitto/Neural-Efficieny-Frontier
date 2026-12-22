# The INT8-of-choice rows under PyTorch

The NumPy INT8-of-choice run cleared the floor on both INT8 paths and chose scaled INT8. That clear and that ranking had not been timed under a second kernel. This note is the re-time of the same four rows.

The specification is [docs/specs/transformer-int8-choice-runtime.md](../specs/transformer-int8-choice-runtime.md). The table is [the INT8-of-choice PyTorch-runtime report](../report/transformer-int8-choice-runtime.md).

## What survived

Accuracy matched NumPy within 1e-12 on all four rows, and each NumPy accuracy matched the published INT8-of-choice note within 0.0001.

Both INT8 paths scored 0.8691 and cleared the 0.8657 floor on both kernels.

Both runtimes choose **int8 of ffn prune 30% + recover**. Accuracy is 0.8691. NumPy measured 3,496.1 examples per second. PyTorch measured 10,794.6. That dequant row stayed ahead of the float choice on both kernels.

Scaled INT8 still cleared the floor and stored 88,224 bytes. It measured 3,362.0/s on NumPy and 9,663.8/s on PyTorch, slower than the float choice on both kernels. The NumPy-only scaled win did not survive this re-time.

## What stayed separate

The NumPy INT8-of-choice note, the published transformer table, and the earlier dual-kernel notes were not rewritten. This note is the dual-kernel measurement of the INT8-of-choice rows.

## What this does not say

Scaled INT8 still multiplies float activations. Absolute throughputs move between hosts. The NumPy gap between dequant and the float choice is small, so those two rows can swap on a repeat. GPU timing of these four rows is still open.
