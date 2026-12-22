# INT8 of the transformer floor choice

The published transformer grid chooses `ffn prune 30% + recover` under the 0.8657 floor. That grid already timed INT8 of a prune-20% recovered net. This note asks whether INT8 of the floor choice itself keeps the floor, and whether the storage path is faster than the float choice on this NumPy run.

The specification is [docs/specs/transformer-int8-choice.md](../specs/transformer-int8-choice.md). The numbers are [the INT8-of-choice report](../report/transformer-int8-choice.md).

## What survived

`ffn prune 30% + recover` repeated accuracy 0.8688. Both INT8 paths scored 0.8691 and cleared the 0.8657 floor.

Dequant kept the float byte count 498160 and measured 3,540.1 examples per second. Scaled stored 88,224 bytes and measured 3,579.0. The same-run float choice measured 3,417.8. Both INT8 paths were faster than that float row in this process.

This run chooses **int8 scaled of ffn prune 30% + recover**.

## What stayed separate

The published transformer report still chooses `ffn prune 30% + recover`. The earlier INT8 notes, including INT8 of prune-20% recovered, were not rewritten. No recovery ran after quantization.

## What this does not say

Scaled INT8 still multiplies float activations on this NumPy path. It does not claim an integer GEMM. Absolute throughputs move between hosts; the ranking inside this run is the claim. The dual-kernel re-time is [39-transformer-int8-choice-runtime.md](39-transformer-int8-choice-runtime.md). Both runtimes keep the clear and choose dequant INT8 instead of scaled. Low-rank of the recovered choice is out of this note.
