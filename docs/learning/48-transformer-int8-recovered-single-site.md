# INT8 of recovered single-site rows

INT8 of the floor choice and of the recovered head-and-FFN combinations is already measured. Several recovered one-site rows also clear the 0.8657 floor, and those nets had not been quantized. Two 800-step head recoveries also cleared a miss. This note asks whether dequant INT8 or scaled INT8 of those recovered nets keeps the floor, and whether either path is faster than the float recovered prune on this NumPy run.

## Setup

Rebuild each recovered net from the frozen baseline and recover it for the budget that first published its accuracy: 400 steps, or 800 where that longer budget is what cleared the floor. Quantize the recovered weights. No recovery runs after quantization. Spec: [transformer-int8-recovered-single-site.md](../specs/transformer-int8-recovered-single-site.md). Measured note: [transformer-int8-recovered-single-site.md](../report/transformer-int8-recovered-single-site.md).

`head prune 1 + recover 800` drops one head in both blocks. It is included because that 800-step recovery is what first cleared the floor. Factored nets stay out of this path. The INT8 quantizer accepts dense two-map FFNs only.

## Result

The nine float recovered rows repeated their published accuracies. Both INT8 paths of every recovered net cleared the floor.

This run chooses **ffn prune 30% + recover**, accuracy 0.8688, at 3,756.4 examples per second. Every quantized row stayed slower than that float reference. The fastest quantized row was `int8 of block 0 ffn prune 30% + recover`, accuracy 0.8689, at 3,308.4/s. Scaled INT8 stored fewer bytes and stayed slower than the matching dequant row on every net in this run.

The published transformer table is unchanged.

## What this does not say

This is one NumPy float64 CPU run. Scaled INT8 still multiplies float activations and does not claim an integer GEMM. A later dual-kernel re-time can change the ranking. PyTorch re-time, GPU timing, and INT8 of factored nets are out of this note.
