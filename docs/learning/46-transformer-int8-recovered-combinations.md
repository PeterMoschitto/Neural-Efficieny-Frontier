# INT8 of recovered head and FFN combinations

INT8 of the floor choice is already measured. Five other recovered combinations of a head drop and an FFN prune already clear the 0.8657 floor, and those nets had not been quantized. This note asks whether dequant INT8 or scaled INT8 of those recovered nets keeps the floor, and whether either path is faster than the float recovered prune on this NumPy run.

## Setup

Rebuild each combination from the frozen baseline and recover it for the budget that first published its accuracy: 400 steps, or 800 where that longer budget is what cleared the floor. Quantize the recovered weights. No recovery runs after quantization. Spec: [transformer-int8-recovered-combinations.md](../specs/transformer-int8-recovered-combinations.md). Measured note: [transformer-int8-recovered-combinations.md](../report/transformer-int8-recovered-combinations.md).

Factored nets stay out of this path. The INT8 quantizer accepts dense two-map FFNs only.

## Result

The five float recovered rows repeated their published accuracies: 0.8678, 0.8663, 0.8692, 0.8731, and 0.8738. Both INT8 paths of every combination cleared the floor.

This run chooses **int8 of head prune 1 + ffn prune 30% + recover 800**, accuracy 0.8685, at 3,831.0 examples per second. The same-run float reference `ffn prune 30% + recover` measured 3,767.9. Scaled INT8 of that same recovered net scored 0.8685, stored 78,496 bytes, and measured 3,735.0, slower than the float reference in this run.

The other quantized combinations also clear the floor and stay slower than the float reference. The published transformer table is unchanged.

## What this does not say

This is one NumPy float64 CPU run. Scaled INT8 still multiplies float activations and does not claim an integer GEMM. A later dual-kernel re-time can change the ranking. PyTorch re-time, GPU timing, and INT8 of factored nets are out of this note.
