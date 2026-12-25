# INT8 of factored rows

INT8 of the dense recovered rows that clear the 0.8657 floor is already measured. The earlier quantizer accepted dense two-map FFNs only, so the factored rows had not been quantized. Four recovered factored nets already clear the floor. This note asks whether dequant INT8 or scaled INT8 of those nets keeps the floor, and whether either path is faster than the float recovered prune on this NumPy run.

## Setup

Rebuild each factored net from the frozen baseline with the conversion and recovery budget that first published its recovered accuracy. Quantize every thin factor. The dequant path keeps the four FFN maps. No recovery runs after quantization. Spec: [transformer-int8-factored.md](../specs/transformer-int8-factored.md). Measured note: [transformer-int8-factored.md](../report/transformer-int8-factored.md).

The published transformer table also has `ffn low-rank 0.5 + recover` at 0.8667. That row is included with the three factored rows named in the earlier handoff.

## Result

The four float factored rows repeated their published accuracies. Both INT8 paths of every factored net cleared the floor.

This run chooses **int8 of ffn low-rank 0.25 of ffn prune 30% + recover + recover 800**, accuracy 0.8678, at 3,756.6 examples per second. The same-run float reference `ffn prune 30% + recover` measured 3,745.2/s. The margin is 11.4 examples per second on one run of 100 iterations.

Scaled INT8 of that net scored 0.8678 and stored 76,064 bytes. It measured 3,603.3/s, slower than the float reference. The other quantized factored rows clear the floor and stay slower than the float recovered prune.

The published transformer table is unchanged.

## What this does not say

This is one NumPy float64 CPU run. Scaled INT8 still multiplies float activations and does not claim an integer GEMM. The dual-kernel re-time is [51-transformer-int8-factored-runtime.md](51-transformer-int8-factored-runtime.md): both kernels keep the clear, and the two runtimes choose different rows of the 0.25 factored net. GPU timing stays out of this note.
