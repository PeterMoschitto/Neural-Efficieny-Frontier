# Timing, the frontier, and the quality floor

The conversion table counts FLOPs and bytes from shapes. This note times the same networks. The code is `src/nef/bench/protocol.py`, `src/nef/frontier/select.py`, and `python -m nef.bench`. The measured table is [the version-1 report](../report/v1-fashion-mnist.md).

## One protocol

Every configuration, including the baseline, goes through the same function.

Accuracy is the fraction of all 10,000 test images whose largest probability matches the label. Agreement is the fraction whose predicted class matches the baseline. Both use the full test set. The timed batch does not.

Latency uses the first 64 test images. Twenty warmup iterations are thrown away, because the first calls pay for thread and library setup. The next 100 iterations are kept. The table's p50 is the median of those 100 durations. The p95 is the 95th percentile: 95% of the timed iterations were at least that fast. A single slow iteration moves the p95 and barely moves the median.

Throughput is not one divided by the median. It is the timed examples divided by the sum of the timed durations:

\[
\text{throughput} = \frac{\text{repeats} \times \text{batch}}{\sum_i t_i}.
\]

The sum includes the slow tail, so this rate is a little lower than \(\text{batch} / \text{median}\). On this run the baseline median is 0.240 ms, and \(64 / 0.000240\) is about 267,000 examples per second. The reported throughput is 260309.4, because the iterations slower than the median are in the sum. Warmup is in neither number.

The timed loop asks threadpoolctl to pin BLAS to one thread, then records the thread count that library reports inside that limit. The report's hardware line is that count. If the pin cannot be applied, the line says what actually ran.

Activation bytes are an accounting estimate: the input, every pre-activation, and every hidden post-activation, in float64, for the timed batch. They are not the process resident set. No power is measured.

## Dominance and the floor

Higher accuracy and higher throughput are both better. Configuration A dominates B when A is at least as good on both and strictly better on one. The Pareto frontier is the set of configurations nobody dominates. A point below the accuracy floor can still be on the frontier: it is the honest speed extreme, and the floor is a separate rule.

The floor stays at 0.99 of the baseline test accuracy, \(0.99 \times 0.8827 = 0.8739\). The choice is the highest throughput among rows that clear it. If none did, the report would say so and name the closest accuracy. It would not lower 0.99.

## What the run found

The choice is **prune 30% + recover**: test accuracy 0.8819, median 0.183 ms, throughput 342569.4 examples per second. That is above 0.8739, and it is faster than every other row that also clears the floor. The baseline, at the same batch, was 260309.4 examples per second. The matrices are smaller, and on this runtime they were also faster.

The scaled INT8 path stores 112416 bytes against the baseline's 875088 and does the same 218368 FLOPs. Its throughput was 223858.9 examples per second. Fewer stored bytes made this matmul slower. The dequant path multiplies the same shapes as the baseline and landed at 265830.9, within 5% of the baseline. INT8 here is a storage result. The speed result is the measured throughput, and on this run the scaled path was the slower of the two.

Quarter-rank is the fastest row, at 584408.3 examples per second, and its accuracy is 0.4293. It sits on the frontier and under the floor. Half-rank plus the same 400 recovery steps reaches 0.8469, still under the floor, which matches the conversion table. The timing did not promote it.

Throughput is one run of 100 iterations. Rows a few percent apart can swap order on a repeat. The gap from the chosen row to the next row that clears the floor is much larger than that, and the accuracy column does not move: it is the full test set, not a timed sample.
