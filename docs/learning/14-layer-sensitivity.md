# Which layer can shrink

Version 1 shrank both hidden layers by the same fraction, and it factored every matrix. The network that cleared the floor with the highest throughput was 30% pruning of both hidden layers plus 400 Adam steps. Half-rank of every matrix missed the floor. That result does not say which layer caused either outcome.

This measurement changes one layer. The specification, including the shapes and the label rule, is [docs/specs/layer-sensitivity.md](../specs/layer-sensitivity.md). The numbers below are the run in [the layer-sensitivity report](../report/layer-sensitivity.md). The floor stayed at 0.8739.

## Where the multiply-adds are

A forward pass of the frozen network is 218368 multiply-adds.

| Layer | Shape | Multiply-adds | Share |
| --- | --- | ---: | ---: |
| hidden 128 | (128, 784) | 200704 | 200704/218368 |
| hidden 64 | (64, 128) | 16384 | 16384/218368 |
| classifier | (10, 64) | 1280 | 1280/218368 |

Hidden 128 is almost the whole matmul. The classifier is the ten class scores. Pruning it would delete classes, so it is only factored. Factoring keeps all ten outputs and replaces the matrix with two thin ones.

## What survived

**High** means the shrunk layer cleared 0.8739 with no recovery.

- Prune 10% of hidden 128: accuracy 0.8782, 198016 multiply-adds.
- Prune 10% of hidden 64: accuracy 0.8830, 216712 multiply-adds. That is a hair above the baseline's 0.8827, while agreement is 0.9700, so some predictions changed.
- Half-rank hidden 128: accuracy 0.8777, 134400 multiply-adds, median 0.165 ms, 385652.1 examples per second.
- Half-rank hidden 64: accuracy 0.8793, 214272 multiply-adds. Throughput stayed near 263147.9 examples per second, close to the rows that barely change the big matrix.

**Medium** means the unrecovered row missed and the 400 recovery steps cleared the floor. That is 20% and 30% pruning of either hidden layer, and quarter-rank of hidden 64. Pruning 30% of hidden 128 alone drops accuracy to 0.7938 and recovery brings it back to 0.8845. Pruning 30% of hidden 64 alone only falls to 0.8543. The joint 30% prune in version 1, which was 0.8013 before recovery, is close to damaging the large layer by itself.

**Low** means the recovered row still misses.

- Quarter-rank hidden 128: 0.8497, and 0.8619 after recovery. This is the fastest row in the table, 558218.5 examples per second, and it is under the floor.
- Half-rank classifier: 0.5827, and 0.8705 after recovery. Still under 0.8739. Throughput stays about 260540.6, because that matrix was only 1280 multiply-adds.
- Quarter-rank classifier: 0.4298, and 0.7619 after recovery.

Version 1's quarter-rank of every layer scored 0.4293. Quarter-rank of the classifier alone scores 0.4298. The two numbers are close. Quarter-rank of hidden 128 alone still scores 0.8497, so the collapse of the joint quarter-rank row is not explained by the large layer. The class scores are the layer that refuses this compression. Half-rank of every layer in version 1 scored 0.5635. Half-rank of the classifier alone scores 0.5827, and half-rank of hidden 128 alone still clears the floor at 0.8777. The version-1 low-rank miss was not a property of low-rank in the abstract.

## A label that needs the pair

Half-rank hidden 128 is **high** because 0.8777 clears the floor. The same 400 Adam steps then move it to 0.8681, which is under the floor. Recovery is extra optimization. It is not guaranteed to stay on the safe side of a row that already passed. The label stays high because the rule looks at the unrecovered row first. The pair is in the table so that drop is visible.

## Speed follows the large matrix

On this run, with one OpenBLAS thread, shrinking hidden 128 is what moves throughput. Half-rank of that layer is 385652.1 examples per second. Half-rank of the classifier is 260540.6. The same pattern holds for pruning: 30% of hidden 128 is 345844.0 examples per second after recovery, and 30% of hidden 64 stays near 265845.0. A smaller classifier is a quality event. It is not a speed event. Throughput is this machine's serial timing, not a comparison against the version-1 cloud table as a pass or a fail.
