# 1.2 Weights as matrices

Module 1.1 computed one weighted sum for one example:

\[
z = w \cdot x + b.
\]

A layer is that same sum, repeated. A batch of examples is a matrix \(X\) with shape `(batch, in_features)`: one row per example. The weights of every output unit form a matrix \(W\) with shape `(out_features, in_features)`: one row per unit, and that row is the \(w\) from module 1.1. The bias is a vector of length `out_features`.

The layer computes

\[
Y = X W^{\mathsf T} + b.
\]

\(W^{\mathsf T}\) has shape `(in_features, out_features)`, so the product has shape `(batch, out_features)`. Adding \(b\) uses the same bias on every row. Column \(o\) of \(Y\) is exactly the pre-activation of unit \(o\) on each example:

\[
Y_{bo} = \sum_{i} X_{bi} W_{oi} + b_o.
\]

One example is a batch of size 1, with shape `(1, in_features)`. A bare vector is rejected. The orientation of the features is a choice, and hiding it inside a reshape would make the later gradient shapes guesswork.

`linear` is checked against the module 1.1 number. The same inputs \(x = (1, 2, 3)\), weights \(w = (0.5, -1, 0.25)\), and bias \(0.1\) still produce \(-0.65\), now stored as a matrix of shape `(1, 1)`.
