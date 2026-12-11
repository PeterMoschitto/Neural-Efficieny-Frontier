# 1.7 Gradients and the chain rule

Training will change \(W\) and \(b\) in the direction that reduces \(L\). This module derives the local factors. It does not yet walk those factors from the loss back through every layer of the MLP. That walk is module 1.8.

## One linear layer

\(Y = X W^{\mathsf T} + b\), with shapes \(X:\ (\text{batch}, \text{in})\), \(W:\ (\text{out}, \text{in})\), \(Y:\ (\text{batch}, \text{out})\).

One entry is \(Y_{bo} = \sum_i X_{bi} W_{oi} + b_o\). If the scalar loss has upstream gradient \(G = \partial L / \partial Y\), the chain rule sums over every place a parameter appears:

\[
\frac{\partial L}{\partial W_{oi}} = \sum_b G_{bo} X_{bi}, \qquad
\frac{\partial L}{\partial W} = G^{\mathsf T} X.
\]

The product has shape `(out, batch)` by `(batch, in)`, which is the shape of \(W\).

\[
\frac{\partial L}{\partial b_o} = \sum_b G_{bo}.
\]

The bias is shared by every example, so its gradient adds the examples. It does not average them. If \(L\) is a mean, the factor \(1/B\) is already inside \(G\).

\[
\frac{\partial L}{\partial X_{bi}} = \sum_o G_{bo} W_{oi}, \qquad
\frac{\partial L}{\partial X} = G W.
\]

`linear_backward` returns those three arrays. A hand-computed batch and a central-difference check both have to agree before module 1.8 stacks the layers.

## ReLU

If \(A = \operatorname{ReLU}(Z)\) and the upstream gradient is \(\partial L / \partial A\), then

\[
\frac{\partial L}{\partial Z} = \frac{\partial L}{\partial A} \odot \operatorname{relu\_grad}(Z),
\]

with a 1 on positive entries and a 0 on the rest, multiplied entry by entry. Negative units receive no gradient. That is the mechanism behind "this unit is off."

## Softmax and cross-entropy together

Separately, softmax and \(\log\) have awkward derivatives. Together they cancel. For one example with probabilities \(p = \operatorname{softmax}(z)\) and true class \(y\),

\[
\frac{\partial \ell}{\partial z_c} = p_c - \mathbf{1}_{c = y}.
\]

The gradient of the mean loss divides by the batch size:

\[
\frac{\partial L}{\partial z_c^{(b)}} = \frac{1}{B}\left(p_c^{(b)} - \mathbf{1}_{c = y_b}\right).
\]

Two equal logits and true class 0 give probabilities \((1/2,\ 1/2)\), so one example has gradient \((-1/2,\ 1/2)\). The same pair as a batch of two, with opposite labels, carries an extra factor \(1/2\). A finite-difference check against `mean_cross_entropy_from_logits` covers a less symmetric batch.

These three factors are the pieces module 1.8 will multiply together, from the logits back to the first weight matrix.
