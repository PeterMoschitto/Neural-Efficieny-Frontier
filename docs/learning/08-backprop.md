# 1.8 Backpropagation

Module 1.7 computed one layer's gradient, given an upstream gradient. Backpropagation is the walk that produces that upstream gradient for every layer, starting from the loss.

For a batch \(X\) and labels \(y\):

1. Run the forward pass and keep every pre-activation and every hidden activation.
2. Set \(G^{(L)} = \partial L / \partial Z^{(L)}\) from softmax cross-entropy. The last layer has no ReLU, so this gradient enters the linear backward directly.
3. `linear_backward` returns \(\partial L / \partial W^{(L)}\), \(\partial L / \partial b^{(L)}\), and \(\partial L / \partial A^{(L-1)}\).
4. On the hidden layer below, multiply by the ReLU derivative before continuing:

\[
\frac{\partial L}{\partial Z^{(L-1)}} = \frac{\partial L}{\partial A^{(L-1)}} \odot \operatorname{relu\_grad}(Z^{(L-1)}).
\]

5. Repeat until layer 0. The gradient with respect to the input pixels is produced and thrown away. Pixels are data, not parameters.

A unit whose pre-activation is negative has ReLU derivative 0. Nothing above that unit can change the first-layer weights that feed it, at least not through the examples where it is off. The test that sets a hidden bias to \(-5\) checks this: the first-layer gradient is zero, and the second-layer weight gradient is zero because that layer sees a zero activation. The output bias still has a gradient, because the logits are that bias and the labels still prefer one class.

The other check does not trust the algebra. On a tiny network, every weight and every bias is nudged up and down by \(10^{-5}\), the loss is recomputed by the forward pass alone, and the slope is compared with `backward`. Relative error has to sit around \(10^{-4}\) or below. That is the gate for training.
