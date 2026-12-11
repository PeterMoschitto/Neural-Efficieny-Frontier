# 1.5 Forward propagation

The forward pass is the network's prediction, before any learning. For a batch \(X\),

1. \(Z^{(1)} = X W^{(1)\mathsf T} + b^{(1)}\), then \(A^{(1)} = \operatorname{ReLU}(Z^{(1)})\).
2. \(Z^{(2)} = A^{(1)} W^{(2)\mathsf T} + b^{(2)}\), then \(A^{(2)} = \operatorname{ReLU}(Z^{(2)})\).
3. \(Z^{(3)} = A^{(2)} W^{(3)\mathsf T} + b^{(3)}\). These are the logits. They do not pass through ReLU.
4. \(P = \operatorname{softmax}(Z^{(3)})\). Row \(b\), column \(c\) is the model's probability that example \(b\) belongs to class \(c\).

`forward` keeps every intermediate. The pre-activations are the linear outputs. The hidden activations are the ReLU outputs, and each one is the input of the next layer. The last pre-activation is returned again as `logits`.

A two-layer numerical check fixes the meaning of "ReLU sits between the layers":

\[
X = \begin{bmatrix} 1 & -2 \end{bmatrix}, \quad
W^{(1)} = \begin{bmatrix} 1 & 1 \end{bmatrix}, \quad
Z^{(1)} = 1 - 2 = -1, \quad
A^{(1)} = 0.
\]

The output layer then sees a zero and returns its bias, \((0.5,\ -0.5)\). If the ReLU were skipped, that \(-1\) would be multiplied by the output weights and the logits would be \((-1.5,\ -3.5)\). The test locks the zero in place.

On the real widths, a batch of shape `(4, 784)` produces probabilities of shape `(4, 10)`, and each row sums to 1. The parameters are not changed by this pass.
