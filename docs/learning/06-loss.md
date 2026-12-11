# 1.6 Loss

Accuracy counts mistakes. Training needs a smoother signal: a single number that is small when the model assigns high probability to the true class and large when it does not. For labels \(y_b\) and predicted probabilities \(P\), the mean cross-entropy is

\[
L = -\frac{1}{B}\sum_{b=1}^{B} \log P_{b,\, y_b}.
\]

Two checks pin the definition down.

- A perfect row, probability 1 on the true class, has \(-\log 1 = 0\). The batch loss is 0.
- A uniform row over 10 classes has probability \(0.1\) on the true class, so the loss is \(\log 10\), about 2.303. Every untrained, symmetric guess on Fashion-MNIST sits near here. Training has to push the loss down from that neighborhood.

A true-class probability of exactly 0 makes \(-\log 0\) infinite. That is the definition, and the probability form of the function reports it.

The form used on real logits avoids taking that logarithm of a softmax. For one example,

\[
-\log \operatorname{softmax}(z)_{y} = \log\sum_k \exp(z_k) - z_y.
\]

Subtracting the max logit before the exponential, then adding it back outside the log, keeps the value finite when every score is large. Two equal logits put probability \(1/2\) on either class, so the loss is \(\log 2\). Adding the same constant to every logit does not change the loss: only the differences between scores matter.
