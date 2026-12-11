# 1.4 Activation functions

A linear layer can only build weighted sums. Stacking weighted sums, with no function in between, is still one weighted sum. ReLU is the function between the hidden layers:

\[
\operatorname{ReLU}(z) = \max(z, 0).
\]

Applied to a matrix, it acts on each entry independently. Positive evidence passes through. Negative evidence becomes 0. At exactly 0 the forward value is 0.

The derivative, which the chain rule will multiply by, is

\[
\frac{d}{dz}\operatorname{ReLU}(z) =
\begin{cases}
1 & z > 0, \\
0 & z \le 0.
\end{cases}
\]

The value at 0 is a choice of subgradient. This lab uses 0. `relu_grad` implements that choice. It is not yet applied inside a full backward pass.

The last layer does something different. Its 10 numbers are scores, called logits, not probabilities. Softmax turns one row of logits \(z\) into a distribution:

\[
\operatorname{softmax}(z)_c = \frac{\exp(z_c)}{\sum_k \exp(z_k)}.
\]

Every output is positive, and the row sums to 1. A larger logit gets a larger share.

The formula is computed after subtracting the largest logit in the row. That subtraction cancels between the numerator and the denominator, so the probabilities do not change, but \(\exp(1000)\) never has to be evaluated. A row of huge equal logits is a uniform distribution, and it stays finite.
