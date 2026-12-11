# 1.9 Gradient descent and Adam

A gradient says which way the loss increases. An optimizer steps the other way and returns a new set of parameters. The old arrays stay put, so a saved checkpoint cannot be quietly edited by a later step.

## SGD

With learning rate \(\eta\),

\[
W \leftarrow W - \eta \frac{\partial L}{\partial W}, \qquad
b \leftarrow b - \eta \frac{\partial L}{\partial b}.
\]

One call uses the gradient of one minibatch, which is why this is minibatch SGD rather than a step on the full training set. The test checks a hand subtraction: weights \((1,\ -2)\) and gradient \((0.2,\ -0.4)\) at learning rate \(0.1\) become \((0.98,\ -1.96)\).

## Adam

Adam keeps two running averages, both starting at zero. At step \(t\), with gradient \(g\),

\[
\begin{align*}
m &\leftarrow \beta_1 m + (1 - \beta_1)\, g, \\
v &\leftarrow \beta_2 v + (1 - \beta_2)\, g^2, \\
\hat m &= m / (1 - \beta_1^t), \\
\hat v &= v / (1 - \beta_2^t), \\
\theta &\leftarrow \theta - \eta\, \hat m / (\sqrt{\hat v} + \epsilon).
\end{align*}
\]

The divisions by \(1 - \beta^t\) correct the bias of starting from zero. At step 1 they cancel the \((1-\beta)\) factors, so \(\hat m = g\) and \(\hat v = g^2\), and the step is \(\eta\, g / (|g| + \epsilon)\). The defaults are \(\beta_1 = 0.9\), \(\beta_2 = 0.999\), \(\epsilon = 10^{-8}\), and, for Fashion-MNIST, \(\eta = 10^{-3}\).

The moments live in the optimizer. The checkpoint written in module 1.10 stores weights, biases, and metrics. It is a frozen baseline, not a paused Adam run.

## A network that has to memorize

Forty-eight random inputs, four classes, a small network. Adam is allowed 200 full-batch steps. The loss has to fall below \(0.05\) and the accuracy on those same rows has to reach 1. That catches a backward pass and an update that look locally right but do not actually learn. On the same problem, 40 Adam steps also finish at a lower loss than 40 SGD steps at learning rate \(0.1\).
