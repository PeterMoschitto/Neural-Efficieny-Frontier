# 1.1 What one artificial neuron computes

A neuron in this lab is two steps, and the steps are different objects.

The **pre-activation** is an affine function of one input vector. For an input \(x \in \mathbb{R}^{n}\), a weight vector \(w \in \mathbb{R}^{n}\), and a bias \(b \in \mathbb{R}\),

\[
z = w \cdot x + b = \sum_{i=1}^{n} w_i x_i + b.
\]

The **output** is an activation applied to that scalar,

\[
a = \varphi(z).
\]

For the hidden units in the version-1 network, \(\varphi\) is ReLU:

\[
\varphi(z) = \max(z, 0).
\]

\(z\) can be negative. \(a\) cannot. Keeping those names apart matters once gradients show up: backprop differentiates the loss through \(\varphi\) and then through the dot product, and those are different factors.

## A number you can check by hand

\[
x = \begin{bmatrix} 1 \\ 2 \\ 3 \end{bmatrix}, \quad
w = \begin{bmatrix} 0.5 \\ -1 \\ 0.25 \end{bmatrix}, \quad
b = 0.1
\]

\[
z = (0.5)(1) + (-1)(2) + (0.25)(3) + 0.1 = 0.5 - 2 + 0.75 + 0.1 = -0.65
\]

\[
a = \max(-0.65, 0) = 0
\]

`tests/test_neuron.py` asserts those two values. The negative pre-activation is the useful case: a test that only feeds positive \(z\) would not notice if ReLU were missing. Module 1.2 writes this same sum as one row of a matrix multiply, and the test there checks that both forms still produce \(-0.65\).

## What this module refuses

`pre_activation` accepts two 1-D vectors of equal length. A batch shaped `(batch, features)` is rejected. Module 1.2 introduces the weight matrix and the batch dimension on purpose, including which side the features sit on. Silently squeezing a matrix here would hide that choice.

The ReLU subgradient at \(z = 0\) is also not defined here. The forward value is 0. The backward convention (we will use 0) belongs to module 1.8, where there is a gradient test to pin it down.

## Where this sits in the network

Version 1's network, defined in module 1.3, is 784 inputs, then a layer of 128 units like this one, ReLU, 64 units, ReLU, then 10 logits and a softmax. One unit does not add, train, or classify. It only makes the pre-activation and the activation impossible to confuse.
