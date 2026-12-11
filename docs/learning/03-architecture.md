# 1.3 The version-1 network

Fashion-MNIST images are 28 by 28 grayscale pixels. Flattening one image gives 784 numbers. The lab classifies each image as one of 10 clothing types, so the network ends in 10 scores.

The widths are fixed for version 1:

\[
784 \rightarrow 128 \rightarrow 64 \rightarrow 10.
\]

The two middle widths are hidden layers. 128 and 64 are large enough for a later pruning or low-rank experiment to remove something, and small enough that a from-scratch NumPy training run stays easy to inspect. They are not a claim about the best architecture.

Each arrow is one linear layer. The parameter count is

\[
\begin{align*}
128 \times 784 + 128 &= 100\,480, \\
64 \times 128 + 64 &= 8\,256, \\
10 \times 64 + 10 &= 650.
\end{align*}
\]

That is 109,386 stored numbers. `count_parameters` returns this. Most of them sit in the first matrix. A conversion that does not shrink that matrix has not touched most of the model.

Hidden weights are drawn from a normal distribution with variance \(2 / \text{fan\_in}\) (He initialization). ReLU will delete every negative pre-activation, and the extra factor of 2 keeps the scale of the surviving values from collapsing as layers stack. The last layer is read by softmax rather than ReLU, so its variance is \(2 / (\text{fan\_in} + \text{fan\_out})\) (Xavier). Biases start at zero. The seed passed to `initialize_mlp` fixes the draw.
