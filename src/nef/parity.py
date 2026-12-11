"""A PyTorch copy of the NumPy MLP, used as a witness.

The NumPy network remains the system under study. This module rebuilds the
same stack, copies its weights, and checks two things. On one shared batch,
the logits and every parameter gradient should agree. Trained with the same
initialization, the same minibatches, and the same Adam settings, the
Fashion-MNIST test accuracy should land next to the NumPy baseline.

Both sides use float64. A float32 network would drift for a dtype reason, and
that would not say anything about the backward pass.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from nef.data.fashion_mnist import load_fashion_mnist
from nef.nn.backward import ParameterGradients, backward
from nef.nn.mlp import MLPParameters, forward, initialize_mlp
from nef.nn.optim import Adam
from nef.train import (
    EpochRecord,
    TrainConfig,
    load_checkpoint,
    minibatch_indices,
    split_train_validation,
)

Array = np.ndarray


class TorchMLP(nn.Module):
    """Linear layers with ReLU on every hidden pre-activation, logits at the end."""

    def __init__(self, sizes: tuple[int, ...]) -> None:
        super().__init__()
        if len(sizes) < 2:
            raise ValueError(f"sizes must include an input and an output width, got {sizes}")
        self.layers = nn.ModuleList(
            nn.Linear(fan_in, fan_out, bias=True) for fan_in, fan_out in zip(sizes, sizes[1:])
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        last = len(self.layers) - 1
        for index, layer in enumerate(self.layers):
            x = layer(x)
            if index < last:
                x = torch.relu(x)
        return x


def module_from_parameters(params: MLPParameters) -> TorchMLP:
    """Copy NumPy weights into a float64 module. The module does not share memory."""
    sizes = (params.weights[0].shape[1],) + tuple(weight.shape[0] for weight in params.weights)
    module = TorchMLP(sizes).double()
    with torch.no_grad():
        for layer, weight, bias in zip(module.layers, params.weights, params.biases, strict=True):
            layer.weight.copy_(torch.from_numpy(np.ascontiguousarray(weight)))
            layer.bias.copy_(torch.from_numpy(np.ascontiguousarray(bias)))
    return module


def parameters_from_module(module: TorchMLP) -> MLPParameters:
    """Read a float64 module's weights back into NumPy parameters."""
    weights = tuple(
        layer.weight.detach().cpu().numpy().copy() for layer in module.layers
    )
    biases = tuple(layer.bias.detach().cpu().numpy().copy() for layer in module.layers)
    return MLPParameters(weights, biases)


def torch_loss_and_gradients(
    params: MLPParameters, x: Array, labels: Array
) -> tuple[float, ParameterGradients]:
    """Mean cross-entropy and parameter gradients from PyTorch on one batch."""
    module = module_from_parameters(params)
    inputs = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float64))
    class_ids = torch.from_numpy(np.ascontiguousarray(labels))
    module.zero_grad(set_to_none=True)
    logits = module(inputs)
    loss = nn.functional.cross_entropy(logits, class_ids)
    loss.backward()
    missing = [
        index
        for index, layer in enumerate(module.layers)
        if layer.weight.grad is None or layer.bias.grad is None
    ]
    if missing:
        raise RuntimeError(f"PyTorch produced no gradient for layers {missing}")
    gradients = ParameterGradients(
        tuple(layer.weight.grad.detach().cpu().numpy().copy() for layer in module.layers),
        tuple(layer.bias.grad.detach().cpu().numpy().copy() for layer in module.layers),
    )
    return float(loss.detach().cpu()), gradients


def max_gradient_difference(params: MLPParameters, x: Array, labels: Array) -> float:
    """Largest absolute gap between the NumPy and PyTorch gradients on one batch."""
    _numpy_loss, numpy_grads = backward(x, labels, params)
    _torch_loss, torch_grads = torch_loss_and_gradients(params, x, labels)
    gaps = [
        np.max(np.abs(left - right))
        for left, right in zip(
            numpy_grads.weights + numpy_grads.biases,
            torch_grads.weights + torch_grads.biases,
            strict=True,
        )
    ]
    return float(max(gaps))


def numpy_and_torch_logits(params: MLPParameters, x: Array) -> tuple[Array, Array]:
    """Return ``(numpy_logits, torch_logits)`` for the same weights and batch."""
    numpy_logits = forward(x, params).logits
    module = module_from_parameters(params)
    with torch.no_grad():
        torch_logits = module(torch.from_numpy(np.ascontiguousarray(x, dtype=np.float64)))
    return numpy_logits, torch_logits.cpu().numpy()


def adam_parameters_after_shared_steps(
    params: MLPParameters,
    batches: tuple[tuple[Array, Array], ...],
    learning_rate: float,
) -> tuple[MLPParameters, MLPParameters]:
    """Apply the same Adam steps on both sides. Returns ``(numpy, torch)``."""
    numpy_params = params
    numpy_optimizer = Adam(learning_rate=learning_rate)
    module = module_from_parameters(params)
    torch_optimizer = torch.optim.Adam(
        module.parameters(), lr=learning_rate, betas=(0.9, 0.999), eps=1e-8
    )
    for inputs, labels in batches:
        _loss, grads = backward(inputs, labels, numpy_params)
        numpy_params = numpy_optimizer.step(numpy_params, grads)
        torch_inputs = torch.from_numpy(np.ascontiguousarray(inputs, dtype=np.float64))
        torch_labels = torch.from_numpy(np.ascontiguousarray(labels))
        torch_optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(module(torch_inputs), torch_labels)
        loss.backward()
        torch_optimizer.step()
    return numpy_params, parameters_from_module(module)


def train_torch_matched(
    train_images: Array,
    train_labels: Array,
    test_images: Array,
    test_labels: Array,
    config: TrainConfig | None = None,
) -> tuple[float, float, int, tuple[EpochRecord, ...]]:
    """Train a float64 PyTorch copy with the NumPy initialization and batch order.

    Returns ``(test_loss, test_accuracy, best_epoch, history)``. Validation
    and early stopping follow the NumPy trainer. The test set is scored once,
    on the restored weights.
    """
    config = TrainConfig() if config is None else config
    train_x, train_y, val_x, val_y = split_train_validation(
        train_images, train_labels, config.validation_size
    )
    module = module_from_parameters(initialize_mlp(config.seed))
    optimizer = torch.optim.Adam(
        module.parameters(),
        lr=config.learning_rate,
        betas=(0.9, 0.999),
        eps=1e-8,
    )
    order = np.random.default_rng(config.seed)
    history: list[EpochRecord] = []
    best_state = _state_copy(module)
    best_epoch = 0
    best_accuracy = -1.0
    epochs_without_improvement = 0

    for epoch in range(1, config.epochs + 1):
        train_loss = _run_torch_epoch(module, optimizer, train_x, train_y, config.batch_size, order)
        _train_loss, train_accuracy = _evaluate(module, train_x, train_y, config.eval_batch_size)
        val_loss, val_accuracy = _evaluate(module, val_x, val_y, config.eval_batch_size)
        history.append(EpochRecord(epoch, train_loss, train_accuracy, val_loss, val_accuracy))
        print(
            f"torch epoch {epoch:02d}  train loss {train_loss:.4f}  acc {train_accuracy:.4f}  "
            f"val loss {val_loss:.4f}  acc {val_accuracy:.4f}",
            flush=True,
        )
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            best_epoch = epoch
            best_state = _state_copy(module)
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= config.patience:
                print(f"torch early stop at epoch {epoch}; restored epoch {best_epoch}", flush=True)
                break

    module.load_state_dict(best_state)
    test_loss, test_accuracy = _evaluate(module, test_images, test_labels, config.eval_batch_size)
    print(
        f"torch test loss {test_loss:.4f}  acc {test_accuracy:.4f}  "
        f"(weights from epoch {best_epoch})",
        flush=True,
    )
    return test_loss, test_accuracy, best_epoch, tuple(history)


def _run_torch_epoch(module, optimizer, x, y, batch_size: int, rng: np.random.Generator) -> float:
    module.train()
    total_loss = 0.0
    seen = 0
    for batch in minibatch_indices(x.shape[0], batch_size, rng):
        inputs = torch.from_numpy(np.ascontiguousarray(x[batch], dtype=np.float64))
        labels = torch.from_numpy(np.ascontiguousarray(y[batch]))
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(module(inputs), labels)
        loss.backward()
        optimizer.step()
        count = batch.size
        total_loss += float(loss.detach().cpu()) * count
        seen += count
    return total_loss / seen


@torch.no_grad()
def _evaluate(module: TorchMLP, x: Array, y: Array, batch_size: int) -> tuple[float, float]:
    module.eval()
    total_loss = 0.0
    correct = 0
    for start in range(0, x.shape[0], batch_size):
        stop = min(start + batch_size, x.shape[0])
        inputs = torch.from_numpy(np.ascontiguousarray(x[start:stop], dtype=np.float64))
        labels = torch.from_numpy(np.ascontiguousarray(y[start:stop]))
        logits = module(inputs)
        loss = nn.functional.cross_entropy(logits, labels)
        total_loss += float(loss) * (stop - start)
        correct += int(torch.sum(torch.argmax(logits, dim=1) == labels))
    module.train()
    count = x.shape[0]
    return total_loss / count, correct / count


def _state_copy(module: TorchMLP) -> dict[str, torch.Tensor]:
    return {name: tensor.detach().cpu().clone() for name, tensor in module.state_dict().items()}


def main(argv: list[str] | None = None) -> None:
    """Compare one shared-batch gradient, then train the matched PyTorch run."""
    parser = argparse.ArgumentParser(description="Check the NumPy MLP against a float64 PyTorch copy.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("experiments/runs/fashion-mnist-baseline.npz"),
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args(argv)

    dataset = load_fashion_mnist(args.data_dir)
    trained = load_checkpoint(args.checkpoint)
    batch = dataset.test_images[:128]
    labels = dataset.test_labels[:128]
    gap = max_gradient_difference(trained.params, batch, labels)
    numpy_loss, _grads = backward(batch, labels, trained.params)
    torch_loss, _torch_grads = torch_loss_and_gradients(trained.params, batch, labels)
    print(
        f"shared batch  numpy loss {numpy_loss:.6f}  torch loss {torch_loss:.6f}  "
        f"max |gradient difference| {gap:.3e}",
        flush=True,
    )
    test_loss, test_accuracy, best_epoch, _history = train_torch_matched(
        dataset.train_images,
        dataset.train_labels,
        dataset.test_images,
        dataset.test_labels,
        TrainConfig(seed=args.seed, epochs=args.epochs),
    )
    print(
        f"numpy checkpoint test acc {trained.test_accuracy:.4f}  "
        f"torch test acc {test_accuracy:.4f}  best epoch {best_epoch}  "
        f"torch test loss {test_loss:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
