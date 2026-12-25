"""Float64 PyTorch forward for converted transformer parameters.

LayerNorm, the tanh GELU approximation, and attention follow the NumPy
definitions so a dual timing can require matching test accuracy. This is not
``nn.TransformerEncoder``.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import torch

from nef.transformer.convert import TransformerConfiguration
from nef.transformer.ffn import FFNParameters, assert_no_gelu_between_paired_factors
from nef.transformer.int8 import QuantizedLinear, TransformerInt8
from nef.transformer.model import (
    D_HEAD,
    D_MODEL,
    SEQ_LEN,
    TransformerParameters,
    block_n_heads,
)
from nef.transformer.patches import N_PATCHES, PATCH_DIM, extract_patches

Array = np.ndarray
Predict = Callable[[Array], Array]

_GELU_INNER = math.sqrt(2.0 / math.pi)
_LN_EPS = 1e-5


def _tensor(array: Array) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(array, dtype=np.float64))


def _linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    return x @ weight.T + bias


def _gelu(x: torch.Tensor) -> torch.Tensor:
    inner = _GELU_INNER * (x + 0.044715 * x * x * x)
    return 0.5 * x * (1.0 + torch.tanh(inner))


def _layer_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    mean = x.mean(dim=-1, keepdim=True)
    centered = x - mean
    variance = (centered * centered).mean(dim=-1, keepdim=True)
    inv_std = torch.rsqrt(variance + _LN_EPS)
    return centered * inv_std * weight + bias


def _ffn(x: torch.Tensor, ffn: FFNParameters) -> torch.Tensor:
    if ffn.is_factored or len(ffn.weights) == 3:
        assert_no_gelu_between_paired_factors(ffn)
    current = x
    for weight, bias, activation in zip(ffn.weights, ffn.biases, ffn.activations, strict=True):
        current = _linear(current, _tensor(weight), _tensor(bias))
        if activation == "gelu":
            current = _gelu(current)
        elif activation != "identity":
            raise ValueError(f"FFN activation must be gelu or identity, got {activation}")
    return current


def _split_heads(x: torch.Tensor, n_heads: int) -> torch.Tensor:
    batch, seq, width = x.shape
    if width % n_heads != 0:
        raise ValueError(f"attention width {width} is not divisible by n_heads {n_heads}")
    d_head = width // n_heads
    return x.reshape(batch, seq, n_heads, d_head).transpose(1, 2)


def _merge_heads(x: torch.Tensor) -> torch.Tensor:
    batch, n_heads, seq, d_head = x.shape
    return x.transpose(1, 2).reshape(batch, seq, n_heads * d_head)


def _attention(
    x: torch.Tensor,
    w_qkv: torch.Tensor,
    b_qkv: torch.Tensor,
    w_o: torch.Tensor,
    b_o: torch.Tensor,
    n_heads: int,
) -> torch.Tensor:
    batch, seq, d_model = x.shape
    if w_qkv.shape[0] % 3 != 0:
        raise ValueError(f"QKV output width {w_qkv.shape[0]} is not divisible by 3")
    width = int(w_qkv.shape[0] // 3)
    if w_o.shape[1] != width:
        raise ValueError(f"W_o input width {w_o.shape[1]} must equal attention width {width}")
    if w_o.shape[0] != d_model:
        raise ValueError(f"W_o output width {w_o.shape[0]} must equal d_model {d_model}")
    if width != n_heads * D_HEAD:
        raise ValueError(
            f"attention width {width} does not match {n_heads} heads of width {D_HEAD}"
        )
    flat = x.reshape(batch * seq, d_model)
    qkv = _linear(flat, w_qkv, b_qkv).reshape(batch, seq, 3, width)
    query = _split_heads(qkv[:, :, 0, :], n_heads)
    key = _split_heads(qkv[:, :, 1, :], n_heads)
    value = _split_heads(qkv[:, :, 2, :], n_heads)
    d_head = width // n_heads
    scores = (query @ key.transpose(-1, -2)) / math.sqrt(d_head)
    weights = torch.softmax(scores, dim=-1)
    combined = _merge_heads(weights @ value)
    return _linear(combined.reshape(batch * seq, width), w_o, b_o).reshape(batch, seq, d_model)


def _scaled_linear(x: torch.Tensor, layer: QuantizedLinear) -> torch.Tensor:
    codes = torch.from_numpy(np.ascontiguousarray(layer.codes)).to(torch.int8)
    scales = _tensor(layer.scales)
    bias = _tensor(layer.bias)
    return (x @ codes.to(torch.float64).T) * scales + bias


def logits_torch(params: TransformerParameters, images: Array) -> Array:
    """Return logits for tests that compare against the NumPy forward."""
    patches = extract_patches(images)
    batch = patches.shape[0]
    flat_patches = _tensor(patches.reshape(batch * N_PATCHES, PATCH_DIM))
    with torch.no_grad():
        embedded = _linear(flat_patches, _tensor(params.patch_w), _tensor(params.patch_b))
        embedded = embedded.reshape(batch, N_PATCHES, D_MODEL)
        class_tokens = _tensor(params.class_token).expand(batch, -1, -1)
        tokens = torch.cat([class_tokens, embedded], dim=1) + _tensor(params.positions)
        current = tokens
        for block in params.blocks:
            n_heads = block_n_heads(block)
            normed = _layer_norm(current, _tensor(block.ln1_weight), _tensor(block.ln1_bias))
            attended = _attention(
                normed,
                _tensor(block.w_qkv),
                _tensor(block.b_qkv),
                _tensor(block.w_o),
                _tensor(block.b_o),
                n_heads,
            )
            current = current + attended
            normed2 = _layer_norm(current, _tensor(block.ln2_weight), _tensor(block.ln2_bias))
            flat = normed2.reshape(batch * SEQ_LEN, D_MODEL)
            projected = _ffn(flat, block.ffn).reshape(batch, SEQ_LEN, D_MODEL)
            current = current + projected
        normalized = _layer_norm(
            current, _tensor(params.final_ln_weight), _tensor(params.final_ln_bias)
        )
        logits = _linear(
            normalized[:, 0, :], _tensor(params.classifier_w), _tensor(params.classifier_b)
        )
    return logits.detach().cpu().numpy()


def predict_torch_float(params: TransformerParameters) -> Predict:
    """Return a probability function that runs the float64 forward on CPU."""

    def predict(images: Array, _params=params) -> Array:
        logits = logits_torch(_params, images)
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp_scores = np.exp(shifted)
        return exp_scores / np.sum(exp_scores, axis=1, keepdims=True)

    return predict


def _attention_scaled(
    x: torch.Tensor,
    qkv: QuantizedLinear,
    out: QuantizedLinear,
    n_heads: int,
) -> torch.Tensor:
    batch, seq, d_model = x.shape
    width = int(qkv.codes.shape[0] // 3)
    if out.codes.shape[1] != width:
        raise ValueError(
            f"scaled W_o input width {out.codes.shape[1]} must equal attention width {width}"
        )
    flat = x.reshape(batch * seq, d_model)
    qkv_out = _scaled_linear(flat, qkv).reshape(batch, seq, 3, width)
    query = _split_heads(qkv_out[:, :, 0, :], n_heads)
    key = _split_heads(qkv_out[:, :, 1, :], n_heads)
    value = _split_heads(qkv_out[:, :, 2, :], n_heads)
    d_head = width // n_heads
    scores = (query @ key.transpose(-1, -2)) / math.sqrt(d_head)
    weights = torch.softmax(scores, dim=-1)
    combined = _merge_heads(weights @ value)
    return _scaled_linear(combined.reshape(batch * seq, width), out).reshape(batch, seq, d_model)


def predict_torch_int8_scaled(network: TransformerInt8) -> Predict:
    """Return the scaled INT8 path, float64 accumulation, matching NumPy."""

    def predict(images: Array, _network=network) -> Array:
        patches = extract_patches(images)
        batch = patches.shape[0]
        flat_patches = _tensor(patches.reshape(batch * N_PATCHES, PATCH_DIM))
        with torch.no_grad():
            embedded = _scaled_linear(flat_patches, _network.patch).reshape(
                batch, N_PATCHES, D_MODEL
            )
            class_tokens = _tensor(_network.class_token).expand(batch, -1, -1)
            current = torch.cat([class_tokens, embedded], dim=1) + _tensor(_network.positions)
            for block in _network.blocks:
                d_model = int(block.out.codes.shape[0])
                n_heads = int(block.out.codes.shape[1]) // D_HEAD
                if n_heads < 1:
                    raise ValueError("a scaled block needs at least one attention head")
                normed = _layer_norm(
                    current, _tensor(block.ln1_weight), _tensor(block.ln1_bias)
                )
                attended = _attention_scaled(normed, block.qkv, block.out, n_heads)
                current = current + attended
                normed2 = _layer_norm(
                    current, _tensor(block.ln2_weight), _tensor(block.ln2_bias)
                )
                flat = normed2.reshape(batch * SEQ_LEN, d_model)
                hidden = flat
                for layer, activation in zip(
                    block.ffn_maps, block.ffn_activations, strict=True
                ):
                    hidden = _scaled_linear(hidden, layer)
                    if activation == "gelu":
                        hidden = _gelu(hidden)
                    elif activation != "identity":
                        raise ValueError(
                            f"FFN activation must be gelu or identity, got {activation}"
                        )
                projected = hidden.reshape(batch, SEQ_LEN, d_model)
                current = current + projected
            normalized = _layer_norm(
                current, _tensor(_network.final_ln_weight), _tensor(_network.final_ln_bias)
            )
            logits = _scaled_linear(normalized[:, 0, :], _network.classifier)
        scores = logits.detach().cpu().numpy()
        shifted = scores - np.max(scores, axis=1, keepdims=True)
        exp_scores = np.exp(shifted)
        return exp_scores / np.sum(exp_scores, axis=1, keepdims=True)

    return predict


def predict_configuration_torch(config: TransformerConfiguration) -> Predict:
    """Return the PyTorch probability function for one transformer configuration."""
    if config.forward_path == "int8_scaled":
        if config.int8 is None:
            raise ValueError(f"{config.name} uses the scaled path and has no INT8 weights")
        return predict_torch_int8_scaled(config.int8)
    return predict_torch_float(config.params)
