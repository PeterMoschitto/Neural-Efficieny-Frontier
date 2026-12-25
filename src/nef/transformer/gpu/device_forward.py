"""Float32 transformer forwards on a stated device from NumPy weights."""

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
from nef.transformer.patches import IMAGE_SIZE, N_PATCHES, PATCH_DIM, PATCH_SIZE

Array = np.ndarray
Predict = Callable[[Array], Array]
ResidentForward = Callable[[torch.Tensor], torch.Tensor]

_GELU_INNER = math.sqrt(2.0 / math.pi)
_LN_EPS = 1e-5


def _to_device(array: Array, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(array)).to(device=device, dtype=dtype)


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


def _extract_patches(images: torch.Tensor) -> torch.Tensor:
    """Return patches ``(batch, n_patches, patch_dim)`` from device images."""
    if images.ndim == 2 and images.shape[1] == IMAGE_SIZE * IMAGE_SIZE:
        batch = images.reshape(images.shape[0], IMAGE_SIZE, IMAGE_SIZE)
    elif images.ndim == 3 and images.shape[1] == IMAGE_SIZE and images.shape[2] == IMAGE_SIZE:
        batch = images
    else:
        raise ValueError(
            f"images must be (batch, 784) or (batch, 28, 28), got {tuple(images.shape)}"
        )
    side = IMAGE_SIZE // PATCH_SIZE
    grid = batch.reshape(batch.shape[0], side, PATCH_SIZE, side, PATCH_SIZE)
    grid = grid.permute(0, 1, 3, 2, 4)
    return grid.reshape(batch.shape[0], side * side, PATCH_SIZE * PATCH_SIZE)


def _ffn(
    x: torch.Tensor,
    weights: tuple[torch.Tensor, ...],
    biases: tuple[torch.Tensor, ...],
    activations: tuple[str, ...],
) -> torch.Tensor:
    current = x
    for weight, bias, activation in zip(weights, biases, activations, strict=True):
        current = _linear(current, weight, bias)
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


def _load_ffn(
    ffn: FFNParameters,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...], tuple[str, ...]]:
    if ffn.is_factored or len(ffn.weights) == 3:
        assert_no_gelu_between_paired_factors(ffn)
    weights = tuple(_to_device(weight, device, dtype) for weight in ffn.weights)
    biases = tuple(_to_device(bias, device, dtype) for bias in ffn.biases)
    return weights, biases, ffn.activations


def build_float_forward(
    params: TransformerParameters,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> ResidentForward:
    """Return a logits forward that runs on ``device`` from resident images."""
    patch_w = _to_device(params.patch_w, device, dtype)
    patch_b = _to_device(params.patch_b, device, dtype)
    class_token = _to_device(params.class_token, device, dtype)
    positions = _to_device(params.positions, device, dtype)
    final_ln_w = _to_device(params.final_ln_weight, device, dtype)
    final_ln_b = _to_device(params.final_ln_bias, device, dtype)
    classifier_w = _to_device(params.classifier_w, device, dtype)
    classifier_b = _to_device(params.classifier_b, device, dtype)

    blocks = []
    for block in params.blocks:
        n_heads = block_n_heads(block)
        ffn_w, ffn_b, ffn_act = _load_ffn(block.ffn, device, dtype)
        blocks.append(
            (
                n_heads,
                _to_device(block.ln1_weight, device, dtype),
                _to_device(block.ln1_bias, device, dtype),
                _to_device(block.w_qkv, device, dtype),
                _to_device(block.b_qkv, device, dtype),
                _to_device(block.w_o, device, dtype),
                _to_device(block.b_o, device, dtype),
                _to_device(block.ln2_weight, device, dtype),
                _to_device(block.ln2_bias, device, dtype),
                ffn_w,
                ffn_b,
                ffn_act,
            )
        )

    def forward(images: torch.Tensor) -> torch.Tensor:
        patches = _extract_patches(images)
        batch = patches.shape[0]
        flat = patches.reshape(batch * N_PATCHES, PATCH_DIM)
        embedded = _linear(flat, patch_w, patch_b).reshape(batch, N_PATCHES, D_MODEL)
        tokens = torch.cat([class_token.expand(batch, -1, -1), embedded], dim=1) + positions
        current = tokens
        for (
            n_heads,
            ln1_w,
            ln1_b,
            w_qkv,
            b_qkv,
            w_o,
            b_o,
            ln2_w,
            ln2_b,
            ffn_w,
            ffn_b,
            ffn_act,
        ) in blocks:
            normed = _layer_norm(current, ln1_w, ln1_b)
            attended = _attention(normed, w_qkv, b_qkv, w_o, b_o, n_heads)
            current = current + attended
            normed2 = _layer_norm(current, ln2_w, ln2_b)
            flat_tokens = normed2.reshape(batch * SEQ_LEN, D_MODEL)
            projected = _ffn(flat_tokens, ffn_w, ffn_b, ffn_act).reshape(
                batch, SEQ_LEN, D_MODEL
            )
            current = current + projected
        normalized = _layer_norm(current, final_ln_w, final_ln_b)
        return _linear(normalized[:, 0, :], classifier_w, classifier_b)

    return forward


def _scaled_linear(
    x: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    return (x @ codes.to(dtype=x.dtype).T) * scales + bias


def _attention_scaled(
    x: torch.Tensor,
    qkv_codes: torch.Tensor,
    qkv_scales: torch.Tensor,
    qkv_bias: torch.Tensor,
    out_codes: torch.Tensor,
    out_scales: torch.Tensor,
    out_bias: torch.Tensor,
    n_heads: int,
) -> torch.Tensor:
    batch, seq, d_model = x.shape
    width = int(qkv_codes.shape[0] // 3)
    if out_codes.shape[1] != width:
        raise ValueError(
            f"scaled W_o input width {out_codes.shape[1]} must equal attention width {width}"
        )
    flat = x.reshape(batch * seq, d_model)
    qkv_out = _scaled_linear(flat, qkv_codes, qkv_scales, qkv_bias).reshape(
        batch, seq, 3, width
    )
    query = _split_heads(qkv_out[:, :, 0, :], n_heads)
    key = _split_heads(qkv_out[:, :, 1, :], n_heads)
    value = _split_heads(qkv_out[:, :, 2, :], n_heads)
    d_head = width // n_heads
    scores = (query @ key.transpose(-1, -2)) / math.sqrt(d_head)
    weights = torch.softmax(scores, dim=-1)
    combined = _merge_heads(weights @ value)
    return _scaled_linear(
        combined.reshape(batch * seq, width), out_codes, out_scales, out_bias
    ).reshape(batch, seq, d_model)


def _load_quantized(
    layer: QuantizedLinear,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    codes = torch.from_numpy(np.ascontiguousarray(layer.codes)).to(
        device=device, dtype=torch.int8
    )
    scales = _to_device(layer.scales, device, dtype)
    bias = _to_device(layer.bias, device, dtype)
    return codes, scales, bias


def build_scaled_forward(
    network: TransformerInt8,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> ResidentForward:
    """Return a logits forward for the scaled INT8 path on ``device``."""
    patch = _load_quantized(network.patch, device, dtype)
    class_token = _to_device(network.class_token, device, dtype)
    positions = _to_device(network.positions, device, dtype)
    final_ln_w = _to_device(network.final_ln_weight, device, dtype)
    final_ln_b = _to_device(network.final_ln_bias, device, dtype)
    classifier = _load_quantized(network.classifier, device, dtype)

    blocks = []
    for block in network.blocks:
        if len(block.ffn_maps) != 2:
            raise ValueError("GPU scaled INT8 expects dense two-map FFNs")
        d_model = int(block.out.codes.shape[0])
        n_heads = int(block.out.codes.shape[1]) // D_HEAD
        if n_heads < 1:
            raise ValueError("a scaled block needs at least one attention head")
        blocks.append(
            (
                n_heads,
                d_model,
                _to_device(block.ln1_weight, device, dtype),
                _to_device(block.ln1_bias, device, dtype),
                *_load_quantized(block.qkv, device, dtype),
                *_load_quantized(block.out, device, dtype),
                _to_device(block.ln2_weight, device, dtype),
                _to_device(block.ln2_bias, device, dtype),
                *_load_quantized(block.ff1, device, dtype),
                *_load_quantized(block.ff2, device, dtype),
            )
        )

    def forward(images: torch.Tensor) -> torch.Tensor:
        patches = _extract_patches(images)
        batch = patches.shape[0]
        flat = patches.reshape(batch * N_PATCHES, PATCH_DIM)
        embedded = _scaled_linear(flat, *patch).reshape(batch, N_PATCHES, D_MODEL)
        current = torch.cat([class_token.expand(batch, -1, -1), embedded], dim=1) + positions
        for (
            n_heads,
            d_model,
            ln1_w,
            ln1_b,
            qkv_c,
            qkv_s,
            qkv_b,
            out_c,
            out_s,
            out_b,
            ln2_w,
            ln2_b,
            ff1_c,
            ff1_s,
            ff1_b,
            ff2_c,
            ff2_s,
            ff2_b,
        ) in blocks:
            normed = _layer_norm(current, ln1_w, ln1_b)
            attended = _attention_scaled(
                normed, qkv_c, qkv_s, qkv_b, out_c, out_s, out_b, n_heads
            )
            current = current + attended
            normed2 = _layer_norm(current, ln2_w, ln2_b)
            flat_tokens = normed2.reshape(batch * SEQ_LEN, d_model)
            hidden = _gelu(_scaled_linear(flat_tokens, ff1_c, ff1_s, ff1_b))
            projected = _scaled_linear(hidden, ff2_c, ff2_s, ff2_b).reshape(
                batch, SEQ_LEN, d_model
            )
            current = current + projected
        normalized = _layer_norm(current, final_ln_w, final_ln_b)
        return _scaled_linear(normalized[:, 0, :], *classifier)

    return forward


def build_resident_forward(
    config: TransformerConfiguration,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> ResidentForward:
    """Return the device-resident logits forward for one configuration."""
    if config.forward_path == "int8_scaled":
        if config.int8 is None:
            raise ValueError(f"{config.name} uses the scaled path and has no INT8 weights")
        return build_scaled_forward(config.int8, device=device, dtype=dtype)
    return build_float_forward(config.params, device=device, dtype=dtype)


def predict_configuration_device(
    config: TransformerConfiguration,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> Predict:
    """Return a probability function that runs on ``device``."""
    forward = build_resident_forward(config, device=device, dtype=dtype)

    def predict(images: Array, _forward=forward, _device=device, _dtype=dtype) -> Array:
        inputs = torch.from_numpy(np.ascontiguousarray(images, dtype=np.float64)).to(
            device=_device, dtype=_dtype
        )
        with torch.no_grad():
            logits = _forward(inputs)
            probabilities = torch.softmax(logits, dim=1)
        return probabilities.detach().cpu().numpy().astype(np.float64, copy=False)

    return predict
