"""Weight-only INT8 for the patch transformer: dequant and scaled paths."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nef.convert.int8 import quantize_matrix
from nef.nn.activations import softmax
from nef.nn.loss import mean_cross_entropy
from nef.transformer.attention import merge_heads, split_heads
from nef.transformer.ffn import FFNParameters, assert_no_gelu_between_paired_factors
from nef.transformer.model import (
    BlockParameters,
    D_HEAD,
    D_MODEL,
    SEQ_LEN,
    TransformerParameters,
)
from nef.transformer.ops import gelu, layer_norm
from nef.transformer.patches import N_PATCHES, PATCH_DIM, extract_patches

Array = np.ndarray


@dataclass(frozen=True)
class QuantizedLinear:
    """One weight matrix as int8 codes and a positive scale per output unit."""

    codes: Array
    scales: Array
    bias: Array

    def __post_init__(self) -> None:
        codes = np.array(self.codes, dtype=np.int8, copy=True, order="C")
        scales = np.array(self.scales, dtype=np.float64, copy=True)
        bias = np.array(self.bias, dtype=np.float64, copy=True)
        if codes.ndim != 2 or scales.shape != (codes.shape[0],) or bias.shape != (codes.shape[0],):
            raise ValueError(
                f"quantized linear needs codes (out, in), scales (out,), bias (out,), "
                f"got {codes.shape}, {scales.shape}, {bias.shape}"
            )
        if np.any(scales <= 0.0):
            raise ValueError("scales must be positive")
        object.__setattr__(self, "codes", codes)
        object.__setattr__(self, "scales", scales)
        object.__setattr__(self, "bias", bias)

    def dequant_weight(self) -> Array:
        return self.codes.astype(np.float64) * self.scales[:, None]

    def stored_bytes(self) -> int:
        return int(self.codes.nbytes + self.scales.nbytes + self.bias.nbytes)


@dataclass(frozen=True)
class QuantizedBlock:
    """Quantized linears inside one encoder block. LayerNorm stays float."""

    ln1_weight: Array
    ln1_bias: Array
    qkv: QuantizedLinear
    out: QuantizedLinear
    ln2_weight: Array
    ln2_bias: Array
    ff1: QuantizedLinear
    ff2: QuantizedLinear
    ffn_maps: tuple[QuantizedLinear, ...] = ()
    ffn_activations: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        maps = self.ffn_maps or (self.ff1, self.ff2)
        activations = self.ffn_activations or ("gelu", "identity")
        if len(maps) != len(activations):
            raise ValueError("quantized FFN maps and activations must match")
        object.__setattr__(self, "ffn_maps", tuple(maps))
        object.__setattr__(self, "ffn_activations", tuple(activations))


@dataclass(frozen=True)
class TransformerInt8:
    """INT8 weight view of a float transformer. Non-weight tensors stay float64."""

    patch: QuantizedLinear
    class_token: Array
    positions: Array
    blocks: tuple[QuantizedBlock, ...]
    final_ln_weight: Array
    final_ln_bias: Array
    classifier: QuantizedLinear


def quantize_linear(weight: Array, bias: Array) -> QuantizedLinear:
    codes, scales = quantize_matrix(weight)
    return QuantizedLinear(codes, scales, bias)


def quantize_transformer(params: TransformerParameters) -> TransformerInt8:
    """Quantize every 2-D weight. Biases and LayerNorm stay float.

    Dense FFNs keep two maps. Fully factored FFNs keep four maps, with GELU
    only after the expand pair. Partially factored FFNs are rejected.
    """
    blocks = []
    for block in params.blocks:
        n_maps = len(block.ffn.weights)
        if n_maps not in (2, 4):
            raise ValueError(
                "quantize_transformer expects a dense two-map FFN or a four-map factored FFN"
            )
        if n_maps == 4:
            assert_no_gelu_between_paired_factors(block.ffn)
            if block.ffn.activations != ("identity", "gelu", "identity", "identity"):
                raise ValueError(
                    f"factored FFN activations must be identity, gelu, identity, identity, "
                    f"got {block.ffn.activations}"
                )
        maps = tuple(
            quantize_linear(weight, bias)
            for weight, bias in zip(block.ffn.weights, block.ffn.biases, strict=True)
        )
        blocks.append(
            QuantizedBlock(
                ln1_weight=np.array(block.ln1_weight, copy=True),
                ln1_bias=np.array(block.ln1_bias, copy=True),
                qkv=quantize_linear(block.w_qkv, block.b_qkv),
                out=quantize_linear(block.w_o, block.b_o),
                ln2_weight=np.array(block.ln2_weight, copy=True),
                ln2_bias=np.array(block.ln2_bias, copy=True),
                ff1=maps[0] if n_maps == 2 else maps[1],
                ff2=maps[-1],
                ffn_maps=maps,
                ffn_activations=block.ffn.activations,
            )
        )
    return TransformerInt8(
        patch=quantize_linear(params.patch_w, params.patch_b),
        class_token=np.array(params.class_token, copy=True),
        positions=np.array(params.positions, copy=True),
        blocks=tuple(blocks),
        final_ln_weight=np.array(params.final_ln_weight, copy=True),
        final_ln_bias=np.array(params.final_ln_bias, copy=True),
        classifier=quantize_linear(params.classifier_w, params.classifier_b),
    )


def dequantize_transformer(network: TransformerInt8) -> TransformerParameters:
    """Expand codes to float and rebuild ordinary parameters."""
    blocks = []
    for block in network.blocks:
        blocks.append(
            BlockParameters(
                ln1_weight=np.array(block.ln1_weight, copy=True),
                ln1_bias=np.array(block.ln1_bias, copy=True),
                w_qkv=block.qkv.dequant_weight(),
                b_qkv=np.array(block.qkv.bias, copy=True),
                w_o=block.out.dequant_weight(),
                b_o=np.array(block.out.bias, copy=True),
                ln2_weight=np.array(block.ln2_weight, copy=True),
                ln2_bias=np.array(block.ln2_bias, copy=True),
                ffn=FFNParameters(
                    tuple(layer.dequant_weight() for layer in block.ffn_maps),
                    tuple(np.array(layer.bias, copy=True) for layer in block.ffn_maps),
                    block.ffn_activations,
                ),
            )
        )
    return TransformerParameters(
        patch_w=network.patch.dequant_weight(),
        patch_b=np.array(network.patch.bias, copy=True),
        class_token=np.array(network.class_token, copy=True),
        positions=np.array(network.positions, copy=True),
        blocks=tuple(blocks),
        final_ln_weight=np.array(network.final_ln_weight, copy=True),
        final_ln_bias=np.array(network.final_ln_bias, copy=True),
        classifier_w=network.classifier.dequant_weight(),
        classifier_b=np.array(network.classifier.bias, copy=True),
    )


def scaled_linear(x: Array, layer: QuantizedLinear) -> Array:
    """``(x @ codes.T) * scale + bias`` with float64 accumulation."""
    values = np.asarray(x, dtype=np.float64)
    return (values @ layer.codes.astype(np.float64).T) * layer.scales + layer.bias


def stored_bytes_int8(network: TransformerInt8) -> int:
    """Bytes of quantized matrices plus float tensors that were never quantized."""
    total = network.patch.stored_bytes()
    total += network.class_token.nbytes + network.positions.nbytes
    total += network.final_ln_weight.nbytes + network.final_ln_bias.nbytes
    total += network.classifier.stored_bytes()
    for block in network.blocks:
        total += block.ln1_weight.nbytes + block.ln1_bias.nbytes
        total += block.ln2_weight.nbytes + block.ln2_bias.nbytes
        total += block.qkv.stored_bytes() + block.out.stored_bytes()
        total += sum(layer.stored_bytes() for layer in block.ffn_maps)
    return int(total)


def predict_scaled(images: Array, network: TransformerInt8) -> Array:
    """Full forward using the scaled INT8 path for every quantized linear."""
    patches = extract_patches(images)
    batch = patches.shape[0]
    flat_patches = patches.reshape(batch * N_PATCHES, PATCH_DIM)
    embedded = scaled_linear(flat_patches, network.patch).reshape(batch, N_PATCHES, D_MODEL)
    class_tokens = np.repeat(network.class_token, batch, axis=0)
    tokens = np.concatenate([class_tokens, embedded], axis=1) + network.positions

    current = tokens
    for block in network.blocks:
        d_model = block.out.codes.shape[0]
        normed, _mean, _inv = layer_norm(current, block.ln1_weight, block.ln1_bias)
        n_heads = int(block.out.codes.shape[1]) // D_HEAD
        attended = _attention_scaled(normed, block.qkv, block.out, n_heads)
        current = current + attended
        normed2, _mean2, _inv2 = layer_norm(current, block.ln2_weight, block.ln2_bias)
        flat = normed2.reshape(batch * SEQ_LEN, d_model)
        projected = _ffn_scaled(flat, block).reshape(batch, SEQ_LEN, d_model)
        current = current + projected

    normalized, _fm, _fi = layer_norm(current, network.final_ln_weight, network.final_ln_bias)
    logits = scaled_linear(normalized[:, 0, :], network.classifier)
    return softmax(logits)


def loss_and_accuracy_scaled(
    images: Array, labels: Array, network: TransformerInt8
) -> tuple[float, float]:
    """Test loss and accuracy for the scaled INT8 path."""
    total_loss = 0.0
    correct = 0
    for start in range(0, images.shape[0], 256):
        stop = min(start + 256, images.shape[0])
        probabilities = predict_scaled(images[start:stop], network)
        batch_labels = labels[start:stop]
        total_loss += mean_cross_entropy(probabilities, batch_labels) * (stop - start)
        correct += int(np.sum(np.argmax(probabilities, axis=1) == batch_labels))
    count = images.shape[0]
    return total_loss / count, correct / count


def _ffn_scaled(flat: Array, block: QuantizedBlock) -> Array:
    """Run the quantized FFN maps. GELU follows the stored activation list."""
    current = flat
    for layer, activation in zip(block.ffn_maps, block.ffn_activations, strict=True):
        current = scaled_linear(current, layer)
        if activation == "gelu":
            current = gelu(current)
        elif activation != "identity":
            raise ValueError(f"FFN activation must be gelu or identity, got {activation}")
    return current


def _attention_scaled(
    x: Array,
    qkv: QuantizedLinear,
    out: QuantizedLinear,
    n_heads: int,
) -> Array:
    """Attention with scaled INT8 QKV and output projections."""
    batch, seq, d_model = x.shape
    width = int(qkv.codes.shape[0] // 3)
    flat = x.reshape(batch * seq, d_model)
    qkv_out = scaled_linear(flat, qkv).reshape(batch, seq, 3, width)
    q = split_heads(qkv_out[:, :, 0, :], n_heads)
    k = split_heads(qkv_out[:, :, 1, :], n_heads)
    v = split_heads(qkv_out[:, :, 2, :], n_heads)
    d_head = width // n_heads
    scores = (q @ k.transpose(0, 1, 3, 2)) / np.sqrt(d_head)
    weights = softmax(scores.reshape(-1, seq)).reshape(batch, n_heads, seq, seq)
    combined = merge_heads(weights @ v)
    return scaled_linear(combined.reshape(batch * seq, width), out).reshape(
        batch, seq, d_model
    )
