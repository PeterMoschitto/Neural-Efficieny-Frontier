"""The fixed conversion grid.

Fractions and the recovery cap are chosen here, before any test-set number
is computed. ``python -m nef.convert`` and ``python -m nef.bench`` both call
this function, so the timed configurations are the same networks as the
accuracy table.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nef.convert.int8 import Int8Network, dequantize_network, quantize_network
from nef.convert.low_rank import low_rank
from nef.convert.prune import structured_prune
from nef.convert.recover import RECOVERY_STEPS, recover
from nef.nn.mlp import MLPParameters

Array = np.ndarray


@dataclass(frozen=True)
class Configuration:
    """One converted network and the forward path that should be scored.

    ``forward_path`` is ``float`` for an ordinary network, ``dequant`` for an
    INT8 network expanded back to float before the matmul, and ``scaled`` for
    the path that applies the scale after the product with the integer codes.
    ``int8`` is set whenever the stored form is the integer one, including
    when the timed matmul is the dequantized float product.
    """

    name: str
    params: MLPParameters
    forward_path: str = "float"
    int8: Int8Network | None = None


def build_configurations(
    baseline: MLPParameters,
    train_images: Array,
    train_labels: Array,
    recovery_steps: int = RECOVERY_STEPS,
) -> list[Configuration]:
    """Copy the baseline into the version-1 grid. The baseline is not modified."""
    configs = [Configuration("baseline", baseline)]
    quantized = quantize_network(baseline)
    dequantized = dequantize_network(quantized)
    configs.append(Configuration("int8 dequant", dequantized, "dequant", quantized))
    configs.append(Configuration("int8 scaled", dequantized, "scaled", quantized))

    pruned: dict[float, MLPParameters] = {}
    recovered_pruned: dict[float, MLPParameters] = {}
    for fraction in (0.1, 0.2, 0.3):
        converted = structured_prune(baseline, fraction)
        pruned[fraction] = converted
        configs.append(Configuration(f"prune {fraction:.0%}", converted))
        tuned = recover(converted, train_images, train_labels, steps=recovery_steps)
        recovered_pruned[fraction] = tuned
        configs.append(Configuration(f"prune {fraction:.0%} + recover", tuned))

    factored: dict[float, MLPParameters] = {}
    recovered_factored: dict[float, MLPParameters] = {}
    for fraction in (0.5, 0.25):
        converted = low_rank(baseline, fraction)
        factored[fraction] = converted
        configs.append(Configuration(f"low-rank {fraction:g}", converted))
        tuned = recover(converted, train_images, train_labels, steps=recovery_steps)
        recovered_factored[fraction] = tuned
        configs.append(Configuration(f"low-rank {fraction:g} + recover", tuned))

    combined = low_rank(pruned[0.2], 0.5)
    configs.append(Configuration("prune 20% + low-rank 0.5", combined))
    configs.append(
        Configuration(
            "prune 20% + low-rank 0.5 + recover",
            recover(combined, train_images, train_labels, steps=recovery_steps),
        )
    )
    pruned_int8 = quantize_network(recovered_pruned[0.2])
    configs.append(
        Configuration(
            "int8 of prune 20% + recover",
            dequantize_network(pruned_int8),
            "dequant",
            pruned_int8,
        )
    )
    factored_int8 = quantize_network(recovered_factored[0.5])
    configs.append(
        Configuration(
            "int8 of low-rank 0.5 + recover",
            dequantize_network(factored_int8),
            "dequant",
            factored_int8,
        )
    )
    return configs
