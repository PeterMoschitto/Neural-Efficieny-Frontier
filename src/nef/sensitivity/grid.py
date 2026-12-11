"""The one-layer grid from ``docs/specs/layer-sensitivity.md``.

Names, fractions, and which layer may change are fixed here. The test set is
not consulted. ``layer=None`` on the version-1 converters is a different grid
and is left alone.
"""

from __future__ import annotations

from dataclasses import dataclass

from nef.convert.low_rank import low_rank
from nef.convert.prune import structured_prune
from nef.convert.recover import RECOVERY_STEPS, recover
from nef.nn.mlp import MLPParameters

PUBLISHED_BASELINE_ACCURACY = 0.8827
BASELINE_TOLERANCE = 0.0001


class BaselineMismatch(RuntimeError):
    """The checkpoint's test accuracy is not the published baseline."""


class SensitivityFailure(RuntimeError):
    """One configuration raised. Earlier configurations are kept."""

    def __init__(self, name: str, finished: list[object]) -> None:
        super().__init__(name)
        self.name = name
        self.finished = finished


@dataclass(frozen=True)
class Spec:
    """One row of the sensitivity grid, before it is measured."""

    name: str
    layer_index: int
    layer_name: str
    method: str
    fraction: float
    recover: bool


def specification_rows() -> list[Spec]:
    """Return the twenty-four configurations, in the specified order."""
    rows: list[Spec] = []
    for layer_index, layer_name in ((0, "hidden 128"), (1, "hidden 64")):
        for fraction in (0.1, 0.2, 0.3):
            base = f"prune {layer_name} {fraction:.0%}"
            rows.append(Spec(base, layer_index, layer_name, "prune", fraction, False))
            rows.append(Spec(f"{base} + recover", layer_index, layer_name, "prune", fraction, True))
    for layer_index, layer_name in ((0, "hidden 128"), (1, "hidden 64"), (2, "classifier")):
        for fraction in (0.5, 0.25):
            base = f"low-rank {layer_name} {fraction:g}"
            rows.append(Spec(base, layer_index, layer_name, "low-rank", fraction, False))
            rows.append(
                Spec(f"{base} + recover", layer_index, layer_name, "low-rank", fraction, True)
            )
    return rows


def convert_layer(baseline: MLPParameters, spec: Spec) -> MLPParameters:
    """Apply one unrecovered conversion. Recovery is a separate call."""
    if spec.method == "prune":
        return structured_prune(baseline, spec.fraction, layer=spec.layer_index)
    if spec.method == "low-rank":
        return low_rank(baseline, spec.fraction, layer=spec.layer_index)
    raise ValueError(f"unknown method {spec.method}")


def build_configurations(
    baseline: MLPParameters,
    train_images,
    train_labels,
    recovery_steps: int = RECOVERY_STEPS,
) -> list[tuple[Spec, MLPParameters]]:
    """Copy the baseline into the grid. The baseline arrays are not modified."""
    built: list[tuple[Spec, MLPParameters]] = []
    for spec in specification_rows():
        converted = convert_layer(baseline, spec)
        if spec.recover:
            converted = recover(
                converted, train_images, train_labels, steps=recovery_steps
            )
        built.append((spec, converted))
    return built


def require_published_baseline(accuracy: float) -> None:
    """Stop before any label is written when the checkpoint is not the published one."""
    if abs(accuracy - PUBLISHED_BASELINE_ACCURACY) > BASELINE_TOLERANCE:
        raise BaselineMismatch(
            f"checkpoint test accuracy {accuracy:.4f} is outside "
            f"{PUBLISHED_BASELINE_ACCURACY:.4f} ± {BASELINE_TOLERANCE:.4f}"
        )


def tolerance_label(plain: float, recovered: float, required: float) -> str:
    """Return high, medium, or low for one ``(layer, method, fraction)`` pair.

    The comparison allows one ulp of slack, the same slack the version-1 floor
    uses, so a value that landed on the floor is not pushed under it by rounding.
    """
    if plain + 1e-12 >= required:
        return "high"
    if recovered + 1e-12 >= required:
        return "medium"
    return "low"


def execute_rows(rows: list[Spec], convert):
    """Run ``convert`` on each row. A failure keeps the earlier results and names the row."""
    finished: list[object] = []
    for spec in rows:
        try:
            finished.append(convert(spec))
        except Exception as error:
            raise SensitivityFailure(spec.name, finished) from error
    return finished
