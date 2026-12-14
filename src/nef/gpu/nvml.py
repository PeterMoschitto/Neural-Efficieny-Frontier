"""Optional NVML samples for utilization and power.

Energy is only claimed when this module can open NVML and read power.
Absence is a recorded fact, not a zero.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator


@dataclass(frozen=True)
class NvmlSample:
    """One instantaneous NVML reading."""

    utilization_gpu_percent: float | None
    power_watts: float | None
    memory_used_bytes: int | None


@dataclass
class NvmlAccumulator:
    """Running samples collected during a timed loop."""

    utilizations: list[float]
    powers: list[float]
    memory_used: list[int]

    def record(self, sample: NvmlSample) -> None:
        if sample.utilization_gpu_percent is not None:
            self.utilizations.append(sample.utilization_gpu_percent)
        if sample.power_watts is not None:
            self.powers.append(sample.power_watts)
        if sample.memory_used_bytes is not None:
            self.memory_used.append(sample.memory_used_bytes)

    def mean_utilization(self) -> float | None:
        if not self.utilizations:
            return None
        return sum(self.utilizations) / len(self.utilizations)

    def max_utilization(self) -> float | None:
        if not self.utilizations:
            return None
        return max(self.utilizations)

    def mean_power_watts(self) -> float | None:
        if not self.powers:
            return None
        return sum(self.powers) / len(self.powers)

    def peak_memory_used_bytes(self) -> int | None:
        if not self.memory_used:
            return None
        return max(self.memory_used)


def energy_joules(mean_power_watts: float | None, duration_seconds: float) -> float | None:
    """Return joules for a timed window, or None when power was not sampled."""
    if mean_power_watts is None:
        return None
    if duration_seconds < 0.0:
        raise ValueError(f"duration_seconds must be non-negative, got {duration_seconds}")
    return mean_power_watts * duration_seconds


def energy_per_example_joules(
    mean_power_watts: float | None,
    duration_seconds: float,
    examples: int,
) -> float | None:
    """Return joules per timed example, or None when power or examples are missing."""
    total = energy_joules(mean_power_watts, duration_seconds)
    if total is None:
        return None
    if examples <= 0:
        raise ValueError(f"examples must be positive, got {examples}")
    return total / examples


@contextmanager
def nvml_session(device_index: int = 0) -> Iterator[object | None]:
    """Yield an NVML device handle, or None when the library is missing."""
    try:
        import pynvml
    except ImportError:
        try:
            import nvidia_ml_py.pynvml as pynvml  # type: ignore[no-redef]
        except ImportError:
            yield None
            return

    pynvml.nvmlInit()
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        yield handle
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass


def sample_nvml(handle: object | None) -> NvmlSample:
    """Read one sample from an open handle. Missing fields stay None."""
    if handle is None:
        return NvmlSample(None, None, None)
    try:
        import pynvml
    except ImportError:
        try:
            import nvidia_ml_py.pynvml as pynvml  # type: ignore[no-redef]
        except ImportError:
            return NvmlSample(None, None, None)

    utilization = None
    power = None
    memory = None
    try:
        rates = pynvml.nvmlDeviceGetUtilizationRates(handle)
        utilization = float(rates.gpu)
    except Exception:
        pass
    try:
        # NVML returns milliwatts.
        power = float(pynvml.nvmlDeviceGetPowerUsage(handle)) / 1000.0
    except Exception:
        pass
    try:
        info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        memory = int(info.used)
    except Exception:
        pass
    return NvmlSample(utilization, power, memory)
