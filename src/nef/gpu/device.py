"""Probe CUDA and NVML without inventing a device that is not there."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DeviceProbe:
    """What this process can actually measure."""

    cuda_available: bool
    device_count: int
    device_name: str | None
    torch_version: str | None
    cuda_build: str | None
    nvml_available: bool
    nvml_detail: str


def probe_device() -> DeviceProbe:
    """Return CUDA and NVML capability for this process.

    Importing torch is required for a real answer. When torch is missing the
    probe reports CUDA unavailable rather than raising.
    """
    try:
        import torch
    except ImportError:
        return DeviceProbe(
            cuda_available=False,
            device_count=0,
            device_name=None,
            torch_version=None,
            cuda_build=None,
            nvml_available=False,
            nvml_detail="torch is not installed",
        )

    cuda_available = bool(torch.cuda.is_available())
    device_count = int(torch.cuda.device_count()) if cuda_available else 0
    device_name = torch.cuda.get_device_name(0) if cuda_available else None
    nvml_available, nvml_detail = _probe_nvml()
    return DeviceProbe(
        cuda_available=cuda_available,
        device_count=device_count,
        device_name=device_name,
        torch_version=torch.__version__,
        cuda_build=getattr(torch.version, "cuda", None),
        nvml_available=nvml_available,
        nvml_detail=nvml_detail,
    )


def require_cuda(probe: DeviceProbe | None = None) -> DeviceProbe:
    """Return a probe that has CUDA, or raise :class:`MissingCuda`."""
    current = probe if probe is not None else probe_device()
    if not current.cuda_available:
        raise MissingCuda(current)
    return current


class MissingCuda(RuntimeError):
    """No CUDA device is available for the GPU protocol."""

    def __init__(self, probe: DeviceProbe) -> None:
        self.probe = probe
        detail = (
            f"torch={probe.torch_version}, cuda_build={probe.cuda_build}, "
            f"nvml={probe.nvml_detail}"
        )
        super().__init__(f"CUDA is not available ({detail})")


def _probe_nvml() -> tuple[bool, str]:
    try:
        from nef.gpu.nvml import nvml_session
    except Exception as error:  # pragma: no cover - import shape only
        return False, f"nvml import failed: {error}"
    try:
        with nvml_session(0) as handle:
            if handle is None:
                return False, "NVML library not present"
            return True, "NVML session opened"
    except Exception as error:
        return False, f"NVML unavailable: {error}"
