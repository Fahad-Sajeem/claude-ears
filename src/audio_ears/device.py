"""Pick where models run: the NVIDIA GPU when it works, otherwise the CPU."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from functools import lru_cache


@dataclass
class DeviceInfo:
    device: str  # "cuda" or "cpu"
    name: str
    vram_gb: float | None
    torch_version: str | None
    cuda_version: str | None
    note: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@lru_cache(maxsize=1)
def get_device() -> DeviceInfo:
    """Detect the best device once. Set AUDIO_EARS_DEVICE=cpu to force the CPU."""
    forced = os.environ.get("AUDIO_EARS_DEVICE", "").lower()
    try:
        import torch
    except Exception as exc:  # torch missing or broken install
        return DeviceInfo("cpu", "CPU", None, None, None, note=f"PyTorch unavailable: {exc}")

    tv, cv = torch.__version__, torch.version.cuda
    if forced == "cpu":
        return DeviceInfo("cpu", "CPU", None, tv, cv, note="forced by AUDIO_EARS_DEVICE=cpu")
    if not torch.cuda.is_available():
        reason = "PyTorch was built without CUDA" if cv is None else "no usable NVIDIA GPU/driver"
        return DeviceInfo("cpu", "CPU", None, tv, cv, note=reason)
    try:
        props = torch.cuda.get_device_properties(0)
        # A tiny real computation proves the driver works, not just that it's detected.
        x = torch.ones(8, device="cuda")
        float((x * 2).sum().item())
        return DeviceInfo("cuda", props.name, round(props.total_memory / 1024**3, 1), tv, cv)
    except Exception as exc:
        return DeviceInfo("cpu", "CPU", None, tv, cv, note=f"GPU found but failed a test: {exc}")


def free_gpu_memory() -> None:
    """Release cached GPU memory between models (the 4 GB card can hold one at a time)."""
    try:
        import gc

        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
