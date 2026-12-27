from __future__ import annotations

from contextlib import nullcontext

import torch


def select_device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def amp(device: str):
    """bfloat16 mixed precision on GPUs (about 30% faster here); weights and optimizer stay float32."""
    return torch.autocast(device, dtype=torch.bfloat16) if device in ("mps", "cuda") else nullcontext()
