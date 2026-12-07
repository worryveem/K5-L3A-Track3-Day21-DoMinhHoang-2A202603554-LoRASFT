"""Pick device and precision from what the hardware really does (ported from the old Day 21 lab).

Two traps this avoids, both measured on a free Colab T4 in 2026:
  * bf16 needs compute capability >= 8.0 (Ampere). A T4 is 7.5.
  * torch.cuda.is_bf16_supported() defaults to including_emulation=True and answers True on a T4,
    so "bf16 = True" would run slowly in emulation while reporting success. Check capability instead.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Device:
    device: str      # "cuda" | "mps" | "cpu"
    precision: str   # "bf16" | "fp16" | "fp32"
    note: str


def pick() -> Device:
    import os

    import torch
    forced = os.environ.get("N21_DEVICE")            # e.g. N21_DEVICE=cpu when the GPU driver misbehaves
    if forced == "cpu":
        return Device("cpu", "fp32", "forced by N21_DEVICE=cpu")
    if torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability()
        name = torch.cuda.get_device_name()
        if major >= 8:
            return Device("cuda", "bf16", f"{name}: Ampere+ → bf16")
        return Device("cuda", "fp16", f"{name}: compute {major}.x < 8.0 → fp16 (bf16 would be emulated)")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return Device("mps", "fp32", "Apple MPS → fp32 weights (0.6B fits; mixed precision on MPS is not worth the risk)")
    return Device("cpu", "fp32", "CPU → fp32; training 0.6B here is slow: use the instructor's recorded adapter")
