"""Unbuffered debug prints for Khala pipeline (set KHALA_DEBUG=0 to disable)."""
from __future__ import annotations

import os
import sys
import time
from typing import Any

import torch

_ENABLED = os.environ.get("KHALA_DEBUG", "1").lower() not in ("0", "false", "no", "off")


def enabled() -> bool:
    return _ENABLED


def _fmt(value: Any) -> str:
    if isinstance(value, torch.Tensor):
        t = value.detach()
        if t.numel() == 0:
            return f"Tensor{list(t.shape)} empty"
        flat = t.reshape(-1)
        nz = int((flat != 0).sum().item()) if flat.dtype in (
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
        ) else flat.numel()
        return (
            f"Tensor{list(t.shape)} dtype={t.dtype} "
            f"min={flat.min().item()} max={flat.max().item()} nonzero={nz}"
        )
    if isinstance(value, (list, tuple)) and len(value) > 8:
        return f"{type(value).__name__}(len={len(value)}) head={list(value[:4])}..."
    return repr(value)


def debug(stage: str, msg: str, **fields: Any) -> None:
    if not _ENABLED:
        return
    parts = [f"[Khala/{stage}] {msg}"]
    for key, val in fields.items():
        parts.append(f"{key}={_fmt(val)}")
    line = " ".join(parts)
    print(line, flush=True)
    sys.stderr.write(line + "\n")
    sys.stderr.flush()


class StepTimer:
    def __init__(self, stage: str, label: str) -> None:
        self.stage = stage
        self.label = label
        self.t0 = time.perf_counter()

    def done(self, **fields: Any) -> None:
        elapsed = time.perf_counter() - self.t0
        debug(self.stage, f"{self.label} done", elapsed_s=f"{elapsed:.2f}", **fields)
