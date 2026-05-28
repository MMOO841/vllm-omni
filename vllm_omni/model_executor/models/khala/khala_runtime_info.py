#!/usr/bin/env python3
"""Shared helpers for reading omni runtime buffer in Khala stages."""
from __future__ import annotations

from typing import Any


def normalize_runtime_info(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Return flat per-request metadata from omni worker kwargs."""
    for key in (
        "superres_prompt_ids",
        "khala_backbone_prompt_ids",
        "khala_request_fields",
        "codec_frames",
        "codec_len",
        "codec_codes",
        "num_quantizers",
        "duration",
        "mode",
        "tags",
        "lyrics",
    ):
        if kwargs.get(key) is not None:
            return kwargs

    nested = kwargs.get("additional_information")
    if isinstance(nested, dict) and nested:
        return nested

    buf = kwargs.get("model_intermediate_buffer")
    if buf is None:
        buf = kwargs.get("runtime_additional_information")
    if isinstance(buf, list) and buf:
        first = buf[0]
        return first if isinstance(first, dict) else {}
    if isinstance(buf, dict):
        return buf
    return {}


def runtime_list_item(kwargs: dict[str, Any], index: int = 0) -> dict[str, Any]:
    buf = kwargs.get("model_intermediate_buffer")
    if buf is None:
        buf = kwargs.get("runtime_additional_information")
    if isinstance(buf, list) and index < len(buf) and isinstance(buf[index], dict):
        return buf[index]
    return normalize_runtime_info(kwargs)
