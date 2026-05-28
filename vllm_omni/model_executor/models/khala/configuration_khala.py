"""HuggingFace-style config placeholder for Khala in vLLM-Omni.

Khala weights live under a local checkpoints tree (Megatron + DAC), not a
single HF repo today. Point ``checkpoints_dir`` / env ``KHALA_CHECKPOINTS``.
"""

from __future__ import annotations

import os

from transformers import PretrainedConfig


class KhalaConfig(PretrainedConfig):
    model_type = "khala"

    def __init__(
        self,
        checkpoints_dir: str | None = None,
        khala_repo: str | None = None,
        sample_rate: int = 44100,
        num_quantizers: int = 64,
        codec_fps: float = 21.5,
        **kwargs,
    ) -> None:
        self.checkpoints_dir = checkpoints_dir or os.environ.get(
            "KHALA_CHECKPOINTS", ""
        )
        self.khala_repo = khala_repo or os.environ.get("KHALA_REPO", "")
        self.sample_rate = sample_rate
        self.num_quantizers = num_quantizers
        self.codec_fps = codec_fps
        super().__init__(**kwargs)
