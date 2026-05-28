"""Khala Stage 1: Megatron super-resolution (one-shot inside forward)."""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from vllm.config import VllmConfig
from vllm.logger import init_logger

from vllm_omni.model_executor.models.khala.khala_megatron import (
    NUM_QUANTIZERS,
    get_superres_runtime,
)
from vllm_omni.model_executor.models.khala.khala_debug import debug, StepTimer
from vllm_omni.model_executor.models.khala.khala_prompt import (
    parse_request_fields,
    prepare_prompt_ids_from_request,
)
from vllm_omni.model_executor.models.khala.khala_runtime_info import normalize_runtime_info
from vllm_omni.model_executor.models.output_templates import OmniOutput

logger = init_logger(__name__)


def _is_vllm_warmup() -> bool:
    import inspect
    import os

    if os.environ.get("KHALA_MEGATRON_DEFER_WARMUP", "1") not in (
        "1", "true", "True", "yes",
    ):
        return False
    markers = (
        "_dummy_run", "_compile_or_warm_up_model",
        "_dummy_sampler_run", "initialize_from_config",
    )
    for frame in inspect.stack():
        if any(marker in frame.function for marker in markers):
            return True
    return False


class KhalaSuperresForConditionalGeneration(nn.Module):
    input_modalities = "text"
    is_text_generation_model = True
    requires_raw_input_tokens = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        self.vllm_config = vllm_config
        self.have_multimodal_outputs = True
        self.has_preprocess = True
        self.requires_raw_input_tokens = True
        self._runtime = get_superres_runtime()
        self._generated = False

    def _hidden_size(self) -> int:
        try:
            return int(self.vllm_config.model_config.get_hidden_size())
        except Exception:
            return 1024

    def _vocab_size(self) -> int:
        try:
            return int(self.vllm_config.model_config.get_vocab_size())
        except Exception:
            return 32000

    def _device(self, input_ids: torch.Tensor | None = None) -> torch.device:
        if input_ids is not None and input_ids.numel():
            return input_ids.device
        return self.vllm_config.device_config.device

    def compute_logits(self, hidden_states: Any, sampling_metadata: Any = None) -> torch.Tensor:
        hs = hidden_states
        if hasattr(hidden_states, "text_hidden_states"):
            hs = hidden_states.text_hidden_states
        if not isinstance(hs, torch.Tensor) or hs.numel() == 0:
            dev = self._device(None)
            hs = torch.zeros((1, self._hidden_size()), device=dev, dtype=torch.float32)
        return torch.zeros((hs.shape[0], self._vocab_size()), device=hs.device, dtype=hs.dtype)

    def embed_input_ids(self, input_ids: torch.Tensor, **_: Any) -> torch.Tensor:
        if input_ids.numel() == 0:
            return torch.empty((0, 1), device=input_ids.device, dtype=torch.float32)
        return torch.zeros((input_ids.shape[0], 1), device=input_ids.device, dtype=torch.float32)

    def preprocess(
        self,
        input_ids: torch.Tensor,
        input_embeds: torch.Tensor | None = None,
        **req_infos: Any,
    ) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, Any]]:
        if _is_vllm_warmup():
            req_input_ids = (
                input_ids if input_ids.numel()
                else torch.zeros((1,), device=input_ids.device, dtype=input_ids.dtype)
            )
            return req_input_ids, self.embed_input_ids(req_input_ids), {}

        info = normalize_runtime_info(req_infos)
        superres_ids = info.get("superres_prompt_ids")
        fields = info.get("khala_request_fields")
        if superres_ids is None or fields is None:
            prep_backbone, prep_superres, prep_fields = prepare_prompt_ids_from_request(info)
            if superres_ids is None:
                superres_ids = prep_superres
            if fields is None:
                fields = prep_fields
        update_dict: dict[str, Any] = {
            "superres_prompt_ids": superres_ids,
            "khala_request_fields": fields,
        }
        return input_ids, self.embed_input_ids(input_ids), update_dict

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        intermediate_tensors: Any = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> OmniOutput:
        dev = self._device(input_ids)
        n = int(input_ids.shape[0]) if input_ids is not None and input_ids.numel() else 1
        hs = torch.zeros((n, self._hidden_size()), device=dev, dtype=torch.float32)

        if _is_vllm_warmup() or self._generated:
            return OmniOutput(
                text_hidden_states=hs,
                multimodal_outputs={"codec_codes": torch.zeros(64, device=dev, dtype=torch.long)},
            )

        if input_ids is None or input_ids.numel() == 0:
            logger.warning("Khala superres forward without backbone tokens")
            return OmniOutput(
                text_hidden_states=hs,
                multimodal_outputs={"codec_codes": torch.zeros(64, device=dev, dtype=torch.long)},
            )

        info = normalize_runtime_info(kwargs)
        superres_prompt_ids = kwargs.get("superres_prompt_ids") or info.get("superres_prompt_ids")
        if superres_prompt_ids is None and info:
            _, superres_prompt_ids, prep_fields = prepare_prompt_ids_from_request(info)
            if prep_fields and not kwargs.get("khala_request_fields"):
                info = dict(info)
                info["khala_request_fields"] = prep_fields
        if superres_prompt_ids is None:
            logger.warning("Khala superres: missing superres_prompt_ids")
            return OmniOutput(
                text_hidden_states=hs,
                multimodal_outputs={
                    "codec_codes": torch.zeros(64, device=dev, dtype=torch.long).cpu(),
                },
            )

        fields = kwargs.get("khala_request_fields") or info.get("khala_request_fields")
        if fields is None:
            fields = parse_request_fields(info)

        backbone_tokens = input_ids.reshape(-1).detach().cpu().tolist()
        top_k = int(fields.get("top_k_sr", 10))
        debug(
            "superres",
            "forward start",
            backbone_len=len(backbone_tokens),
            backbone_head=backbone_tokens[:8],
            superres_prompt_len=len(superres_prompt_ids),
            top_k=top_k,
        )

        self._generated = True
        timer = StepTimer("superres", "forward.generate_superres")
        audio_output = self._runtime.generate_superres(
            list(superres_prompt_ids),
            backbone_tokens,
            top_k=top_k,
        )
        frames = int(audio_output.shape[-1])
        flat = audio_output.reshape(-1).detach().cpu().contiguous()
        timer.done(codec_len=int(flat.numel()))
        debug(
            "superres",
            "forward emit codec_codes",
            shape=list(audio_output.shape),
            flat_len=int(flat.numel()),
            frames=frames,
        )
        self._runtime.release_gpu_memory()
        return OmniOutput(
            text_hidden_states=hs,
            multimodal_outputs={
                "codec_codes": flat,
                "codec_frames": torch.tensor([frames], dtype=torch.int64),
            },
        )

    def load_weights(self, weights) -> set[str]:
        return set()
