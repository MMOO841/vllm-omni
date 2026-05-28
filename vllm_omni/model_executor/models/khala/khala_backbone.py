"""Khala Stage 0: Megatron backbone (one-shot generate inside forward)."""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from vllm.config import VllmConfig
from vllm.logger import init_logger

from vllm_omni.model_executor.models.khala.khala_megatron import get_backbone_runtime
from vllm_omni.model_executor.models.khala.khala_debug import debug, StepTimer
from vllm_omni.model_executor.models.khala.khala_prompt import prepare_prompt_ids_from_request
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


class KhalaBackboneForConditionalGeneration(nn.Module):
    input_modalities = "text"
    is_text_generation_model = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        self.vllm_config = vllm_config
        self.have_multimodal_outputs = True
        self.has_preprocess = True
        self._runtime = get_backbone_runtime()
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

    def _hidden_states_tensor(self, hidden_states: Any) -> torch.Tensor:
        hs = (
            hidden_states.text_hidden_states
            if hasattr(hidden_states, "text_hidden_states")
            else hidden_states
        )
        if not isinstance(hs, torch.Tensor) or hs.numel() == 0:
            return torch.zeros(
                (1, self._hidden_size()),
                device=self._device(None),
                dtype=torch.float32,
            )
        return hs

    def embed_input_ids(self, input_ids: torch.Tensor, **_: Any) -> torch.Tensor:
        if input_ids.numel() == 0:
            return torch.empty((0, 1), device=input_ids.device, dtype=torch.float32)
        return torch.zeros(
            (input_ids.shape[0], 1),
            device=input_ids.device,
            dtype=torch.float32,
        )

    def compute_logits(self, hidden_states: Any, sampling_metadata: Any = None) -> torch.Tensor:
        hs = self._hidden_states_tensor(hidden_states)
        return torch.zeros(
            (hs.shape[0], self._vocab_size()),
            device=hs.device,
            dtype=hs.dtype,
        )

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

        backbone_ids, superres_ids, fields = prepare_prompt_ids_from_request(
            normalize_runtime_info(req_infos)
        )
        device = input_ids.device
        dtype = input_ids.dtype
        req_input_ids = torch.tensor(backbone_ids, device=device, dtype=dtype)
        req_embeds = self.embed_input_ids(req_input_ids)
        if input_embeds is not None and input_embeds.shape[-1] == req_embeds.shape[-1]:
            req_embeds = req_embeds.to(dtype=input_embeds.dtype)
        update_dict: dict[str, Any] = {
            "superres_prompt_ids": superres_ids,
            "khala_backbone_prompt_ids": backbone_ids,
            "khala_backbone_prompt_len": len(backbone_ids),
            "khala_request_fields": fields,
        }
        return req_input_ids, req_embeds, update_dict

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
            return OmniOutput(text_hidden_states=hs, multimodal_outputs={})

        fields = kwargs.get("khala_request_fields")
        info = normalize_runtime_info(kwargs)
        if fields is None:
            fields = info.get("khala_request_fields")
        if fields is None:
            from vllm_omni.model_executor.models.khala.khala_prompt import parse_request_fields
            fields = parse_request_fields(info)

        superres_ids = kwargs.get("superres_prompt_ids")
        if superres_ids is None:
            superres_ids = info.get("superres_prompt_ids")

        prompt_ids: list[int] = []
        if input_ids is not None and input_ids.numel():
            prompt_ids = input_ids.detach().cpu().tolist()

        stored_prompt = kwargs.get("khala_backbone_prompt_ids")
        if stored_prompt and len(prompt_ids) <= 2:
            prompt_ids = list(stored_prompt)

        if info:
            backbone_ids, prep_superres_ids, prep_fields = prepare_prompt_ids_from_request(info)
            if len(prompt_ids) <= 2:
                prompt_ids = backbone_ids
            if superres_ids is None:
                superres_ids = prep_superres_ids
            if fields is None:
                fields = prep_fields

        if not prompt_ids:
            logger.warning("Khala backbone forward without prompt ids")
            return OmniOutput(text_hidden_states=hs, multimodal_outputs={})

        debug(
            "backbone",
            "forward start",
            prompt_len=len(prompt_ids),
            prompt_head=prompt_ids[:8],
            duration=int(fields.get("duration", 1)),
        )
        try:
            timer = StepTimer("backbone", "forward.generate_backbone")
            acoustic_tokens = self._runtime.generate_backbone(
                prompt_ids,
                top_k=int(fields.get("top_k_bb", 50)),
                temperature=float(fields.get("temperature", 1.0)),
                duration=int(fields.get("duration", 1)),
            )
            self._generated = True
            token_tensor = torch.tensor(acoustic_tokens, device=dev, dtype=torch.long)
            timer.done(num_tokens=token_tensor.numel())
            debug("backbone", "forward emit", tokens=token_tensor)
            # OmniEngineCoreOutput.pooling_output is dict[str, torch.Tensor];
            # only tensors here — nested dict/list values break msgspec decode.
            mm: dict[str, Any] = {
                "acoustic_tokens": token_tensor.detach().cpu().contiguous(),
                "backbone_token_pairs": torch.tensor(
                    [len(acoustic_tokens)], dtype=torch.int64
                ),
            }
            self._runtime.release_gpu_memory()
            return OmniOutput(text_hidden_states=hs, multimodal_outputs=mm)
        except Exception as exc:
            logger.exception("Khala backbone Megatron generate failed: %s", exc)
            raise

    def load_weights(self, weights) -> set[str]:
        return set()
