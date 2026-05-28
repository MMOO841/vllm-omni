"""Stage input processors for Khala: backbone -> superres -> decoder."""
from __future__ import annotations

from typing import Any

import torch
from vllm.logger import init_logger

from vllm_omni.inputs.data import OmniTokensPrompt
from vllm_omni.model_executor.models.khala.khala_debug import debug
from vllm_omni.model_executor.models.khala.khala_prompt import prepare_prompt_ids_from_request

logger = init_logger(__name__)
KHALA_NUM_QUANTIZERS = 64
KHALA_CODEC_FPS = 21.5
VQ0_START_ID = 128256
KHALA_CODEBOOK_SIZE = 1024


def _decode_frames_for_duration(duration_min: int) -> int:
    """Codec frames matching requested minutes (~645 for duration=1 / ~60s WAV)."""
    duration_sec = float(duration_min) * 60.0
    return max(1, round(duration_sec * KHALA_CODEC_FPS / 2.0))


def _sanitize_backbone_tokens(token_ids: list[int]) -> list[int]:
    if len(token_ids) % 2:
        token_ids = token_ids[:-1]
    out: list[int] = []
    for i, raw in enumerate(token_ids):
        q = i % 2
        base = VQ0_START_ID + q * KHALA_CODEBOOK_SIZE
        hi = base + KHALA_CODEBOOK_SIZE - 1
        tok = int(raw)
        if tok < base or tok > hi:
            if i > 0 and base <= out[i - 1] <= hi:
                tok = out[i - 1]
            else:
                tok = base
        out.append(tok)
    return out


def _scalar_field(info: dict[str, Any], key: str, default: Any = 1) -> Any:
    val = info.get(key)
    if isinstance(val, list) and val:
        return val[0]
    if val is not None:
        return val
    return default


def _trim_codec_tokens(
    token_ids: list[int],
    *,
    num_quantizers: int = KHALA_NUM_QUANTIZERS,
    max_frames: int | None = None,
) -> tuple[list[int], int]:
    """Trim time axis; flat layout is quantizer-major [q0 frames][q1 frames]..."""
    if not token_ids:
        return [], 0
    src_frames = len(token_ids) // num_quantizers
    if src_frames == 0:
        return [], 0
    frames = src_frames if max_frames is None else min(max_frames, src_frames)
    trimmed: list[int] = []
    for q in range(num_quantizers):
        start = q * src_frames
        trimmed.extend(token_ids[start : start + frames])
    return trimmed, frames


def _to_token_id_list(value: Any) -> list[int]:
    if isinstance(value, torch.Tensor):
        return [int(x) for x in value.detach().cpu().reshape(-1).tolist()]
    if isinstance(value, list):
        if value and isinstance(value[0], list):
            return [int(x) for x in value[0]]
        return [int(x) for x in value]
    return [int(value)]


def _extract_codes_tensor(
    multimodal_output: dict[str, Any], *keys: str
) -> torch.Tensor | None:
    for key in keys:
        value = multimodal_output.get(key)
        if isinstance(value, torch.Tensor) and value.numel() > 0:
            return value
        if isinstance(value, list) and value:
            return torch.tensor(value, dtype=torch.long)
    return None


def _prompt_additional_info(prompt: Any, index: int) -> dict[str, Any]:
    if isinstance(prompt, dict):
        info = prompt.get("additional_information")
        if isinstance(info, dict):
            return dict(info)
    return {}


def _ensure_superres_context(info: dict[str, Any], mm: dict[str, Any]) -> dict[str, Any]:
    out = dict(info)
    superres_prompt_ids = mm.get("superres_prompt_ids")
    if superres_prompt_ids is not None:
        out["superres_prompt_ids"] = _to_token_id_list(superres_prompt_ids)
    fields = mm.get("khala_request_fields")
    if isinstance(fields, dict):
        out["khala_request_fields"] = dict(fields)
    if out.get("superres_prompt_ids") is None and out:
        _, superres_ids, fields = prepare_prompt_ids_from_request(out)
        out["superres_prompt_ids"] = superres_ids
        out["khala_request_fields"] = fields
    return out


def backbone2superres(
    source_outputs,
    prompt=None,
    _requires_multimodal_data: bool = False,
):
    """Backbone (stage 0) -> Superres (stage 1)."""
    superres_inputs: list[OmniTokensPrompt] = []
    prompts = prompt if isinstance(prompt, list) else [prompt]
    for i, backbone_output in enumerate(source_outputs):
        if not backbone_output.finished:
            continue
        output = backbone_output.outputs[0]
        mm = output.multimodal_output or {}
        codes = _extract_codes_tensor(mm, "acoustic_tokens", "codec_codes", "codes")
        if codes is None:
            token_ids = _to_token_id_list(output.cumulative_token_ids)
        else:
            token_ids = _to_token_id_list(codes)
        if not token_ids:
            logger.warning(
                "Khala backbone2superres: missing acoustic_tokens for request %s",
                backbone_output.request_id,
            )
            continue
        info = _prompt_additional_info(prompts[i] if i < len(prompts) else None, i)
        duration = int(_scalar_field(info, "duration", 1))
        token_ids = _sanitize_backbone_tokens(token_ids)
        max_tokens = _decode_frames_for_duration(duration) * 2
        if len(token_ids) > max_tokens:
            debug(
                "processor",
                "trim backbone to duration",
                request_id=backbone_output.request_id,
                src_tokens=len(token_ids),
                dst_tokens=max_tokens,
                duration_min=duration,
            )
            token_ids = token_ids[:max_tokens]
        info = _ensure_superres_context(info, mm)
        pairs_tensor = mm.get("backbone_token_pairs")
        if isinstance(pairs_tensor, torch.Tensor) and pairs_tensor.numel():
            info["backbone_token_pairs"] = [int(pairs_tensor.reshape(-1)[0].item())]
        debug(
            "processor",
            "backbone2superres",
            request_id=backbone_output.request_id,
            token_len=len(token_ids),
            token_head=token_ids[:8],
            superres_prompt_len=len(info.get("superres_prompt_ids") or []),
            has_superres_prompt=bool(info.get("superres_prompt_ids")),
        )
        superres_inputs.append(
            OmniTokensPrompt(
                prompt_token_ids=token_ids,
                additional_information=info or None,
                multimodal_data=None,
            )
        )
    return superres_inputs


def _codec_to_q1t(codes: torch.Tensor, num_quantizers: int = KHALA_NUM_QUANTIZERS) -> torch.Tensor:
    """Normalize codec layout to native Khala [Q, 1, T]."""
    if codes.ndim == 3:
        return codes.detach().cpu().long().contiguous()
    flat = codes.detach().cpu().reshape(-1).long()
    frames = flat.numel() // num_quantizers
    return flat.reshape(num_quantizers, 1, frames).contiguous()


def superres2decoder(
    source_outputs,
    prompt=None,
    _requires_multimodal_data: bool = False,
):
    """Superres (stage 1) -> Decoder (stage 2)."""
    decoder_inputs: list[OmniTokensPrompt] = []
    prompts = prompt if isinstance(prompt, list) else [prompt]
    for i, superres_output in enumerate(source_outputs):
        if not superres_output.finished:
            continue
        output = superres_output.outputs[0]
        mm = output.multimodal_output or {}
        codes = _extract_codes_tensor(mm, "codec_codes", "acoustic_tokens", "codes")
        info = _prompt_additional_info(prompts[i] if i < len(prompts) else None, i)
        if codes is None:
            logger.warning(
                "Khala superres2decoder: missing codec_codes tensor for request %s",
                superres_output.request_id,
            )
            continue
        codec_q1t = _codec_to_q1t(codes)
        codec_flat = codec_q1t.reshape(-1).contiguous()
        mm_frames: int | None = None
        if isinstance(frames_tensor := mm.get("codec_frames"), torch.Tensor) and frames_tensor.numel():
            mm_frames = int(frames_tensor.reshape(-1)[0].item())
        if mm_frames and mm_frames * KHALA_NUM_QUANTIZERS <= codec_flat.numel():
            codec_flat = codec_flat[: mm_frames * KHALA_NUM_QUANTIZERS]
        frames = int(codec_flat.numel() // KHALA_NUM_QUANTIZERS)
        if mm_frames and mm_frames > frames:
            logger.warning(
                "Khala superres2decoder: codec truncated in mm transport (%d -> %d frames) for request %s",
                mm_frames,
                frames,
                superres_output.request_id,
            )
        duration = int(_scalar_field(info, "duration", 1))
        max_decode_frames = _decode_frames_for_duration(duration)
        if frames > max_decode_frames:
            debug(
                "processor",
                "trim codec to duration",
                request_id=superres_output.request_id,
                src_frames=frames,
                dst_frames=max_decode_frames,
                duration_min=duration,
            )
            codec_flat = codec_flat[: max_decode_frames * KHALA_NUM_QUANTIZERS]
            frames = max_decode_frames
        info["from_stage"] = ["superres"]
        info["num_quantizers"] = [KHALA_NUM_QUANTIZERS]
        info["codec_codes"] = codec_flat
        info["codec_frames"] = [frames]
        info["codec_len"] = [int(codec_flat.numel())]
        info["duration"] = [duration]
        debug(
            "processor",
            "superres2decoder",
            request_id=superres_output.request_id,
            codec_shape=[KHALA_NUM_QUANTIZERS, 1, frames],
            codec_flat_len=int(codec_flat.numel()),
            codec_frames=frames,
            mm_frames=mm_frames,
            codec_head=codec_flat[:8].tolist(),
        )
        decoder_inputs.append(
            OmniTokensPrompt(
                prompt_token_ids=[0],
                additional_information=info or None,
                multimodal_data=None,
            )
        )
    return decoder_inputs
