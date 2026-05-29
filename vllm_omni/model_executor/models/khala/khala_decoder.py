"""Khala Stage 2: DAC RVQ decoder (DacRVQ lazy load)."""
from __future__ import annotations

import inspect
import os
from collections.abc import Iterable
from typing import Any

import torch
import torch.nn as nn

from vllm.config import VllmConfig
from vllm.logger import init_logger

from vllm_omni.model_executor.models.khala.khala_debug import debug
from vllm_omni.model_executor.models.khala.khala_runtime_info import normalize_runtime_info
from vllm_omni.model_executor.models.output_templates import OmniOutput

logger = init_logger(__name__)

KHALA_NUM_QUANTIZERS = 64
KHALA_CODEBOOK_SIZE = 1024
DECODER_SAMPLE_RATE = 44100
DECODER_CHUNK_SIZE = 1920
DECODER_CHUNK_OVERLAP = 480
KHALA_CODEC_FPS = 21.5


def _decode_frames_for_duration(duration_min: int) -> int:
    duration_sec = float(duration_min) * 60.0
    return max(1, round(duration_sec * KHALA_CODEC_FPS / 2.0))


def _is_vllm_warmup() -> bool:
    if os.environ.get("KHALA_DECODER_DEFER_WARMUP", "1") not in (
        "1",
        "true",
        "True",
        "yes",
    ):
        return False
    warmup_markers = (
        "_dummy_run",
        "_compile_or_warm_up_model",
        "_dummy_sampler_run",
        "initialize_from_config",
    )
    for frame in inspect.stack():
        if any(marker in frame.function for marker in warmup_markers):
            return True
    return False


class KhalaDecoderForConditionalGeneration(nn.Module):
    input_modalities = "audio"
    is_text_generation_model = True
    requires_raw_input_tokens = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        self.vllm_config = vllm_config
        self.have_multimodal_outputs = True
        self.has_preprocess = True
        self.requires_raw_input_tokens = True
        self._decoder: nn.Module | None = None
        self._num_quantizers = KHALA_NUM_QUANTIZERS
        self._codebook_size = KHALA_CODEBOOK_SIZE
        self._sample_rate = DECODER_SAMPLE_RATE
        self._decoded = False

    def _checkpoints_dir(self) -> str:
        return os.environ.get(
            "KHALA_CHECKPOINTS",
            os.path.expanduser("~/Khala/checkpoints"),
        )

    def _decoder_root(self) -> str:
        repo = os.environ.get("KHALA_REPO", os.path.expanduser("~/Khala"))
        return os.path.join(repo, "models", "Decoder")

    def _ensure_decoder_loaded(self) -> None:
        if self._decoder is not None:
            return

        from omegaconf import OmegaConf

        config_path = os.path.join(
            self._decoder_root(), "dac_rvq_1024_64_golden.yaml"
        )
        ckpt_path = os.path.join(self._checkpoints_dir(), "dac_rvq_2490000.ckpt")
        if not os.path.isfile(config_path):
            raise FileNotFoundError(f"Khala decoder config not found: {config_path}")
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(f"Khala decoder checkpoint not found: {ckpt_path}")

        from dac_rvq import DacRVQ

        config = OmegaConf.load(config_path)
        decoder = DacRVQ(config)
        checkpoint = torch.load(ckpt_path, map_location="cuda", weights_only=False)
        generator_state_dict = {
            key[len("generator.") :]: value
            for key, value in checkpoint["state_dict"].items()
            if key.startswith("generator.")
        }
        decoder.load_state_dict(generator_state_dict)
        device = self.vllm_config.device_config.device
        decoder.to(device)
        decoder.eval()
        self._decoder = decoder
        logger.info("Khala DacRVQ decoder loaded from %s", ckpt_path)
        debug("decoder", "loaded", ckpt=ckpt_path, device=str(device))

    def embed_input_ids(self, input_ids: torch.Tensor, **_: Any) -> torch.Tensor:
        if input_ids.numel() == 0:
            return torch.empty((0, 1), device=input_ids.device, dtype=torch.float32)
        return torch.zeros(
            (input_ids.shape[0], 1),
            device=input_ids.device,
            dtype=torch.float32,
        )

    def preprocess(
        self,
        input_ids: torch.Tensor,
        input_embeds: torch.Tensor | None = None,
        **req_infos: Any,
    ) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, Any]]:
        info = normalize_runtime_info(req_infos)
        update: dict[str, Any] = {}
        for key in ("codec_frames", "codec_len", "codec_codes", "num_quantizers", "duration"):
            if key in info:
                update[key] = info[key]
        return input_ids, self.embed_input_ids(input_ids), update

    def _unwrap_tensor(self, value: Any) -> torch.Tensor | None:
        if isinstance(value, torch.Tensor):
            return value
        if isinstance(value, list) and value:
            first = value[0]
            if isinstance(first, torch.Tensor):
                return first
        return None

    def _audio_tokens_from_info(
        self, info: dict[str, Any], input_ids: torch.Tensor | None
    ) -> torch.Tensor | None:
        """Prefer native [Q,1,T] codec tensor; fall back to flat input_ids."""
        codec = self._unwrap_tensor(info.get("codec_codes"))
        q = self._num_quantizers
        if codec is not None and codec.numel() >= q:
            if codec.ndim == 3:
                audio_tokens = codec.detach().cpu().long()
            elif codec.ndim == 2:
                audio_tokens = codec.detach().cpu().long().unsqueeze(1)
            else:
                flat = codec.detach().cpu().reshape(-1).long()
                frames = flat.numel() // q
                if frames <= 0:
                    return None
                audio_tokens = flat[: frames * q].reshape(q, 1, frames)
            codec_frames = self._scalar_int(info, "codec_frames")
            if codec_frames and codec_frames > 0 and audio_tokens.size(2) > codec_frames:
                audio_tokens = audio_tokens[..., :codec_frames]
            duration = self._scalar_int(info, "duration")
            if duration and duration > 0:
                max_frames = _decode_frames_for_duration(duration)
                if audio_tokens.size(2) > max_frames:
                    debug(
                        "decoder",
                        "trim codec to duration",
                        src_frames=int(audio_tokens.size(2)),
                        dst_frames=max_frames,
                        duration_min=duration,
                    )
                    audio_tokens = audio_tokens[..., :max_frames]
            return self._sanitize_audio_tokens(audio_tokens)

        if input_ids is None or input_ids.numel() <= 1:
            return None
        flat = input_ids.reshape(-1).to(device="cpu", dtype=torch.long)
        if self._should_skip_decode(flat):
            return None
        flat = self._trim_codec_flat(flat, info)
        if self._should_skip_decode(flat):
            return None
        return self._flat_to_audio_tokens(flat)

    def _scalar_int(self, info: dict[str, Any], key: str) -> int | None:
        val = info.get(key)
        if isinstance(val, list) and val:
            val = val[0]
        if val is None:
            return None
        return int(val)

    def _trim_codec_flat(self, flat: torch.Tensor, info: dict[str, Any]) -> torch.Tensor:
        q = self._num_quantizers
        codec_frames = self._scalar_int(info, "codec_frames")
        if not codec_frames or codec_frames <= 0:
            n = (flat.numel() // q) * q
            return flat[:n]
        src_frames = flat.numel() // q
        if src_frames > codec_frames and src_frames * q == flat.numel():
            chunks = [
                flat[q * src_frames : q * src_frames + codec_frames] for q in range(q)
            ]
            flat = torch.cat(chunks)
            debug(
                "decoder",
                "trim quantizer-major",
                src_frames=src_frames,
                frames=codec_frames,
                original=src_frames * q,
                trimmed=flat.numel(),
            )
        elif flat.numel() > codec_frames * q:
            original = int(flat.numel())
            flat = flat[: codec_frames * q]
            debug(
                "decoder",
                "trim vllm padding",
                original=original,
                trimmed=int(flat.numel()),
                frames=codec_frames,
            )
        n = (flat.numel() // q) * q
        if n != flat.numel():
            debug(
                "decoder",
                "trim partial frame",
                original=int(flat.numel()),
                trimmed=n,
            )
            flat = flat[:n]
        return flat

    def _vocab_size(self) -> int:
        try:
            return int(getattr(self.vllm_config.model_config, "vocab_size", 1024))
        except Exception:
            return 1024

    def compute_logits(
        self,
        hidden_states: Any,
        sampling_metadata: Any = None,
    ) -> torch.Tensor:
        if isinstance(hidden_states, torch.Tensor):
            dev, dtype = hidden_states.device, hidden_states.dtype
            batch = hidden_states.shape[0]
        else:
            dev = self.vllm_config.device_config.device
            dtype = torch.float32
            batch = 1
        return torch.zeros((batch, self._vocab_size()), device=dev, dtype=dtype)

    def _device(self, input_ids: torch.Tensor | None = None) -> torch.device:
        if input_ids is not None and input_ids.numel():
            return input_ids.device
        return self.vllm_config.device_config.device

    def _silent_output(
        self, dev: torch.device, hs: torch.Tensor, sr: int | None = None
    ) -> OmniOutput:
        sample_rate = self._sample_rate if sr is None else int(sr)
        empty = torch.zeros((0,), dtype=torch.float32)
        return OmniOutput(
            text_hidden_states=hs,
            multimodal_outputs={
                "audio": empty,
                "sample_rate": torch.tensor([sample_rate], dtype=torch.int32),
            },
        )

    def _should_skip_decode(self, flat: torch.Tensor) -> bool:
        """Skip DacRVQ for partial AR steps only (not for real zero codec frames)."""
        n = flat.numel()
        q = self._num_quantizers
        if n < q:
            return True
        if n % q != 0:
            return True
        return False

    def _sanitize_audio_tokens(self, audio_tokens: torch.Tensor) -> torch.Tensor:
        codes = audio_tokens.long()
        lo, hi = 0, self._codebook_size - 1
        invalid = (codes < lo) | (codes > hi)
        invalid_count = int(invalid.sum().item())
        if invalid_count:
            logger.warning(
                "Khala decoder clamping %d/%d codec indices to [%d, %d]",
                invalid_count,
                codes.numel(),
                lo,
                hi,
            )
            debug(
                "decoder",
                "clamp codec indices",
                invalid=invalid_count,
                total=codes.numel(),
                min=int(codes.min().item()),
                max=int(codes.max().item()),
            )
            codes = codes.clamp(lo, hi)
        return codes

    def _sanitize_codec_codes(self, flat: torch.Tensor) -> torch.Tensor:
        """Clamp RVQ indices to codebook range; DacRVQ asserts on out-of-range ids."""
        codes = flat.detach().cpu().to(dtype=torch.long).reshape(-1)
        q = self._num_quantizers
        frames = codes.numel() // q
        codes = codes[: frames * q]
        lo, hi = 0, self._codebook_size - 1
        invalid = (codes < lo) | (codes > hi)
        invalid_count = int(invalid.sum().item())
        if invalid_count:
            logger.warning(
                "Khala decoder clamping %d/%d codec indices to [%d, %d]",
                invalid_count,
                codes.numel(),
                lo,
                hi,
            )
            debug(
                "decoder",
                "clamp codec indices",
                invalid=invalid_count,
                total=codes.numel(),
                min=int(codes.min().item()),
                max=int(codes.max().item()),
            )
            codes = codes.clamp(lo, hi)
        return codes

    def _flat_to_audio_tokens(self, flat: torch.Tensor) -> torch.Tensor:
        codes = self._sanitize_codec_codes(flat)
        q = self._num_quantizers
        frames = codes.numel() // q
        codes_qt = codes.reshape(q, frames)
        return self._sanitize_audio_tokens(codes_qt.unsqueeze(1))

    @torch.inference_mode()
    def _decode_chunked(self, audio_tokens: torch.Tensor) -> torch.Tensor:
        assert self._decoder is not None
        decoder_device = next(self._decoder.parameters()).device
        chunk_size = DECODER_CHUNK_SIZE
        overlap_tokens = max(0, min(DECODER_CHUNK_OVERLAP, chunk_size - 1))
        stride = chunk_size - overlap_tokens if overlap_tokens > 0 else chunk_size

        waveform = None
        prev_token_len = 0
        prev_waveform_chunk_len = 0

        for start in range(0, audio_tokens.size(2), stride):
            token_chunk = audio_tokens[..., start : start + chunk_size]
            if token_chunk.device != decoder_device:
                token_chunk = token_chunk.to(decoder_device, non_blocking=True)
            waveform_chunk = self._decoder.decode(token_chunk).detach().cpu()
            current_token_len = token_chunk.size(2)
            current_waveform_chunk_len = waveform_chunk.size(2)

            if waveform is None or overlap_tokens == 0:
                waveform = waveform_chunk
                prev_token_len = current_token_len
                prev_waveform_chunk_len = current_waveform_chunk_len
                del token_chunk, waveform_chunk
                continue

            actual_overlap_tokens = min(
                overlap_tokens, prev_token_len, current_token_len
            )
            prev_overlap_samples = round(
                prev_waveform_chunk_len
                * actual_overlap_tokens
                / max(1, prev_token_len)
            )
            curr_overlap_samples = round(
                current_waveform_chunk_len
                * actual_overlap_tokens
                / max(1, current_token_len)
            )
            overlap_samples = min(prev_overlap_samples, curr_overlap_samples)

            if overlap_samples > 0:
                fade_out = torch.linspace(
                    1.0, 0.0, overlap_samples, dtype=waveform.dtype
                ).view(1, 1, -1)
                fade_in = 1.0 - fade_out
                blended = (
                    waveform[:, :, -overlap_samples:] * fade_out
                    + waveform_chunk[:, :, :overlap_samples] * fade_in
                )
                waveform = torch.cat(
                    [
                        waveform[:, :, :-overlap_samples],
                        blended,
                        waveform_chunk[:, :, overlap_samples:],
                    ],
                    dim=2,
                )
            else:
                waveform = torch.cat([waveform, waveform_chunk], dim=2)

            prev_token_len = current_token_len
            prev_waveform_chunk_len = current_waveform_chunk_len
            del token_chunk, waveform_chunk

        if waveform is None:
            return torch.zeros(0, dtype=torch.float32)
        # DacRVQ returns [batch=1, channels=2, samples] for the golden stereo config.
        # Keep [C, S]; flattening to 1-D later collapses L||R into mono at 2x duration.
        return waveform.squeeze(0).to(dtype=torch.float32)

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        intermediate_tensors: Any = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> OmniOutput:
        dev = self._device(input_ids)
        n = (
            int(input_ids.shape[0])
            if input_ids is not None and input_ids.numel()
            else 1
        )
        hs = torch.zeros((n, 1), device=dev, dtype=torch.float32)

        if _is_vllm_warmup():
            return self._silent_output(dev, hs)

        if self._decoded:
            return self._silent_output(dev, hs)

        if input_ids is None or input_ids.numel() == 0:
            return self._silent_output(dev, hs)

        info = normalize_runtime_info(kwargs)
        audio_tokens = self._audio_tokens_from_info(info, input_ids)
        if audio_tokens is None:
            debug("decoder", "skip decode", codec_len=int(input_ids.numel()))
            return self._silent_output(dev, hs)
        debug(
            "decoder",
            "forward start",
            codec_shape=list(audio_tokens.shape),
            codec_frames=int(audio_tokens.size(2)),
            codec_head=audio_tokens.reshape(-1)[:8].tolist(),
            from_tensor=bool(self._unwrap_tensor(info.get("codec_codes")) is not None),
        )

        try:
            self._ensure_decoder_loaded()
            debug(
                "decoder",
                "decode start",
                frames=audio_tokens.size(2),
                quantizers=audio_tokens.size(0),
            )
            wav = self._decode_chunked(audio_tokens)
            if wav.numel() == 0:
                debug("decoder", "empty waveform")
                return self._silent_output(dev, hs)
            debug(
                "decoder",
                "decode done",
                shape=list(wav.shape),
                samples=wav.numel(),
                rms=float(wav.pow(2).mean().sqrt().item()),
                max=float(wav.abs().max().item()),
            )
            peak = float(wav.abs().max().item())
            if peak > 1.0:
                wav = wav * (0.97 / peak)
            self._decoded = True
            return OmniOutput(
                text_hidden_states=hs,
                multimodal_outputs={
                    "audio": wav.detach().cpu().contiguous(),
                    "sample_rate": torch.tensor(
                        [self._sample_rate], dtype=torch.int32
                    ),
                },
            )
        except Exception as exc:
            logger.warning("Khala decoder failed (%s); returning silent audio", exc)
            debug("decoder", "failed", error=str(exc))
            return self._silent_output(dev, hs)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return set()
