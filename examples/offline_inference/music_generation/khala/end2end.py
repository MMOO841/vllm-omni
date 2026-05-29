"""Khala offline inference end-to-end scaffold."""
from __future__ import annotations

import logging
import os
import sys

import numpy as np
import soundfile as sf
import torch

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

from vllm.utils.argparse_utils import FlexibleArgumentParser
from vllm_omni import Omni
from vllm_omni.engine.arg_utils import nullify_stage_engine_defaults

logger = logging.getLogger(__name__)

DEFAULT_MODEL = os.path.expanduser("~/Khala/omni_model")


def _p(msg: str, **fields) -> None:
    parts = [f"[Khala/end2end] {msg}"]
    for k, v in fields.items():
        parts.append(f"{k}={v!r}")
    line = " ".join(parts)
    print(line, flush=True)
    sys.stderr.write(line + "\n")
    sys.stderr.flush()


def build_prompt(
    *,
    tags: str,
    lyrics: str,
    duration_minutes: int = 1,
    genre: str = "Pop",
    language: str = "Chinese",
) -> dict:
    from vllm_omni.model_executor.models.khala.khala_prompt import (
        prepare_prompt_ids_from_request,
    )

    info = {
        "mode": ["vocal"],
        "prompt_mode": ["tags"],
        "tags": [tags],
        "lyrics": [lyrics],
        "duration": [duration_minutes],
        "genre": [genre],
        "language": [language],
        "max_new_tokens": [32752],
    }
    backbone_ids, superres_ids, fields = prepare_prompt_ids_from_request(info)
    info["superres_prompt_ids"] = superres_ids
    info["khala_request_fields"] = fields
    return {
        "prompt_token_ids": backbone_ids,
        "additional_information": info,
    }


def save_audio(output_dir: str, request_id: str, mm: dict) -> str | None:
    audio_data = mm.get("audio")
    if audio_data is None:
        audio_data = mm.get("model_outputs")
    if audio_data is None:
        _p("save_audio: no audio in multimodal", keys=list(mm.keys()))
        return None
    if isinstance(audio_data, list):
        if not audio_data:
            return None
        audio_data = audio_data[0]
    if isinstance(audio_data, torch.Tensor):
        audio_tensor = audio_data.detach().float().cpu()
    else:
        audio_tensor = torch.as_tensor(audio_data).float().cpu()
    sr_raw = mm.get("sr", 44100)
    if isinstance(sr_raw, list):
        sr_val = sr_raw[-1] if sr_raw else 44100
    else:
        sr_val = sr_raw
    sr = int(sr_val.item()) if hasattr(sr_val, "item") else int(sr_val)
    if audio_tensor.ndim == 2:
        # Decoder emits [C, S]; soundfile expects [S, C] for stereo PCM.
        samples = audio_tensor.numpy().T
        n_frames = samples.shape[0]
        n_channels = samples.shape[1]
    else:
        samples = audio_tensor.flatten().numpy()
        n_frames = samples.size
        n_channels = 1
    if samples.size == 0:
        samples = np.zeros((1, 1), dtype=np.float32)
        n_frames, n_channels = 1, 1
    path = os.path.join(output_dir, f"khala_0_{request_id}.wav")
    sf.write(path, samples, sr)
    _p("Wrote WAV", path=path, frames=n_frames, channels=n_channels, sr=sr)
    logger.info("Wrote %s (%d frames, %d channels)", path, n_frames, n_channels)
    return path


def main(args) -> None:
    os.makedirs(args.output_dir, exist_ok=True)
    _p(
        "main start",
        model=args.model,
        stage_configs=args.stage_configs_path,
        duration=args.duration,
    )
    prompt = build_prompt(
        tags=args.tags,
        lyrics=args.lyrics,
        duration_minutes=args.duration,
    )
    omni_kwargs = vars(args).copy()
    omni_kwargs["model"] = args.model
    omni = Omni(**omni_kwargs)
    _p("Omni constructed, calling generate")
    for stage_outputs in omni.generate([prompt]):
        output = stage_outputs.request_output
        if output.outputs and output.outputs[0].multimodal_output:
            mm = output.outputs[0].multimodal_output
            _p(
                "stage output",
                request_id=output.request_id,
                finished=output.finished,
                mm_keys=list(mm.keys()),
            )
            save_audio(args.output_dir, output.request_id, mm)


def parse_args():
    parser = FlexibleArgumentParser(description="Khala offline inference")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument(
        "--stage-configs-path",
        type=str,
        default="vllm_omni/model_executor/stage_configs/khala.yaml",
    )
    parser.add_argument("--output-dir", type=str, default=os.path.expanduser("~/khala_omni_out"))
    parser.add_argument("--khala-checkpoints", type=str, default=None)
    parser.add_argument("--khala-repo", type=str, default=None)
    parser.add_argument(
        "--tags",
        type=str,
        default="Pop, upbeat, female vocal, piano",
    )
    parser.add_argument(
        "--lyrics",
        type=str,
        default="Under the city lights we run\nDancing until the night is done",
    )
    parser.add_argument("--duration", type=int, default=1)
    nullify_stage_engine_defaults(parser)
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main(parse_args())
