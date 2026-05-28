"""Shared Megatron runtime helpers for Khala vLLM-Omni stages."""
from __future__ import annotations

import inspect
import os
import sys
import warnings
from functools import partial
from typing import Any

import gc
import numpy as np
import time
import torch

from vllm.logger import init_logger

from vllm_omni.model_executor.models.khala.khala_debug import StepTimer, debug

logger = init_logger(__name__)

NUM_QUANTIZERS = 64
VQ0_START_ID = 128256
TASK0_MARKER = 128255
PAD_TOKEN_ID = -1
CODEBOOK_SIZE = 1024
TOKENS_PER_MINUTE = 2584
# Khala backend: duration_sec ~= frames / CODEC_FPS * 2 (DacRVQ hop vs metadata fps)
CODEC_FPS = 21.5
BACKBONE_MAX_PROMPT_LEN = 4096
SUPERRES_MAX_PROMPT_LEN = 2048

BACKBONE_VOCAB = 130304
SUPERRES_VOCAB = 193792

_megatron_initialized = False
_megatron_stage: str | None = None
_patched_embedding = False


def khala_repo() -> str:
    return os.environ.get("KHALA_REPO", os.path.expanduser("~/Khala"))


def checkpoints_dir() -> str:
    return os.environ.get("KHALA_CHECKPOINTS", os.path.join(khala_repo(), "checkpoints"))


def megatron_root() -> str:
    return os.path.join(khala_repo(), "models", "Megatron")


def decoder_root() -> str:
    return os.path.join(khala_repo(), "models", "Decoder")


def tokenizer_path() -> str:
    return os.path.join(khala_repo(), "models", "Tokenizer")


_khala_text_tokenizer = None


def get_khala_text_tokenizer():
    """Load HuggingFace tokenizer only (no Megatron init)."""
    global _khala_text_tokenizer
    if _khala_text_tokenizer is not None:
        return _khala_text_tokenizer
    path = tokenizer_path()
    if not os.path.isdir(path):
        raise RuntimeError(f"Khala tokenizer not found: {path}")
    try:
        import transformers

        _khala_text_tokenizer = transformers.AutoTokenizer.from_pretrained(
            path,
            trust_remote_code=True,
            local_files_only=True,
        )
    except Exception as exc:
        from transformers import PreTrainedTokenizerFast

        logger.warning("AutoTokenizer failed (%s), using tokenizer.json", exc)
        _khala_text_tokenizer = PreTrainedTokenizerFast(
            tokenizer_file=os.path.join(path, "tokenizer.json"),
            bos_token="<|begin_of_text|>",
            eos_token="<|end_of_text|>",
        )
    return _khala_text_tokenizer


def tokenize_khala_text(prompt_text: str) -> list[int]:
    tokenizer = get_khala_text_tokenizer()
    return tokenizer.encode(
        prompt_text,
        add_special_tokens=False,
        return_tensors="pt",
    )[0].tolist()


def backbone_checkpoint() -> str:
    return os.path.join(checkpoints_dir(), "backbone")


def superres_checkpoint() -> str:
    return os.path.join(checkpoints_dir(), "superresolution")


def setup_sys_path() -> None:
    for path in (khala_repo(), megatron_root(), decoder_root()):
        if path not in sys.path:
            sys.path.insert(0, path)


def _is_vllm_warmup() -> bool:
    if os.environ.get("KHALA_MEGATRON_DEFER_WARMUP", "1") not in (
        "1",
        "true",
        "True",
        "yes",
    ):
        return False
    markers = (
        "_dummy_run",
        "_compile_or_warm_up_model",
        "_dummy_sampler_run",
        "initialize_from_config",
    )
    for frame in inspect.stack():
        if any(marker in frame.function for marker in markers):
            return True
    return False


def _ensure_dist_env() -> None:
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", os.environ.get("KHALA_MASTER_PORT", "29501"))
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("LOCAL_RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    # cmp05 / shared lab hosts: NCCL net plugin can segfault on single-GPU Megatron init.
    os.environ.setdefault("NCCL_IB_DISABLE", "1")
    os.environ.setdefault("NCCL_P2P_DISABLE", "1")
    os.environ.setdefault("NCCL_SOCKET_IFNAME", "lo")
    os.environ.setdefault("NCCL_NET", "Socket")


def _argv_has(flag: str) -> bool:
    return flag in sys.argv


def _append_argv(args: list[str]) -> None:
    for arg in args:
        if arg not in sys.argv:
            sys.argv.append(arg)


def patch_language_model_embedding() -> None:
    global _patched_embedding
    if _patched_embedding:
        return
    import megatron.core.models.common.embeddings.language_model_embedding as embedding_module
    from megatron.core import tensor_parallel

    original_init = embedding_module.LanguageModelEmbedding.__init__

    def patched_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.word_embeddings = tensor_parallel.MultiLayerVocabParallelEmbedding(
            num_embeddings=self.vocab_size,
            embedding_dim=self.config.hidden_size,
            init_method=self.config.embedding_init_method,
            reduce_scatter_embeddings=self.reduce_scatter_embeddings,
            config=self.config,
            tp_group=self.tp_group,
        )

    embedding_module.LanguageModelEmbedding.__init__ = patched_init
    _patched_embedding = True
    logger.info("Khala Megatron: patched LanguageModelEmbedding")


def add_megatron_args(parser):
    from examples.inference.gpt.utils import add_common_inference_args

    add_common_inference_args(parser)
    group = parser.add_argument_group(title="khala_vllm")
    group.add_argument("--stream", action="store_true", default=False)
    return parser


def _build_megatron_argv(stage: str) -> list[str]:
    program = sys.argv[0] if sys.argv else "khala_vllm"
    if stage == "backbone":
        ckpt = backbone_checkpoint()
        vocab = BACKBONE_VOCAB
        num_tokens = os.environ.get("KHALA_NUM_TOKENS_TO_GENERATE", "23552")
        max_seq = os.environ.get("KHALA_INFERENCE_MAX_SEQ_LENGTH", "25600")
        return [
            program,
            "--load",
            ckpt,
            "--vocab-size",
            str(vocab),
            "--use-checkpoint-args",
            "--tensor-model-parallel-size",
            "1",
            "--pipeline-model-parallel-size",
            "1",
            "--tokenizer-type",
            "NullTokenizer",
            "--norm-epsilon",
            "1e-6",
            "--num-tokens-to-generate",
            num_tokens,
            "--inference-max-seq-length",
            max_seq,
            "--distributed-backend",
            "gloo",
            "--bf16",
        ]
    ckpt = superres_checkpoint()
    vocab = SUPERRES_VOCAB
    return [
        program,
        "--load",
        ckpt,
        "--vocab-size",
        str(vocab),
        "--use-checkpoint-args",
        "--tensor-model-parallel-size",
        "1",
        "--pipeline-model-parallel-size",
        "1",
        "--tokenizer-type",
        "NullTokenizer",
        "--norm-epsilon",
        "1e-6",
        "--inference-max-seq-length",
        "8192",
        "--distributed-backend",
        "gloo",
        "--bf16",
    ]


def _configure_megatron_args_for_local(args) -> None:
    """Khala checkpoints target NGC+TE; vLLM venv uses local Megatron fallbacks."""
    args.apply_rope_fusion = False
    if hasattr(args, "transformer_impl"):
        args.transformer_impl = "local"
    if hasattr(args, "use_te"):
        args.use_te = False
    if hasattr(args, "no_persist_layer_norm"):
        args.no_persist_layer_norm = True
    if hasattr(args, "gradient_accumulation_fusion"):
        args.gradient_accumulation_fusion = False
    if hasattr(args, "bias_gelu_fusion"):
        args.bias_gelu_fusion = False
    if hasattr(args, "bias_swiglu_fusion"):
        args.bias_swiglu_fusion = False
    if hasattr(args, "bias_dropout_fusion"):
        args.bias_dropout_fusion = False
    if hasattr(args, "masked_softmax_fusion"):
        args.masked_softmax_fusion = False
    if hasattr(args, "enable_cuda_graph"):
        args.enable_cuda_graph = False
    if hasattr(args, "flash_decode"):
        args.flash_decode = False


def ensure_megatron_initialized(stage: str) -> None:
    global _megatron_initialized, _megatron_stage
    if _megatron_initialized and _megatron_stage == stage:
        return
    if _megatron_initialized and _megatron_stage != stage:
        raise RuntimeError(
            f"Megatron already initialized for {_megatron_stage!r}, "
            f"cannot re-init for {stage!r} in the same process"
        )

    setup_sys_path()
    _ensure_dist_env()
    patch_language_model_embedding()

    saved_argv = sys.argv[:]
    sys.argv = _build_megatron_argv(stage)
    try:
        from megatron.training.initialize import initialize_megatron

        initialize_megatron(
            extra_args_provider=add_megatron_args,
            args_defaults={
                "no_load_rng": True,
                "no_load_optim": True,
                "micro_batch_size": 1,
                "exit_on_missing_checkpoint": True,
                "apply_rope_fusion": False,
                "transformer_impl": "local",
                "no_persist_layer_norm": True,
                "gradient_accumulation_fusion": False,
                "distributed_backend": "gloo",
            },
        )
        from megatron.training import get_args

        _configure_megatron_args_for_local(get_args())
    finally:
        sys.argv = saved_argv
    _megatron_initialized = True
    _megatron_stage = stage
    logger.info("Khala Megatron initialized for stage=%s", stage)


class PassThroughTokenizer:
    def __init__(self, vocab_size: int, eod_id: int = 128001):
        self.vocab_size = vocab_size
        self.eod = eod_id
        self.bos = eod_id
        self.eos = eod_id

    def tokenize(self, text):
        return text

    def detokenize(self, token_ids, **kwargs):
        return token_ids

    def offsets(self, ids, text):
        return [0] * len(ids)


def get_backbone_inference_engine(model, vocab_size: int):
    from megatron.core.inference.contexts import StaticInferenceContext
    from megatron.core.inference.engines import StaticInferenceEngine
    from megatron.core.inference.model_inference_wrappers.gpt.gpt_inference_wrapper import (
        GPTInferenceWrapper,
    )
    from megatron.core.inference.model_inference_wrappers.inference_wrapper_config import (
        InferenceWrapperConfig,
    )
    from megatron.core.inference.text_generation_controllers.text_generation_controller import (
        TextGenerationController,
    )
    from megatron.training import get_args

    args = get_args()
    if getattr(args, "max_batch_size", None) is not None:
        warnings.warn("`--max-batch-size` deprecated; use `--inference-max-requests`.")
        args.inference_max_batch_size = max(
            args.max_batch_size, args.inference_max_batch_size
        )

    tokenizer = PassThroughTokenizer(vocab_size=vocab_size)
    wrapper_config = InferenceWrapperConfig(
        hidden_size=args.hidden_size,
        inference_batch_times_seqlen_threshold=args.inference_batch_times_seqlen_threshold,
        fp32_residual_connection=args.fp32_residual_connection,
        params_dtype=args.params_dtype,
        padded_vocab_size=args.padded_vocab_size,
        inference_max_requests=args.inference_max_batch_size,
        inference_max_seq_length=args.inference_max_seq_length,
        nccl_all_reduce_for_prefill=getattr(args, "nccl_all_reduce_for_prefill", False),
        fp8=getattr(args, "fp8", False),
    )
    inference_context = StaticInferenceContext.from_config(wrapper_config)
    wrapped_model = GPTInferenceWrapper(model, wrapper_config, inference_context)
    controller = TextGenerationController(
        inference_wrapped_model=wrapped_model,
        tokenizer=tokenizer,
    )
    return StaticInferenceEngine(text_generation_controller=controller)


class KhalaMegatronRuntime:
    """Per-stage Megatron model holder (one stage per vLLM worker process)."""

    def __init__(self, stage: str) -> None:
        self.stage = stage
        self.tokenizer = None
        self.model = None
        self.engine = None
        self.ready = False
        self._released = False

    def ensure_loaded(self) -> None:
        if self._released or _is_vllm_warmup():
            debug(self.stage, "ensure_loaded skipped", released=self._released)
            return
        if self.ready:
            return
        debug(self.stage, "ensure_loaded start")
        timer = StepTimer(self.stage, "ensure_loaded")
        ensure_megatron_initialized(self.stage)
        self._load_text_tokenizer()
        if self.stage == "backbone":
            self._load_backbone()
        else:
            self._load_superres()
        self.ready = True
        timer.done()

    def _load_text_tokenizer(self) -> None:
        if self.tokenizer is not None:
            return
        self.tokenizer = get_khala_text_tokenizer()
        logger.info("Khala tokenizer loaded from %s", tokenizer_path())

    def tokenize(self, prompt_text: str) -> list[int]:
        if self.tokenizer is None:
            self.tokenizer = get_khala_text_tokenizer()
        return tokenize_khala_text(prompt_text)

    def _load_backbone(self) -> None:
        from megatron.core.inference.sampling_params import SamplingParams
        from megatron.training import get_args, get_model
        from megatron.training.checkpointing import load_checkpoint
        from model_provider import model_provider
        from gpt_builders import gpt_builder

        args = get_args()
        args.load = backbone_checkpoint()
        args.vocab_size = BACKBONE_VOCAB
        args.padded_vocab_size = BACKBONE_VOCAB
        _configure_megatron_args_for_local(args)
        debug("backbone", "loading checkpoint", path=args.load)

        model_list = get_model(partial(model_provider, gpt_builder), wrap_with_ddp=False)
        load_checkpoint(model_list, None, None, strict=False)
        model = model_list[0]
        model.eval()
        engine = get_backbone_inference_engine(model, BACKBONE_VOCAB)
        self.model = model
        self.engine = engine
        logger.info("Khala backbone loaded from %s", args.load)
        debug("backbone", "checkpoint loaded", path=args.load)

        if getattr(args, "enable_cuda_graph", False):
            engine.generate(
                prompts=[[0, 1, 2, 3]],
                sampling_params=SamplingParams(num_tokens_to_generate=8),
            )

    def _load_superres(self) -> None:
        from megatron.core.transformer.enums import AttnMaskType
        from megatron.training import get_args, get_model
        from megatron.training.checkpointing import load_checkpoint
        from model_provider import model_provider
        from gpt_builders import gpt_builder

        args = get_args()
        args.load = superres_checkpoint()
        args.vocab_size = SUPERRES_VOCAB
        args.padded_vocab_size = SUPERRES_VOCAB
        _configure_megatron_args_for_local(args)

        saved_flash_decode = getattr(args, "flash_decode", False)
        saved_enable_cuda_graph = getattr(args, "enable_cuda_graph", False)
        args.flash_decode = False
        args.enable_cuda_graph = False

        debug("superres", "loading checkpoint", path=args.load)
        model_list = get_model(partial(model_provider, gpt_builder), wrap_with_ddp=False)
        load_checkpoint(model_list, None, None, strict=False)
        model = model_list[0]
        model.eval()

        args.flash_decode = saved_flash_decode
        args.enable_cuda_graph = saved_enable_cuda_graph

        inner_model = getattr(model, "module", model)
        for layer in inner_model.decoder.layers:
            layer.self_attention.attn_mask_type = AttnMaskType.padding

        self.model = model
        logger.info("Khala superres loaded from %s", args.load)
        debug("superres", "checkpoint loaded", path=args.load)

    @torch.inference_mode()
    def generate_backbone(
        self,
        prompt_ids: list[int],
        *,
        top_k: int,
        temperature: float,
        duration: int,
    ) -> list[int]:
        from megatron.core.inference.sampling_params import SamplingParams
        from megatron.training import get_args

        self.ensure_loaded()
        assert self.engine is not None
        args = get_args()
        num_tokens = round(TOKENS_PER_MINUTE * (float(duration) + 0.8))
        debug(
            "backbone",
            "generate start",
            prompt_len=len(prompt_ids),
            prompt_head=prompt_ids[:8],
            top_k=top_k,
            temperature=temperature,
            duration_min=duration,
            target_tokens=num_tokens,
        )
        args.num_tokens_to_generate = num_tokens
        sampling_params = SamplingParams(
            temperature=float(temperature),
            top_k=int(top_k),
            num_tokens_to_generate=num_tokens,
        )
        timer = StepTimer("backbone", "engine.generate")
        result = self.engine.generate(
            prompts=[prompt_ids],
            sampling_params=sampling_params,
        )[0]
        generated = result.generated_tokens.cpu().tolist()
        if len(generated) % 2 != 0:
            debug("backbone", "trimming odd token count", original=len(generated))
            generated = generated[:-1]
        target = expected_backbone_pair_count(duration)
        if len(generated) > target:
            debug(
                "backbone",
                "trimming to duration target",
                target=target,
                original=len(generated),
            )
            generated = generated[:target]
        timer.done(num_tokens=len(generated))
        debug(
            "backbone",
            "generate done",
            num_tokens=len(generated),
            head=generated[:8],
            tail=generated[-8:],
        )
        return generated

    @staticmethod
    def prepare_superres_inputs(
        text_tokens: np.ndarray,
        audio_tokens: np.ndarray,
        max_seq_len: int,
    ) -> dict[str, Any]:
        text_len = len(text_tokens)
        if len(audio_tokens) % 2 != 0:
            audio_tokens = audio_tokens[:-1]
        audio_tokens_2d = audio_tokens.reshape(-1, 2)
        audio_len = audio_tokens_2d.shape[0]

        tokens = torch.full((max_seq_len, 2), PAD_TOKEN_ID, dtype=torch.long)
        if text_len > 0:
            tokens[:text_len, 0] = torch.from_numpy(text_tokens.copy())
        tokens[text_len : text_len + audio_len] = torch.from_numpy(audio_tokens_2d.copy())

        attention_mask = torch.ones(max_seq_len, dtype=torch.bool)
        attention_mask[: text_len + audio_len] = False
        loss_mask = (tokens[:, -1] != PAD_TOKEN_ID).float()
        position_ids = torch.arange(max_seq_len, dtype=torch.long)
        return {
            "tokens": tokens.unsqueeze(0),
            "attention_mask": attention_mask.unsqueeze(0).unsqueeze(0).unsqueeze(0),
            "loss_mask": loss_mask.unsqueeze(0),
            "position_ids": position_ids.unsqueeze(0),
            "text_len": text_len,
            "audio_len": audio_len,
        }

    @staticmethod
    def generate_superres_manual_projection(
        model,
        tokens: torch.Tensor,
        attention_mask: torch.Tensor,
        loss_mask: torch.Tensor,
        position_ids: torch.Tensor,
        text_len: int,
        audio_len: int,
        top_k: int,
    ) -> torch.Tensor:
        final_output_2d = torch.zeros(
            1,
            tokens.size(1),
            NUM_QUANTIZERS,
            device=tokens.device,
            dtype=tokens.dtype,
        )
        final_output_2d[..., :2] = tokens[..., :2]

        inner_model = getattr(model, "module", model)
        if inner_model.share_embeddings_and_output_weights:
            output_weight = inner_model.shared_embedding_or_output_weight()
        else:
            output_weight = inner_model.output_layer.weight

        for idx in range(2, NUM_QUANTIZERS):
            q_step = idx - 1
            q_total = NUM_QUANTIZERS - 2
            t0 = time.perf_counter()
            debug(
                "superres",
                f"manual_projection q={q_step}/{q_total} start",
                seq_len=tokens.size(1),
                text_len=text_len,
                audio_len=audio_len,
            )
            final_output_2d[:, text_len - 1, 0] = TASK0_MARKER - idx
            hidden_states = inner_model.forward_hidden_states(
                input_ids=final_output_2d[..., :idx],
                position_ids=position_ids,
                attention_mask=attention_mask,
            )
            hidden_states = hidden_states.transpose(0, 1).contiguous()
            min_id = VQ0_START_ID + idx * 1024
            output_slice = output_weight[min_id : min_id + 1024].to(hidden_states.dtype)
            logits = torch.matmul(hidden_states, output_slice.t()).float()
            k = min(max(1, int(top_k)), logits.shape[-1])
            top_values, top_indices = torch.topk(logits, k, dim=-1)
            del logits
            probabilities = torch.softmax(top_values.float(), dim=-1)
            q = torch.empty_like(probabilities).exponential_(1.0)
            sampled_in_topk = torch.argmax(probabilities / q, dim=-1)
            sampled_tokens = (
                torch.gather(top_indices, -1, sampled_in_topk.unsqueeze(-1)).squeeze(-1)
                + min_id
            )
            sampled_tokens = torch.where(loss_mask.bool(), sampled_tokens, PAD_TOKEN_ID)
            final_output_2d[..., idx] = sampled_tokens.squeeze(-1)
            elapsed = time.perf_counter() - t0
            debug(
                "superres",
                f"manual_projection q={q_step}/{q_total} done",
                elapsed_s=f"{elapsed:.1f}",
            )
            logger.info(
                "Khala superres manual_projection quantizer %d/%d (%.1fs)",
                q_step,
                q_total,
                elapsed,
            )

        audio_tokens = final_output_2d[:, text_len : text_len + audio_len, :]
        return audio_tokens.permute(2, 0, 1).clone()

    @torch.inference_mode()
    def generate_superres(
        self,
        superres_prompt_ids: list[int],
        backbone_tokens: list[int],
        *,
        top_k: int,
    ) -> torch.Tensor:
        self.ensure_loaded()
        assert self.model is not None

        # Backbone emits interleaved quantizer pairs; odd length cannot reshape.
        if len(backbone_tokens) % 2 != 0:
            debug(
                "superres",
                "trimming odd backbone token count",
                original=len(backbone_tokens),
            )
            backbone_tokens = backbone_tokens[:-1]

        backbone_tokens = sanitize_backbone_tokens(backbone_tokens)

        text_tokens = np.array(superres_prompt_ids, dtype=np.int64)
        audio_tokens = np.array(backbone_tokens, dtype=np.int64)
        text_len = len(text_tokens)
        audio_len = len(audio_tokens) // 2
        actual_seq_len = text_len + audio_len
        max_seq_len = 8192 if actual_seq_len < 8192 else actual_seq_len
        debug(
            "superres",
            "generate start",
            text_len=text_len,
            audio_len=audio_len,
            actual_seq_len=actual_seq_len,
            max_seq_len=max_seq_len,
            backbone_tokens=len(backbone_tokens),
            top_k=top_k,
        )

        input_dict = self.prepare_superres_inputs(text_tokens, audio_tokens, max_seq_len)
        device = torch.device("cuda")
        tokens = input_dict["tokens"].to(device)
        attention_mask = input_dict["attention_mask"].to(device)
        loss_mask = input_dict["loss_mask"].to(device)
        position_ids = input_dict["position_ids"].to(device)

        audio_output = self.generate_superres_manual_projection(
            self.model,
            tokens,
            attention_mask,
            loss_mask,
            position_ids,
            text_len,
            audio_len,
            top_k,
        )
        torch.cuda.synchronize()
        audio_output = blind_subtract_superres_codec(audio_output)
        debug("superres", "generate done", shape=list(audio_output.shape), output=audio_output)
        logger.info(
            "Khala superres finished: shape=%s",
            tuple(audio_output.shape),
        )
        return audio_output

    def release_gpu_memory(self) -> None:
        """Drop Megatron weights so later stages can share one GPU."""
        self.engine = None
        self.model = None
        self.ready = False
        self._released = True
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info("Khala %s released GPU memory", self.stage)
        debug(self.stage, "released GPU memory")


_backbone_runtime: KhalaMegatronRuntime | None = None
_superres_runtime: KhalaMegatronRuntime | None = None


def get_backbone_runtime() -> KhalaMegatronRuntime:
    global _backbone_runtime
    if _backbone_runtime is None:
        _backbone_runtime = KhalaMegatronRuntime("backbone")
    return _backbone_runtime


def get_superres_runtime() -> KhalaMegatronRuntime:
    global _superres_runtime
    if _superres_runtime is None:
        _superres_runtime = KhalaMegatronRuntime("superres")
    return _superres_runtime


def expected_backbone_pair_count(duration: int) -> int:
    """Interleaved q0/q1 pairs Megatron backbone should emit for duration (minutes)."""
    n = round(TOKENS_PER_MINUTE * (float(duration) + 0.8))
    return n - (n % 2)


def expected_codec_frames(duration: int) -> int:
    return expected_backbone_pair_count(duration) // 2


def sanitize_backbone_tokens(backbone_tokens: list[int]) -> list[int]:
    """Clamp interleaved q0/q1 backbone ids into their codebook vocab ranges."""
    if len(backbone_tokens) % 2:
        backbone_tokens = backbone_tokens[:-1]
    out: list[int] = []
    for i, raw in enumerate(backbone_tokens):
        q = i % 2
        base = VQ0_START_ID + q * CODEBOOK_SIZE
        hi = base + CODEBOOK_SIZE - 1
        tok = int(raw)
        if tok < base or tok > hi:
            if i > 0:
                prev = out[i - 1]
                if base <= prev <= hi:
                    tok = prev
                else:
                    tok = base
            else:
                tok = base
            debug(
                "superres",
                "sanitize backbone token",
                index=i,
                quantizer=q,
                raw=int(raw),
                fixed=tok,
            )
        out.append(tok)
    return out


def audio_frames_for_duration(duration_min: int) -> int:
    """Decode only the RVQ frames that match requested minutes (~60s for duration=1)."""
    duration_sec = float(duration_min) * 60.0
    return max(1, round(duration_sec * CODEC_FPS / 2.0))


def blind_subtract_superres_codec(audio_output: torch.Tensor) -> torch.Tensor:
    """Map Megatron vocab IDs to RVQ codebook indices (official Khala backend)."""
    out = audio_output.clone()
    for q in range(NUM_QUANTIZERS):
        out[q] -= VQ0_START_ID + q * CODEBOOK_SIZE
    return out


def clamp_prompt_ids(prompt_ids: list[int], max_len: int, label: str) -> list[int]:
    if len(prompt_ids) <= max_len:
        return prompt_ids
    last_token = prompt_ids[-1]
    trimmed = prompt_ids[: max_len - 1] + [last_token]
    logger.warning("%s prompt truncated to %d tokens (max %d)", label, len(trimmed), max_len)
    return trimmed
