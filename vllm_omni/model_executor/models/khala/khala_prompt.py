"""Khala prompt construction for vLLM-Omni stages."""
from __future__ import annotations

from typing import Any

from vllm_omni.model_executor.models.khala.khala_megatron import (
    BACKBONE_MAX_PROMPT_LEN,
    SUPERRES_MAX_PROMPT_LEN,
    clamp_prompt_ids,
    tokenize_khala_text,
)

BOS = "<|begin_of_text|>"
EOM = "<|eom_id|>"
BOL = "<|start_header_id|>"
EOT = "<|eot_id|>"
BOA = "<|python_tag|>"
END_OF_LINE = "<|end_header_id|>"


def _first(info: dict[str, Any] | None, key: str, default: str = "") -> str:
    if not info:
        return default
    value = info.get(key)
    if value is None:
        return default
    if isinstance(value, list):
        return str(value[0]) if value else default
    return str(value)


def compose_prompt_text(
    *,
    lyrics: str,
    genre: str,
    language: str,
    duration: int,
    tags: str,
    description: str,
) -> str:
    metadata_text = description.strip() or tags.strip() or genre
    if language != "Instrumental":
        lyrics_text = lyrics.strip().replace("\n", END_OF_LINE)
        return (
            f"{BOS}{metadata_text}{EOM}{language}{EOM}"
            f"{BOL}{END_OF_LINE}{lyrics_text}{EOM}"
            f"<|reserved_special_token_{duration}|>{EOT}{BOA}"
        )
    return (
        f"{BOS}{metadata_text}{EOM}{language}{EOM}"
        f"<|reserved_special_token_{duration}|>{EOT}{BOA}"
    )


def prepare_prompt_texts(
    *,
    genre: str,
    language: str,
    tags: str,
    description: str,
    duration: int,
    lyrics: str,
    superres_text_mode: str = "same_as_backbone",
) -> tuple[str, str]:
    if superres_text_mode == "same_as_backbone":
        backbone_language = language if language == "Instrumental" else ""
        backbone_prompt_text = compose_prompt_text(
            lyrics=lyrics,
            genre=genre,
            language=backbone_language,
            duration=duration,
            tags=tags,
            description=description,
        )
        return backbone_prompt_text, backbone_prompt_text

    if superres_text_mode == "same_as_backbone_no_description":
        backbone_language = language if language == "Instrumental" else ""
        backbone_prompt_text = compose_prompt_text(
            lyrics=lyrics,
            genre=genre,
            language=backbone_language,
            duration=duration,
            tags=tags,
            description=description,
        )
        superres_tags = "" if description.strip() else tags
        superres_prompt_text = compose_prompt_text(
            lyrics=lyrics,
            genre=genre,
            language=backbone_language,
            duration=duration,
            tags=superres_tags,
            description="",
        )
        return backbone_prompt_text, superres_prompt_text

    backbone_prompt_text = compose_prompt_text(
        lyrics=lyrics,
        genre=genre,
        language=language,
        duration=duration,
        tags=tags,
        description=description,
    )
    superres_prompt_text = compose_prompt_text(
        lyrics=lyrics,
        genre=genre,
        language=language,
        duration=duration,
        tags="",
        description="",
    )
    return backbone_prompt_text, superres_prompt_text


def parse_request_fields(additional_information: dict[str, Any] | None) -> dict[str, Any]:
    info = additional_information or {}
    return {
        "genre": _first(info, "genre", "Pop"),
        "language": _first(info, "language", "Chinese"),
        "tags": _first(info, "tags", ""),
        "description": _first(info, "description", ""),
        "lyrics": _first(info, "lyrics", ""),
        "duration": int(_first(info, "duration", "1") or "1"),
        "top_k_bb": int(_first(info, "top_k_bb", "50") or "50"),
        "top_k_sr": int(_first(info, "top_k_sr", "10") or "10"),
        "temperature": float(_first(info, "temperature", "1.0") or "1.0"),
        "superres_text_mode": _first(info, "superres_text_mode", "same_as_backbone"),
    }


def prepare_prompt_ids_from_request(
    additional_information: dict[str, Any] | None,
) -> tuple[list[int], list[int], dict[str, Any]]:
    fields = parse_request_fields(additional_information)
    backbone_text, superres_text = prepare_prompt_texts(
        genre=fields["genre"],
        language=fields["language"],
        tags=fields["tags"],
        description=fields["description"],
        duration=fields["duration"],
        lyrics=fields["lyrics"],
        superres_text_mode=fields["superres_text_mode"],
    )
    backbone_ids = tokenize_khala_text(backbone_text)
    if superres_text == backbone_text:
        superres_ids = backbone_ids
    else:
        superres_ids = tokenize_khala_text(superres_text)
    backbone_ids = clamp_prompt_ids(backbone_ids, BACKBONE_MAX_PROMPT_LEN, "Backbone")
    superres_ids = clamp_prompt_ids(superres_ids, SUPERRES_MAX_PROMPT_LEN, "Superres")
    return backbone_ids, superres_ids, fields
