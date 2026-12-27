"""Curated Coqui TTS voice catalog with local cache inspection."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

tts_models: dict[str, str] = {
    "English (EK1) - Tacotron2": "tts_models/en/ek1/tacotron2",
    "English (LJSpeech) - Tacotron2 DDC": "tts_models/en/ljspeech/tacotron2-DDC",
    "English (LJSpeech) - Tacotron2 DDC (Phoneme)": "tts_models/en/ljspeech/tacotron2-DDC_ph",
    "English (LJSpeech) - Glow-TTS": "tts_models/en/ljspeech/glow-tts",
    "English (LJSpeech) - Speedy-Speech": "tts_models/en/ljspeech/speedy-speech",
    "English (LJSpeech) - Tacotron2 DCA": "tts_models/en/ljspeech/tacotron2-DCA",
    "English (LJSpeech) - VITS": "tts_models/en/ljspeech/vits",
    "English (LJSpeech) - VITS (Neon)": "tts_models/en/ljspeech/vits--neon",
    "English (LJSpeech) - FastPitch": "tts_models/en/ljspeech/fast_pitch",
    "English (LJSpeech) - Overflow": "tts_models/en/ljspeech/overflow",
    "English (LJSpeech) - Neural HMM": "tts_models/en/ljspeech/neural_hmm",
    "English (VCTK) - VITS": "tts_models/en/vctk/vits",
    "English (VCTK) - FastPitch": "tts_models/en/vctk/fast_pitch",
    "English (Sam) - Tacotron DDC": "tts_models/en/sam/tacotron-DDC",
    "English (Blizzard 2013) - Capacitron T2 C50": "tts_models/en/blizzard2013/capacitron-t2-c50",
    "English (Blizzard 2013) - Capacitron T2 C150 V2": "tts_models/en/blizzard2013/capacitron-t2-c150_v2",
    "English (Multi-Dataset) - Tortoise V2": "tts_models/en/multi-dataset/tortoise-v2",
}

MULTI_SPEAKER_HINT = {
    "tts_models/en/vctk/vits",
    "tts_models/en/vctk/fast_pitch",
    "tts_models/en/multi-dataset/tortoise-v2",
}

VALIDATED_DEFAULT = "English (LJSpeech) - Tacotron2 DDC"
CACHED_SUFFIX = " [cached]"
REMOTE_SUFFIX = " [download required]"


def get_tts_cache_dir() -> Path:
    """Resolve Coqui TTS cache directory matching TTS_HOME / platform defaults."""
    env_home = os.getenv("TTS_HOME")
    if env_home:
        return Path(env_home) / "tts"
    local_app = os.getenv("LOCALAPPDATA")
    if local_app:
        return Path(local_app) / "tts"
    return Path.home() / ".local" / "share" / "tts"


def is_voice_cached(model_id: str) -> bool:
    """Return True if a model's checkpoint directory and weights exist locally."""
    cache_dir = get_tts_cache_dir() / model_id.replace("/", "--")
    if not cache_dir.is_dir():
        return False
    return any(
        p.is_file() and p.suffix.lower() in {".pth", ".pt", ".safetensors"}
        for p in cache_dir.iterdir()
    )


def resolve_voice_name(label: str) -> str:
    """Strip cache status suffixes and validate a friendly voice label."""
    if label in tts_models:
        return label
    for suffix in (CACHED_SUFFIX, REMOTE_SUFFIX):
        if label.endswith(suffix):
            stripped = label[: -len(suffix)]
            if stripped in tts_models:
                return stripped
    raise ValueError(f"Unknown voice model: {label!r}.")


def get_voice_catalog() -> list[dict[str, Any]]:
    """Return structured metadata for every configured voice."""
    items: list[dict[str, Any]] = []
    for name, model_id in tts_models.items():
        cached = is_voice_cached(model_id)
        items.append({
            "name": name,
            "model_id": model_id,
            "language": "English",
            "cached": cached,
            "multi_speaker_expected": model_id in MULTI_SPEAKER_HINT,
            "validated": name == VALIDATED_DEFAULT,
            "status": "Ready (local cache)" if cached else "Not downloaded yet (one-time download required)",
        })
    return items


def get_voice_choices(include_remote: bool = True) -> list[str]:
    """Return UI labels with cached models sorted first."""
    cached_labels: list[str] = []
    remote_labels: list[str] = []
    for name, model_id in tts_models.items():
        if is_voice_cached(model_id):
            cached_labels.append(f"{name}{CACHED_SUFFIX}")
        elif include_remote:
            remote_labels.append(f"{name}{REMOTE_SUFFIX}")
    return cached_labels + remote_labels
