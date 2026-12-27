"""Unified inference engine API for Dhwaj Voice Studio (TTS + zero-shot cloning)."""

from __future__ import annotations

import hashlib
import os
import sys
import threading
import time
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from audio_utils import (
    MAX_REF_SECONDS,
    MAX_TEXT_CHARS,
    MIN_PREPROCESSED_SAMPLES,
    MIN_REF_SECONDS,
    analyze_reference,
    apply_effects,
    join_chunks_with_pauses,
    normalize_text,
    preprocess_reference,
    split_text_chunks,
    trim_silence_edges,
)
from voices import (
    VALIDATED_DEFAULT,
    get_voice_catalog,
    is_voice_cached,
    resolve_voice_name,
    tts_models,
)

BASE = Path(__file__).resolve().parent
CLONE_SRC = str(BASE / "Dhwaj Voice Cloning")
if CLONE_SRC not in sys.path:
    sys.path.insert(0, CLONE_SRC)

DEFAULT = VALIDATED_DEFAULT
DEFAULT_VOCODER_BACKEND = "fast_fp32"
VOCODER_BACKENDS = ("fast_fp32", "turbo_bf16", "baseline")
REQUIRED_CHECKPOINTS = ("encoder.pt", "synthesizer.pt", "vocoder.pt")


class GenerationCancelled(RuntimeError):
    """Raised when a user cooperatively cancels an in-flight generation."""


_BF16_OK: bool | None = None


def bf16_supported() -> bool:
    """Return True when PyTorch CPU BF16 + oneDNN fast path is available."""
    global _BF16_OK
    if _BF16_OK is not None:
        return _BF16_OK
    try:
        import torch
        if not torch.backends.mkldnn.is_available():
            _BF16_OK = False
            return False
        a = torch.randn(4, 4, dtype=torch.bfloat16)
        b = torch.randn(4, 4, dtype=torch.bfloat16)
        _ = torch.matmul(a, b)
        _BF16_OK = True
    except Exception:
        _BF16_OK = False
    return _BF16_OK


def resolve_models_dir() -> Path:
    """Resolve cloning checkpoint directory portably."""
    env_dir = os.getenv("DHWAJ_MODELS")
    if env_dir:
        return Path(env_dir)
    portable = BASE / "models" / "default"
    if portable.is_dir():
        return portable
    return BASE / "Dhwaj Voice Cloning" / "saved_models" / "default"


MODELS = resolve_models_dir()

lock = threading.Lock()
_embed_cache_lock = threading.Lock()
_EMBED_CACHE: OrderedDict[tuple[str, bool], np.ndarray] = OrderedDict()
_EMBED_CACHE_MAX = 8
_embed_hits = 0
_embed_misses = 0

_status_lock = threading.Lock()
_engine_status: dict[str, Any] = {
    "tts_loaded": None,
    "clone_loaded": False,
    "warming": False,
    "last_error": None,
    "last_warm_s": None,
}


def _set_status(**kwargs: Any) -> None:
    with _status_lock:
        _engine_status.update(kwargs)


def get_engine_status() -> dict[str, Any]:
    """Return a snapshot of loaded engine state and cache metrics."""
    with _status_lock:
        status = dict(_engine_status)
    status["tts_cache"] = speech_model.cache_info()._asdict()
    status["clone_cache"] = clone_models.cache_info()._asdict()
    with _embed_cache_lock:
        status["embedding_cache"] = {
            "hits": _embed_hits,
            "misses": _embed_misses,
            "maxsize": _EMBED_CACHE_MAX,
            "currsize": len(_EMBED_CACHE),
        }
    return status


def clear_embedding_cache() -> None:
    """Clear in-memory reference speaker embeddings (no data is persisted to disk)."""
    global _embed_hits, _embed_misses
    with _embed_cache_lock:
        _EMBED_CACHE.clear()
        _embed_hits = 0
        _embed_misses = 0


def check_clone_checkpoints(models_dir: Path | None = None) -> list[str]:
    """Return a list of missing checkpoint filenames in the configured models directory."""
    target = Path(models_dir) if models_dir is not None else resolve_models_dir()
    missing = [name for name in REQUIRED_CHECKPOINTS if not (target / name).is_file()]
    return missing


def _validate_numeric_controls(pitch: float, speed: float, volume_db: float) -> tuple[float, float, float]:
    try:
        p = float(pitch)
        s = float(speed)
        v = float(volume_db)
    except (TypeError, ValueError) as exc:
        raise ValueError("Pitch, speed, and volume must be numbers.") from exc
    if not np.isfinite(p) or not (-6.0 <= p <= 6.0):
        raise ValueError("Pitch must be between -6 and +6 semitones.")
    if not np.isfinite(s) or not (0.5 <= s <= 2.0):
        raise ValueError("Speed must be between 0.5x and 2.0x.")
    if not np.isfinite(v) or not (-12.0 <= v <= 6.0):
        raise ValueError("Volume adjustment must be between -12 and +6 dB.")
    return p, s, v


def _validate_text(text: str) -> str:
    if not isinstance(text, str):
        raise ValueError("Enter text to generate speech.")
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("Enter text to generate speech.")
    if len(cleaned) > MAX_TEXT_CHARS:
        raise ValueError(f"Text is too long ({len(cleaned)} characters). Maximum is {MAX_TEXT_CHARS}.")
    return cleaned


@lru_cache(maxsize=1)
def speech_model(name: str):
    """Lazily load and cache one Coqui TTS voice model."""
    canonical = resolve_voice_name(name)
    model_id = tts_models[canonical]
    cached = is_voice_cached(model_id)
    try:
        from TTS.api import TTS
        model = TTS(model_name=model_id)
    except Exception as exc:
        if not cached:
            raise ValueError(
                f"Could not load '{canonical}'. It is not cached locally and downloading failed: {exc}"
            ) from exc
        raise RuntimeError(f"Failed to load local TTS model '{canonical}': {exc}") from exc
    _set_status(tts_loaded=canonical, last_error=None)
    return model


def get_speakers(voice: str) -> list[str]:
    """Return supported speaker names if the selected model is currently loaded and multispeaker."""
    canonical = resolve_voice_name(voice)
    if speech_model.cache_info().currsize == 0:
        return []
    with _status_lock:
        loaded = _engine_status.get("tts_loaded")
    if loaded != canonical:
        return []
    model = speech_model(canonical)
    if getattr(model, "is_multi_speaker", False) and getattr(model, "speakers", None):
        return list(model.speakers)
    return []


@lru_cache(maxsize=1)
def clone_models():
    """Lazily load and cache the SV2TTS encoder, synthesizer, and WaveRNN vocoder."""
    models_dir = resolve_models_dir()
    missing = check_clone_checkpoints(models_dir)
    if missing:
        raise ValueError(
            f"Missing voice cloning checkpoints in '{models_dir}': {', '.join(missing)}."
        )
    from encoder import inference as encoder
    from synthesizer.inference import Synthesizer
    from vocoder import inference as vocoder

    encoder.load_model(models_dir / "encoder.pt")
    synth = Synthesizer(models_dir / "synthesizer.pt")
    synth.load()
    vocoder.load_model(models_dir / "vocoder.pt")
    _set_status(clone_loaded=True, last_error=None)
    return encoder, synth, vocoder


def warm_models(target: str = "tts", voice: str = DEFAULT, background: bool = False) -> dict[str, Any]:
    """Preload selected models with timing breakdown. Safe to run in a background thread."""
    def _do_warm() -> dict[str, Any]:
        _set_status(warming=True, last_error=None)
        timings: dict[str, float] = {}
        t_all = time.perf_counter()
        try:
            import torch
            with lock, torch.backends.mkldnn.flags(enabled=False):
                if target in ("tts", "both"):
                    t0 = time.perf_counter()
                    model = speech_model(voice)
                    timings["tts_load_s"] = round(time.perf_counter() - t0, 3)
                    t0 = time.perf_counter()
                    with torch.inference_mode():
                        opts = {"speaker": model.speakers[0]} if getattr(model, "is_multi_speaker", False) and model.speakers else {}
                        _ = model.tts(text="Ready.", **opts)
                    timings["tts_warmup_s"] = round(time.perf_counter() - t0, 3)
                if target in ("clone", "both"):
                    t0 = time.perf_counter()
                    _, _, voc = clone_models()
                    timings["clone_load_s"] = round(time.perf_counter() - t0, 3)
                    t0 = time.perf_counter()
                    from vocoder.fast_wavernn import _get_runner
                    _get_runner(voc._model, DEFAULT_VOCODER_BACKEND)
                    timings["clone_jit_compile_s"] = round(time.perf_counter() - t0, 3)
            total = round(time.perf_counter() - t_all, 3)
            timings["total_s"] = total
            _set_status(warming=False, last_warm_s=total, last_error=None)
            return timings
        except Exception as exc:
            _set_status(warming=False, last_error=str(exc))
            raise

    if background:
        t = threading.Thread(target=_do_warm, name="dhwaj-prewarm", daemon=True)
        t.start()
        return {"started": True, "target": target}
    return _do_warm()


def _load_and_embed_reference(
    reference: str | os.PathLike[str],
    encoder: Any,
    cleanup_reference: bool = True,
) -> tuple[np.ndarray, dict[str, Any], bool, float, float]:
    """Read, validate, optionally clean, and embed a reference recording (with LRU cache)."""
    global _embed_hits, _embed_misses
    import soundfile as sf

    ref_path = Path(reference)
    if not ref_path.is_file():
        raise ValueError("Reference audio file was not found.")
    try:
        raw_bytes = ref_path.read_bytes()
    except OSError as exc:
        raise ValueError(f"Could not read reference audio file: {exc}") from exc
    if not raw_bytes:
        raise ValueError("Reference audio file is empty.")

    digest = hashlib.sha256(raw_bytes).hexdigest()
    cache_key = (digest, bool(cleanup_reference))

    t_pre = time.perf_counter()
    try:
        with sf.SoundFile(ref_path) as f:
            if f.samplerate <= 0:
                raise ValueError("Reference audio has an invalid sample rate.")
            duration = len(f) / f.samplerate
            if not (MIN_REF_SECONDS <= duration <= MAX_REF_SECONDS):
                raise ValueError(
                    f"Choose a recording between {int(MIN_REF_SECONDS)} and {int(MAX_REF_SECONDS)} seconds."
                )
            samples = f.read(dtype="float32", always_2d=True).mean(axis=1)
            rate = int(f.samplerate)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Unsupported or unreadable audio file: {exc}") from exc

    if not np.isfinite(samples).all() or np.max(np.abs(samples)) < 0.001:
        raise ValueError("Use a clear recording with audible speech.")

    info = analyze_reference(samples, rate)

    with _embed_cache_lock:
        cached_emb = _EMBED_CACHE.get(cache_key)
        if cached_emb is not None:
            _EMBED_CACHE.move_to_end(cache_key)
            _embed_hits += 1
            return cached_emb, info, True, time.perf_counter() - t_pre, 0.0

    cleaned = preprocess_reference(samples, rate, cleanup=cleanup_reference)
    speech = encoder.preprocess_wav(cleaned, source_sr=rate)
    if len(speech) < MIN_PREPROCESSED_SAMPLES:
        raise ValueError("Not enough speech detected. Try a longer, clearer recording.")
    pre_s = time.perf_counter() - t_pre

    t_enc = time.perf_counter()
    embedding = encoder.embed_utterance(speech)
    enc_s = time.perf_counter() - t_enc

    with _embed_cache_lock:
        _EMBED_CACHE[cache_key] = embedding
        _EMBED_CACHE.move_to_end(cache_key)
        while len(_EMBED_CACHE) > _EMBED_CACHE_MAX:
            _EMBED_CACHE.popitem(last=False)
        _embed_misses += 1

    return embedding, info, False, pre_s, enc_s


def _vocode(vocoder_mod: Any, mel: np.ndarray, backend: str) -> np.ndarray:
    if backend == "baseline":
        return np.asarray(
            vocoder_mod.infer_waveform(mel, progress_callback=lambda *args: None),
            dtype=np.float32,
        )
    from vocoder.fast_wavernn import infer_waveform_fast
    return infer_waveform_fast(vocoder_mod._model, mel, backend=backend)


def clone(
    text: str,
    reference: str | os.PathLike[str],
    vocoder_backend: str = DEFAULT_VOCODER_BACKEND,
    chunk_long_text: bool = True,
    cleanup_reference: bool = True,
) -> tuple[int, np.ndarray]:
    """Generate zero-shot cloned speech (backward-compatible return tuple)."""
    rate, wav, _ = _clone_internal(
        text,
        reference,
        vocoder_backend=vocoder_backend,
        chunk_long_text=chunk_long_text,
        cleanup_reference=cleanup_reference,
    )
    return rate, wav


def _clone_internal(
    text: str,
    reference: str | os.PathLike[str],
    vocoder_backend: str = DEFAULT_VOCODER_BACKEND,
    chunk_long_text: bool = True,
    cleanup_reference: bool = True,
    cancel_event: threading.Event | None = None,
) -> tuple[int, np.ndarray, dict[str, Any]]:
    if vocoder_backend not in VOCODER_BACKENDS:
        raise ValueError(f"Unknown vocoder backend {vocoder_backend!r}. Choose from {VOCODER_BACKENDS}.")

    extra_warnings: list[str] = []
    effective_backend = vocoder_backend
    if effective_backend == "turbo_bf16" and not bf16_supported():
        effective_backend = "fast_fp32"
        extra_warnings.append("Turbo BF16 is not supported on this CPU/runtime; fell back to Balanced FP32.")

    if cancel_event and cancel_event.is_set():
        raise GenerationCancelled("Generation cancelled.")

    encoder, synth, vocoder = clone_models()
    embedding, ref_info, emb_hit, pre_s, enc_s = _load_and_embed_reference(
        reference, encoder, cleanup_reference=cleanup_reference
    )

    normalized = normalize_text(text, preserve_paragraphs=True)
    if chunk_long_text and (len(normalized) > 280 or "\n\n" in normalized):
        chunks = split_text_chunks(normalized, max_chars=300)
    else:
        chunks = [(normalize_text(normalized, preserve_paragraphs=False), 0.0)]

    if not chunks:
        raise ValueError("Enter text to generate speech.")

    t_syn_total = 0.0
    t_voc_total = 0.0
    rendered_chunks: list[tuple[np.ndarray, float]] = []

    for chunk_text, pause_s in chunks:
        if cancel_event and cancel_event.is_set():
            raise GenerationCancelled("Generation cancelled.")
        t0 = time.perf_counter()
        mel = synth.synthesize_spectrograms([chunk_text], [embedding])[0]
        t_syn_total += time.perf_counter() - t0
        if mel.ndim != 2 or mel.shape[1] < 2:
            continue

        if cancel_event and cancel_event.is_set():
            raise GenerationCancelled("Generation cancelled.")
        t0 = time.perf_counter()
        wav_chunk = _vocode(vocoder, mel, effective_backend)
        t_voc_total += time.perf_counter() - t0

        if len(chunks) > 1:
            wav_chunk = trim_silence_edges(wav_chunk, synth.sample_rate, top_db=35.0, pad_ms=35.0)
        if wav_chunk.size:
            rendered_chunks.append((wav_chunk, pause_s))

    audio = join_chunks_with_pauses(rendered_chunks, synth.sample_rate, fade_ms=10.0)
    meta = {
        "vocoder_backend": effective_backend,
        "chunks": len(chunks),
        "reference_info": ref_info,
        "warnings": list(ref_info.get("warnings", [])) + extra_warnings,
        "embedding_cache_hit": emb_hit,
        "stages_s": {
            "reference_preprocessing": round(pre_s, 4),
            "speaker_encoder": round(enc_s, 4),
            "synthesizer": round(t_syn_total, 4),
            "vocoder": round(t_voc_total, 4),
        },
    }
    return int(synth.sample_rate), audio, meta


def generate_with_meta(
    text: str,
    voice: str = DEFAULT,
    pitch: float = 0,
    speed: float = 1,
    reference: str | os.PathLike[str] | None = None,
    consent: bool = False,
    speaker: str | None = None,
    volume_db: float = 0,
    vocoder_backend: str = DEFAULT_VOCODER_BACKEND,
    chunk_long_text: bool = True,
    cleanup_reference: bool = True,
    normalize_peak: bool = True,
    cancel_event: threading.Event | None = None,
) -> tuple[int, np.ndarray, dict[str, Any]]:
    """Generate speech and return (sample_rate, float32_audio, metadata)."""
    cleaned_text = _validate_text(text)
    pitch_v, speed_v, vol_v = _validate_numeric_controls(pitch, speed, volume_db)
    if reference is not None and not consent:
        raise ValueError("Confirm you have permission to use this voice.")

    if reference is None:
        canonical_voice = resolve_voice_name(voice)
    else:
        canonical_voice = None
        if vocoder_backend not in VOCODER_BACKENDS:
            raise ValueError(f"Unknown vocoder backend {vocoder_backend!r}. Choose from {VOCODER_BACKENDS}.")

    import torch

    t_start = time.perf_counter()
    with lock:
        if cancel_event and cancel_event.is_set():
            raise GenerationCancelled("Generation cancelled.")
        if reference is None:
            # Disabling oneDNN/MKLDNN ONLY for Coqui TTS fixes an unbounded per-shape
            # primitive cache RSS leak in HiFi-GAN and speeds up CPU TTS by ~2.2x.
            # Cloning (especially BF16 WaveRNN) keeps oneDNN enabled for AVX-512 BF16 speed.
            with torch.backends.mkldnn.flags(enabled=False):
                before_hits = speech_model.cache_info().hits
                model = speech_model(canonical_voice)
                model_hit = speech_model.cache_info().hits > before_hits

                options: dict[str, Any] = {}
                chosen_speaker = None
                if getattr(model, "is_multi_speaker", False) and getattr(model, "speakers", None):
                    if speaker and speaker in model.speakers:
                        chosen_speaker = speaker
                    elif speaker:
                        raise ValueError(f"Speaker {speaker!r} is not available for '{canonical_voice}'.")
                    else:
                        chosen_speaker = model.speakers[0]
                    options["speaker"] = chosen_speaker

                if cancel_event and cancel_event.is_set():
                    raise GenerationCancelled("Generation cancelled.")
                t_inf = time.perf_counter()
                norm_text = normalize_text(cleaned_text, preserve_paragraphs=False)
                with torch.inference_mode():
                    audio = model.tts(text=norm_text, **options)
                inf_s = time.perf_counter() - t_inf
                rate = int(model.synthesizer.output_sample_rate)
                meta: dict[str, Any] = {
                    "mode": "tts",
                    "model": canonical_voice,
                    "speaker": chosen_speaker,
                    "chunks": 1,
                    "model_cache_hit": model_hit,
                    "warnings": [],
                    "stages_s": {"tts_synthesis": round(inf_s, 4)},
                }
        else:
            before_hits = clone_models.cache_info().hits
            rate, audio, clone_meta = _clone_internal(
                cleaned_text,
                reference,
                vocoder_backend=vocoder_backend,
                chunk_long_text=chunk_long_text,
                cleanup_reference=cleanup_reference,
                cancel_event=cancel_event,
            )
            meta = {
                "mode": "clone",
                "model": "SV2TTS + WaveRNN",
                "model_cache_hit": clone_models.cache_info().hits > before_hits,
                **clone_meta,
            }

        if cancel_event and cancel_event.is_set():
            raise GenerationCancelled("Generation cancelled.")

        t_fx = time.perf_counter()
        audio = apply_effects(
            audio,
            sr=rate,
            pitch=pitch_v,
            speed=speed_v,
            volume_db=vol_v,
            normalize_peak=normalize_peak,
        )
        fx_s = time.perf_counter() - t_fx
        meta["stages_s"]["effects"] = round(fx_s, 4)

    if not audio.size or not np.isfinite(audio).all() or np.max(np.abs(audio)) < 0.0001:
        raise ValueError("No usable speech was generated.")

    total_s = time.perf_counter() - t_start
    duration_s = float(len(audio) / rate)
    meta["latency_s"] = round(total_s, 4)
    meta["audio_s"] = round(duration_s, 4)
    meta["rtf"] = round(total_s / max(1e-6, duration_s), 4)
    return int(rate), np.asarray(audio, dtype=np.float32), meta


def generate(
    text: str,
    voice: str = DEFAULT,
    pitch: float = 0,
    speed: float = 1,
    reference: str | os.PathLike[str] | None = None,
    consent: bool = False,
    speaker: str | None = None,
    volume_db: float = 0,
    vocoder_backend: str = DEFAULT_VOCODER_BACKEND,
    chunk_long_text: bool = True,
    cleanup_reference: bool = True,
) -> tuple[int, np.ndarray]:
    """Generate speech and return (sample_rate, float32_ndarray)."""
    rate, audio, _ = generate_with_meta(
        text=text,
        voice=voice,
        pitch=pitch,
        speed=speed,
        reference=reference,
        consent=consent,
        speaker=speaker,
        volume_db=volume_db,
        vocoder_backend=vocoder_backend,
        chunk_long_text=chunk_long_text,
        cleanup_reference=cleanup_reference,
    )
    return rate, audio
