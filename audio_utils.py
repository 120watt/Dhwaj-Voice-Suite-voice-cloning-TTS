"""Text normalization, long-text chunking, reference audio analysis, and FX helpers.

Kept independent of Gradio and inference engines so every helper is fast to unit-test.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np

MAX_TEXT_CHARS = 2000
MIN_REF_SECONDS = 1.0
MAX_REF_SECONDS = 60.0
MIN_PREPROCESSED_SAMPLES = 8000  # 0.5 s at 16 kHz

_SMART_TRANS = str.maketrans({
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": ", ",
    "\u2014": ", ",
    "\u2026": "...",
    "\u00a0": " ",
})

_CLAUSE_SPLIT_RE = re.compile(r"(?<=[,;:])\s+")
_PERCENT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%")
_MULTI_PUNCT_RE = re.compile(r"([!?.,])\1{2,}")
_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{2,}")

_SEGMENTER = None


def _get_segmenter():
    global _SEGMENTER
    if _SEGMENTER is None:
        try:
            import pysbd
            _SEGMENTER = pysbd.Segmenter(language="en", clean=False)
        except Exception:
            _SEGMENTER = False
    return _SEGMENTER


def normalize_text(text: str, preserve_paragraphs: bool = False) -> str:
    """Clean typography, smart quotes, dashes, percentages, and whitespace."""
    if not isinstance(text, str):
        raise ValueError("Text input must be a string.")
    text = text.translate(_SMART_TRANS)
    text = _PERCENT_RE.sub(r"\1 percent", text)
    text = _MULTI_PUNCT_RE.sub(r"\1", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if preserve_paragraphs:
        paragraphs = []
        for para in _MULTI_NEWLINE_RE.split(text):
            cleaned = _MULTI_SPACE_RE.sub(" ", para.replace("\n", " ")).strip()
            if cleaned:
                paragraphs.append(cleaned)
        return "\n\n".join(paragraphs)
    return _MULTI_SPACE_RE.sub(" ", text.replace("\n", " ")).strip()


def _split_long_sentence(sentence: str, max_chars: int) -> list[tuple[str, float]]:
    """Split an overly long sentence at clauses or word boundaries."""
    sentence = sentence.strip()
    if len(sentence) <= max_chars:
        return [(sentence, 0.26)]

    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(sentence) if c.strip()]
    parts: list[str] = []
    buf = ""
    for clause in clauses:
        if len(clause) > max_chars:
            if buf:
                parts.append(buf)
                buf = ""
            # Hard wrap at word boundaries
            words = clause.split()
            wbuf = ""
            for w in words:
                cand = f"{wbuf} {w}".strip()
                if wbuf and len(cand) > max_chars:
                    parts.append(wbuf)
                    wbuf = w
                else:
                    wbuf = cand
            if wbuf:
                parts.append(wbuf)
        else:
            cand = f"{buf} {clause}".strip()
            if buf and len(cand) > max_chars:
                parts.append(buf)
                buf = clause
            else:
                buf = cand
    if buf:
        parts.append(buf)

    out: list[tuple[str, float]] = []
    for idx, part in enumerate(parts):
        pause = 0.26 if idx == len(parts) - 1 else 0.13
        out.append((part, pause))
    return out


def split_text_chunks(text: str, max_chars: int = 200) -> list[tuple[str, float]]:
    """Split text into synthesis chunks paired with trailing pause seconds.

    Uses `pysbd` when available for accurate English sentence boundary detection
    (handling abbreviations like Dr., U.S., etc.) and preserves paragraph pauses.
    Short consecutive sentences are merged up to `max_chars` to keep prosody natural
    and reduce chunk-boundary overhead.
    """
    normalized = normalize_text(text, preserve_paragraphs=True)
    if not normalized:
        return []

    paragraphs = [p.strip() for p in _MULTI_NEWLINE_RE.split(normalized) if p.strip()]
    segmenter = _get_segmenter()
    all_chunks: list[tuple[str, float]] = []

    for p_idx, para in enumerate(paragraphs):
        if segmenter:
            sentences = [s.strip() for s in segmenter.segment(para) if s.strip()]
        else:
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", para) if s.strip()]
        if not sentences:
            continue

        # Merge short adjacent sentences up to max_chars for smoother prosody.
        merged: list[tuple[str, float]] = []
        buf = ""
        for sent in sentences:
            if len(sent) > max_chars:
                if buf:
                    merged.append((buf, 0.24))
                    buf = ""
                merged.extend(_split_long_sentence(sent, max_chars))
                continue
            cand = f"{buf} {sent}".strip() if buf else sent
            if buf and len(cand) > max_chars:
                merged.append((buf, 0.24))
                buf = sent
            else:
                buf = cand
        if buf:
            merged.append((buf, 0.24))

        # Upgrade final chunk of paragraph to a paragraph pause.
        if merged:
            last_text, _ = merged[-1]
            para_pause = 0.44 if p_idx < len(paragraphs) - 1 else 0.0
            merged[-1] = (last_text, para_pause)
            all_chunks.extend(merged)

    return all_chunks


def trim_silence_edges(wav: np.ndarray, sr: int, top_db: float = 35.0, pad_ms: float = 30.0) -> np.ndarray:
    """Trim leading/trailing silence conservatively while keeping small padding."""
    wav = np.asarray(wav, dtype=np.float32)
    if wav.size == 0:
        return wav
    peak = float(np.max(np.abs(wav)))
    if peak < 1e-5:
        return wav
    thresh = peak * (10.0 ** (-top_db / 20.0))
    win = max(1, int(sr * 0.01))
    if len(wav) <= win:
        return wav
    # Fast frame-peak envelope without importing librosa
    n_frames = len(wav) // win
    frames = np.abs(wav[:n_frames * win].reshape(n_frames, win))
    active = np.flatnonzero(np.max(frames, axis=1) >= thresh)
    if active.size == 0:
        return wav
    pad = int(sr * (pad_ms / 1000.0))
    start = max(0, int(active[0]) * win - pad)
    end = min(len(wav), (int(active[-1]) + 1) * win + pad)
    return wav[start:end]


def join_chunks_with_pauses(
    chunks_with_pauses: list[tuple[np.ndarray, float]],
    sr: int,
    fade_ms: float = 10.0,
) -> np.ndarray:
    """Concatenate audio chunks with micro-fades and natural silence pauses."""
    if not chunks_with_pauses:
        return np.zeros(0, dtype=np.float32)
    if len(chunks_with_pauses) == 1:
        return np.asarray(chunks_with_pauses[0][0], dtype=np.float32)

    fade_samples = max(1, int(sr * (fade_ms / 1000.0)))
    pieces: list[np.ndarray] = []
    for idx, (chunk, pause_s) in enumerate(chunks_with_pauses):
        c = np.asarray(chunk, dtype=np.float32).copy()
        if c.size == 0:
            continue
        f_len = min(fade_samples, c.size // 4)
        if f_len > 1:
            t = np.linspace(0.0, np.pi * 0.5, f_len, dtype=np.float32)
            c[:f_len] *= np.sin(t)
            c[-f_len:] *= np.cos(t)
        pieces.append(c)
        if pause_s > 0 and idx < len(chunks_with_pauses) - 1:
            pieces.append(np.zeros(int(sr * pause_s), dtype=np.float32))
    return np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)


def analyze_reference(samples: np.ndarray, sr: int) -> dict[str, Any]:
    """Compute basic quality metrics and warnings for a reference voice recording."""
    mono = np.asarray(samples, dtype=np.float32)
    if mono.ndim > 1:
        mono = mono.mean(axis=1)
    duration = float(len(mono) / max(1, sr))
    peak = float(np.max(np.abs(mono))) if mono.size else 0.0
    rms = float(np.sqrt(np.mean(mono ** 2))) if mono.size else 0.0
    rms_dbfs = float(20.0 * np.log10(max(1e-12, rms)))
    clipping_pct = float(np.mean(np.abs(mono) >= 0.99) * 100.0) if mono.size else 0.0
    dc_offset = float(np.mean(mono)) if mono.size else 0.0

    warnings: list[str] = []
    if duration < 3.0:
        warnings.append("Short reference (<3 s). A 5-15 s clear sample usually improves voice similarity.")
    if duration > 30.0:
        warnings.append("Long reference (>30 s). Using the clearest 5-20 s segment is typically best.")
    if clipping_pct > 0.5:
        warnings.append(f"Clipping detected ({clipping_pct:.1f}% of samples near full scale).")
    if rms_dbfs < -35.0:
        warnings.append(f"Quiet reference ({rms_dbfs:.1f} dBFS). Volume will be normalized automatically.")
    if sr < 16000:
        warnings.append(f"Low sample rate ({sr} Hz). 16 kHz or higher is recommended.")

    return {
        "duration_s": round(duration, 3),
        "sample_rate": int(sr),
        "peak": round(peak, 4),
        "rms_dbfs": round(rms_dbfs, 2),
        "clipping_pct": round(clipping_pct, 3),
        "dc_offset": round(dc_offset, 5),
        "warnings": warnings,
    }


def preprocess_reference(samples: np.ndarray, sr: int, cleanup: bool = True) -> np.ndarray:
    """Apply conservative reference audio cleanup without distorting speaker identity."""
    wav = np.asarray(samples, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if not cleanup or wav.size < max(64, int(sr * 0.1)):
        return wav

    # Remove DC offset
    wav = wav - float(np.mean(wav))
    # Gentle 60 Hz high-pass filter to reduce low-frequency hum/rumble
    if sr >= 8000:
        try:
            from scipy.signal import butter, sosfiltfilt
            sos = butter(2, 60.0 / (sr * 0.5), btype="highpass", output="sos")
            wav = sosfiltfilt(sos, wav).astype(np.float32)
        except Exception:
            pass
    # Prevent extreme peaks while preserving natural dynamics
    peak = float(np.max(np.abs(wav)))
    if peak > 0.98:
        wav = wav * (0.95 / peak)
    return wav


def apply_effects(
    audio: np.ndarray,
    sr: int,
    pitch: float = 0.0,
    speed: float = 1.0,
    volume_db: float = 0.0,
    normalize_peak: bool = True,
    fade_ms: float = 8.0,
) -> np.ndarray:
    """Apply pitch shift, time stretch, gain, peak safety limiter, and micro-fades."""
    wav = np.asarray(audio, dtype=np.float32)
    if wav.size == 0:
        return wav

    if pitch or speed != 1.0:
        import librosa
        if pitch:
            wav = librosa.effects.pitch_shift(wav, sr=sr, n_steps=float(pitch))
        if speed != 1.0:
            wav = librosa.effects.time_stretch(wav, rate=float(speed))
        wav = np.asarray(wav, dtype=np.float32)

    if volume_db:
        gain = float(10.0 ** (float(volume_db) / 20.0))
        wav = wav * gain

    peak = float(np.max(np.abs(wav))) if wav.size else 0.0
    if normalize_peak and peak > 0.0:
        # Target modest headroom (-0.45 dBFS) without aggressively boosting very quiet silence
        if peak > 0.95:
            wav = wav * (0.95 / peak)
    elif peak > 1.0:
        wav = wav / peak

    # Micro fade-in/out to eliminate clicks at start/end
    f_len = min(max(1, int(sr * (fade_ms / 1000.0))), wav.size // 4)
    if f_len > 1:
        t = np.linspace(0.0, np.pi * 0.5, f_len, dtype=np.float32)
        wav = wav.copy()
        wav[:f_len] *= np.sin(t)
        wav[-f_len:] *= np.cos(t)
    return wav
