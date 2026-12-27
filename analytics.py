"""Voice analytics, CorentinJ-inspired plots, ETA estimator, and filename helpers.

Kept decoupled from Gradio so every function is testable headlessly.
"""

from __future__ import annotations

import json
import re
import statistics
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from audio_utils import normalize_text

BASE = Path(__file__).resolve().parent
BENCH_DIR = BASE / "benchmarks"

# Dark and light studio plot palettes matching studio_ui.py CSS tokens.
PALETTES = {
    "dark": {
        "bg": "#11151d",
        "panel": "#171c26",
        "fg": "#eef2f8",
        "muted": "#8e99ad",
        "grid": "#262f3f",
        "accent": "#6c8cff",
        "accent2": "#22d3ee",
        "accent3": "#a78bfa",
        "warn": "#f59e0b",
        "ok": "#10b981",
        "wave_ref": "#22d3ee",
        "wave_gen": "#7c94ff",
    },
    "light": {
        "bg": "#f7f9fc",
        "panel": "#ffffff",
        "fg": "#111827",
        "muted": "#5c667a",
        "grid": "#dde3ee",
        "accent": "#3b5bdb",
        "accent2": "#0891b2",
        "accent3": "#7c3aed",
        "warn": "#d97706",
        "ok": "#059669",
        "wave_ref": "#0891b2",
        "wave_gen": "#3b5bdb",
    },
}


def compute_audio_metrics(wav: np.ndarray, sr: int) -> dict[str, Any]:
    """Compute acoustic diagnostics for generated or reference audio."""
    y = np.asarray(wav, dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if y.size == 0 or sr <= 0:
        return {
            "duration_s": 0.0,
            "sample_rate": int(sr),
            "rms_dbfs": -120.0,
            "peak_amplitude": 0.0,
            "clipping_pct": 0.0,
            "noise_floor_dbfs": -120.0,
            "dynamic_range_db": 0.0,
            "spectral_centroid_hz": 0.0,
            "hf_energy_pct": 0.0,
            "silence_pct": 100.0,
        }

    duration = float(len(y) / sr)
    peak = float(np.max(np.abs(y)))
    rms = float(np.sqrt(np.mean(y ** 2)))
    rms_dbfs = float(20.0 * np.log10(max(1e-12, rms)))
    clipping_pct = float(np.mean(np.abs(y) >= 0.99) * 100.0)

    win = max(1, int(0.02 * sr))
    n_frames = len(y) // win
    if n_frames >= 1:
        frames = y[:n_frames * win].reshape(n_frames, win)
        f_rms_db = np.maximum(-90.0, 20.0 * np.log10(np.maximum(1e-12, np.sqrt(np.mean(frames ** 2, axis=1)))))
        floor_db = float(np.percentile(f_rms_db, 10))
        loud_db = float(np.percentile(f_rms_db, 90))
        dyn_range = max(0.0, loud_db - floor_db)
        silence_pct = float(np.mean(f_rms_db < -45.0) * 100.0)
    else:
        floor_db = rms_dbfs
        dyn_range = 0.0
        silence_pct = 0.0

    # Lightweight spectral metrics using numpy rFFT (no librosa cold import penalty).
    max_samples = min(len(y), sr * 15)
    seg = y[:max_samples]
    n_fft = 1024
    if len(seg) < n_fft:
        seg = np.pad(seg, (0, n_fft - len(seg)))
    window = np.hanning(n_fft).astype(np.float32)
    step = n_fft // 2
    n_stft = max(1, (len(seg) - n_fft) // step + 1)
    # Cap frames to keep diagnostic rendering <20 ms
    stride = max(1, n_stft // 64)
    specs = []
    for idx in range(0, n_stft, stride):
        chunk = seg[idx * step : idx * step + n_fft] * window
        specs.append(np.abs(np.fft.rfft(chunk)) ** 2)
    power = np.mean(specs, axis=0)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    total_e = float(np.sum(power)) + 1e-12
    centroid = float(np.sum(freqs * power) / total_e)
    hf_pct = float(np.sum(power[freqs > 4000.0]) / total_e * 100.0)

    return {
        "duration_s": round(duration, 3),
        "sample_rate": int(sr),
        "rms_dbfs": round(rms_dbfs, 2),
        "peak_amplitude": round(peak, 4),
        "clipping_pct": round(clipping_pct, 3),
        "noise_floor_dbfs": round(floor_db, 2),
        "dynamic_range_db": round(dyn_range, 2),
        "spectral_centroid_hz": round(centroid, 1),
        "hf_energy_pct": round(hf_pct, 2),
        "silence_pct": round(silence_pct, 1),
    }


def build_waveform_peaks(wav: np.ndarray, n_bins: int = 220) -> list[float]:
    """Downsample waveform to normalized peak envelope values in [0, 1]."""
    y = np.asarray(wav, dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if y.size == 0:
        return [0.0] * n_bins
    abs_y = np.abs(y)
    edges = np.linspace(0, len(abs_y), n_bins + 1, dtype=int)
    peaks = []
    for i in range(n_bins):
        lo, hi = int(edges[i]), int(edges[i + 1])
        if hi <= lo:
            peaks.append(float(abs_y[min(lo, len(abs_y) - 1)]))
        else:
            peaks.append(float(np.max(abs_y[lo:hi])))
    max_p = max(peaks) if peaks else 1.0
    if max_p > 1e-6:
        peaks = [round(p / max_p, 3) for p in peaks]
    return peaks


def _compute_log_mel(wav: np.ndarray, sr: int, n_mels: int = 80) -> np.ndarray:
    """Compute a fast log-mel spectrogram for visualization."""
    import librosa
    y = np.asarray(wav, dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if y.size < 512:
        y = np.pad(y, (0, 512 - y.size))
    n_fft = 1024 if sr >= 22050 else 800
    hop = 256 if sr >= 22050 else 200
    S = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=n_fft, hop_length=hop, n_mels=n_mels, fmin=50, fmax=min(8000, sr // 2)
    )
    return librosa.power_to_db(S, ref=np.max)


def _style_ax(ax, p: dict[str, str], title: str = ""):
    ax.set_facecolor(p["panel"])
    ax.tick_params(colors=p["muted"], labelsize=8)
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_color(p["grid"])
    if title:
        ax.set_title(title, color=p["fg"], fontsize=9.5, fontweight="bold", pad=6)


def _plot_embedding_tile(ax, embed: np.ndarray | None, title: str, p: dict[str, str]):
    _style_ax(ax, p, title)
    if embed is None:
        ax.text(0.5, 0.5, "N/A", ha="center", va="center", color=p["muted"], fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        return
    arr = np.asarray(embed, dtype=np.float32).flatten()
    side = int(np.sqrt(arr.size))
    if side * side == arr.size:
        grid = arr.reshape(side, side)
    else:
        rows = max(1, side)
        cols = int(np.ceil(arr.size / rows))
        padded = np.zeros(rows * cols, dtype=np.float32)
        padded[: arr.size] = arr
        grid = padded.reshape(rows, cols)
    vmax = max(0.05, float(np.max(grid)))
    im = ax.imshow(grid, cmap="viridis", vmin=0.0, vmax=vmax, aspect="equal", interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    cb = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.ax.tick_params(labelsize=6.5, colors=p["muted"])


def _plot_waveform_tile(ax, wav: np.ndarray, sr: int, color: str, title: str, p: dict[str, str]):
    _style_ax(ax, p, title)
    y = np.asarray(wav, dtype=np.float32)
    if y.size == 0:
        ax.text(0.5, 0.5, "No audio", ha="center", va="center", color=p["muted"], fontsize=9)
        return
    # Downsample for fast rendering (<10 ms)
    stride = max(1, len(y) // 1800)
    ys = y[::stride]
    ts = np.linspace(0.0, len(y) / sr, len(ys))
    ax.plot(ts, ys, color=color, linewidth=0.75, alpha=0.92)
    ax.axhline(0.0, color=p["grid"], linewidth=0.6)
    ax.set_xlim(0.0, max(0.05, len(y) / sr))
    ax.set_ylim(-1.05, 1.05)
    ax.set_xlabel("Time (s)", color=p["muted"], fontsize=7.5)
    ax.set_ylabel("Amp", color=p["muted"], fontsize=7.5)


def _plot_mel_tile(ax, wav: np.ndarray, sr: int, title: str, p: dict[str, str]):
    _style_ax(ax, p, title)
    mel_db = _compute_log_mel(wav, sr)
    dur = max(0.05, len(wav) / sr)
    ax.imshow(
        mel_db,
        origin="lower",
        aspect="auto",
        cmap="plasma",
        interpolation="nearest",
        extent=[0.0, dur, 0, mel_db.shape[0]],
    )
    ax.set_xlabel("Time (s)", color=p["muted"], fontsize=7.5)
    ax.set_ylabel("Mel bin", color=p["muted"], fontsize=7.5)


def render_voice_analytics_figure(
    gen_wav: np.ndarray | None = None,
    gen_sr: int | None = None,
    ref_wav: np.ndarray | None = None,
    ref_sr: int | None = None,
    gen_embed: np.ndarray | None = None,
    ref_embed: np.ndarray | None = None,
    cosine: float | None = None,
    theme: str = "dark",
):
    """Render CorentinJ-inspired embedding heatmap, mel spectrogram, and waveform figure."""
    p = PALETTES["light" if theme == "light" else "dark"]
    if gen_wav is None or gen_sr is None:
        fig, ax = plt.subplots(figsize=(10.2, 2.8), facecolor=p["bg"])
        _style_ax(ax, p, "Spectrogram & Speaker Embedding Analytics")
        ax.text(
            0.5, 0.5,
            "Generate TTS or Voice Clone audio to inspect mel spectrograms, waveforms, and 16×16 speaker embeddings.",
            ha="center", va="center", color=p["muted"], fontsize=9.2,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        fig.subplots_adjust(left=0.04, right=0.98, top=0.84, bottom=0.14)
        return fig
    if ref_wav is not None and ref_sr is not None:
        fig, axes = plt.subplots(
            2, 3,
            figsize=(10.6, 4.9),
            facecolor=p["bg"],
            gridspec_kw={"width_ratios": [1.05, 2.35, 1.8]},
        )
        _plot_embedding_tile(axes[0, 0], ref_embed, "Reference Embedding (16×16)", p)
        _plot_mel_tile(axes[0, 1], ref_wav, ref_sr, f"Reference Mel Spectrogram ({ref_sr/1000:.1f} kHz)", p)
        _plot_waveform_tile(axes[0, 2], ref_wav, ref_sr, p["wave_ref"], "Reference Waveform", p)

        gen_title = "Gen Embedding (16×16)"
        if cosine is not None and np.isfinite(cosine):
            gen_title += f"\ncos {cosine:.3f}"
        _plot_embedding_tile(axes[1, 0], gen_embed, gen_title, p)
        _plot_mel_tile(axes[1, 1], gen_wav, gen_sr, f"Generated Mel Spectrogram ({gen_sr/1000:.1f} kHz)", p)
        _plot_waveform_tile(axes[1, 2], gen_wav, gen_sr, p["wave_gen"], "Generated Waveform", p)

        subtitle = "SV2TTS conditioning encoder view (cosine is a diagnostic metric, not accuracy %)"
        fig.suptitle(subtitle, color=p["muted"], fontsize=8.3, y=0.985)
        fig.subplots_adjust(left=0.075, right=0.975, top=0.88, bottom=0.10, wspace=0.30, hspace=0.52)
    else:
        fig, axes = plt.subplots(
            1, 2,
            figsize=(10.2, 2.95),
            facecolor=p["bg"],
            gridspec_kw={"width_ratios": [1.6, 1.2]},
        )
        _plot_mel_tile(axes[0], gen_wav, gen_sr, f"Generated Mel Spectrogram ({gen_sr/1000:.1f} kHz)", p)
        _plot_waveform_tile(axes[1], gen_wav, gen_sr, p["wave_gen"], "Generated Waveform", p)
        fig.subplots_adjust(left=0.065, right=0.98, top=0.86, bottom=0.18, wspace=0.24)
    return fig


def render_pipeline_chart(stages_s: dict[str, float] | None, rtf: float | None = None, theme: str = "dark"):
    """Render horizontal bar chart of actual inference stage latencies."""
    p = PALETTES["light" if theme == "light" else "dark"]
    fig, ax = plt.subplots(figsize=(5.4, 3.0), facecolor=p["bg"])
    _style_ax(ax, p, "Inference Stage Latency")
    if not stages_s:
        ax.text(0.5, 0.5, "Run generation to inspect stage timings.", ha="center", va="center", color=p["muted"], fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        return fig

    pretty = {
        "reference_preprocessing": "Ref Preprocess",
        "speaker_encoder": "Speaker Encoder",
        "synthesizer": "Tacotron Synth",
        "vocoder": "WaveRNN Vocoder",
        "tts_synthesis": "Coqui TTS",
        "effects": "FX / Limiter",
    }
    items = [(pretty.get(k, k.replace("_", " ").title()), float(v)) for k, v in stages_s.items()]
    labels = [k for k, _ in items][::-1]
    values = [v for _, v in items][::-1]
    total = sum(values) or 1e-9
    colors = [p["accent"], p["accent2"], p["accent3"], p["ok"], p["warn"]][: len(values)]
    bars = ax.barh(labels, values, color=colors, height=0.58, edgecolor="none")
    ax.set_xlim(0, max(0.05, max(values) * 1.28))
    ax.set_xlabel("Seconds", color=p["muted"], fontsize=8)
    ax.grid(axis="x", color=p["grid"], linestyle="--", alpha=0.6)
    ax.set_axisbelow(True)
    for bar, val in zip(bars, values):
        pct = val / total * 100.0
        ax.text(val + max(values) * 0.02, bar.get_y() + bar.get_height() / 2, f"{val:.3f}s ({pct:.0f}%)",
                va="center", ha="left", color=p["fg"], fontsize=7.6)
    if rtf is not None:
        ax.set_title(f"Inference Stage Latency · RTF {rtf:.2f}×", color=p["fg"], fontsize=9.5, fontweight="bold", pad=6)
    fig.subplots_adjust(left=0.28, right=0.96, top=0.84, bottom=0.18)
    return fig


def render_embedding_map(points: list[dict[str, Any]] | None, theme: str = "dark"):
    """Render a real 2D PCA projection of session speaker embeddings."""
    p = PALETTES["light" if theme == "light" else "dark"]
    fig, ax = plt.subplots(figsize=(5.4, 3.0), facecolor=p["bg"])
    _style_ax(ax, p, "Speaker Space Map (PCA · Session)")
    valid = [pt for pt in (points or []) if pt.get("embed") is not None]
    if len(valid) < 3:
        ax.text(
            0.5, 0.5,
            f"Need ≥3 session embeddings for PCA\n(currently {len(valid)} captured — clone twice to plot).",
            ha="center", va="center", color=p["muted"], fontsize=8.8, linespacing=1.45,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        fig.subplots_adjust(left=0.1, right=0.95, top=0.84, bottom=0.16)
        return fig

    from sklearn.decomposition import PCA
    mat = np.stack([np.asarray(pt["embed"], dtype=np.float32).flatten() for pt in valid])
    pca = PCA(n_components=2)
    xy = pca.fit_transform(mat)
    var = pca.explained_variance_ratio_ * 100.0

    for idx, pt in enumerate(valid):
        kind = pt.get("kind", "gen")
        color = p["wave_ref"] if kind == "ref" else p["wave_gen"]
        marker = "D" if kind == "ref" else "o"
        size = 95 if kind == "ref" else 65
        ax.scatter(xy[idx, 0], xy[idx, 1], c=color, marker=marker, s=size, alpha=0.9, edgecolors=p["bg"], linewidths=1.0)
        lbl = pt.get("label", f"#{idx + 1}")
        ax.annotate(lbl[:14], (xy[idx, 0], xy[idx, 1]), xytext=(5, 4), textcoords="offset points", color=p["fg"], fontsize=7.0)

    ax.grid(color=p["grid"], linestyle="--", alpha=0.5)
    ax.margins(x=0.22, y=0.22)
    ax.set_xlabel(f"PC1 ({var[0]:.1f}% var)", color=p["muted"], fontsize=7.6)
    ax.set_ylabel(f"PC2 ({var[1]:.1f}% var)", color=p["muted"], fontsize=7.6)
    fig.subplots_adjust(left=0.15, right=0.95, top=0.84, bottom=0.18)
    return fig


def close_figure(fig) -> None:
    if fig is not None:
        plt.close(fig)


_ETA_CACHE: dict[tuple[str, str], list[tuple[int, float]]] | None = None


def _load_historical_points() -> dict[tuple[str, str], list[tuple[int, float]]]:
    """Load real warm latency observations from local benchmark JSON files."""
    global _ETA_CACHE
    if _ETA_CACHE is not None:
        return _ETA_CACHE

    buckets: dict[tuple[str, str], list[tuple[int, float]]] = {}
    mapping = [
        ("phase4-fast-fp32", "fast_fp32"),
        ("phase4-turbo-bf16", "turbo_bf16"),
        ("cpu-baseline", "baseline"),
    ]
    for folder, backend in mapping:
        fp = BENCH_DIR / folder / "metrics.json"
        if not fp.is_file():
            continue
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            continue
        runs = data.get("runs", [])
        # Group warm unmodified runs by (mode, words) and take median latency.
        grouped: dict[tuple[str, int], list[float]] = {}
        for r in runs:
            if r.get("cold") or r.get("pitch", 0) or r.get("speed", 1) != 1:
                continue
            mode = str(r.get("mode", ""))
            words = int(r.get("words", 0))
            lat = float(r.get("latency_s", 0.0))
            if mode and words > 0 and lat > 0:
                grouped.setdefault((mode, words), []).append(lat)
        for (mode, words), lats in grouped.items():
            key = (mode, backend if mode == "clone" else "tts")
            buckets.setdefault(key, []).append((words, float(statistics.median(lats))))

    for k in buckets:
        buckets[k].sort(key=lambda pair: pair[0])
    _ETA_CACHE = buckets
    return buckets


def estimate_eta(mode: str, text: str, vocoder_backend: str = "fast_fp32") -> float | None:
    """Estimate warm generation time (seconds) from historical benchmark medians."""
    cleaned = normalize_text(text or "")
    words = len(cleaned.split())
    if words == 0:
        return None
    buckets = _load_historical_points()
    key = (mode, vocoder_backend if mode == "clone" else "tts")
    pts = buckets.get(key)
    if not pts:
        return None
    if len(pts) == 1:
        w0, t0 = pts[0]
        return round(max(0.5, t0 * (words / max(1, w0))), 1)

    xs = np.array([w for w, _ in pts], dtype=np.float64)
    ys = np.array([t for _, t in pts], dtype=np.float64)
    if words <= xs[0]:
        slope = ys[0] / max(1.0, xs[0])
        return round(max(0.5, slope * words), 1)
    if words >= xs[-1]:
        slope = (ys[-1] - ys[0]) / max(1.0, xs[-1] - xs[0])
        return round(max(0.5, ys[-1] + slope * (words - xs[-1])), 1)
    return round(float(np.interp(words, xs, ys)), 1)


def format_download_filename(mode: str, detail: str, text: str, sample_rate: int) -> str:
    """Create a descriptive, Windows-safe WAV filename."""
    slug_src = normalize_text(text or "output").lower()
    slug_words = re.findall(r"[a-z0-9]+", slug_src)[:4]
    slug = "-".join(slug_words) or "speech"
    tag = re.sub(r"[^a-z0-9]+", "-", (detail or "default").lower()).strip("-")[:20]
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"dhwaj-{mode}-{tag}-{slug}-{sample_rate // 1000}khz-{stamp}.wav"
