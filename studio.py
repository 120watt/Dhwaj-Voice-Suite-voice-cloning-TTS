"""Dhwaj Voice Studio — Unified Local TTS & Zero-Shot Voice Cloning UI (Gradio 3.23)."""

import atexit
import html
import os
import shutil
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import gradio as gr
from gradio import processing_utils as _gr_proc_utils
from gradio import queueing as _gr_queueing
import httpx
import numpy as np
import soundfile as sf

# Patch Gradio 3.23 queue client timeout: httpx 0.28 defaults to 5.0s, which breaks
# cold TTS loading (~11-15s) and long local CPU voice cloning (~10-25s).
_orig_queue_start = _gr_queueing.Queue.start


async def _long_timeout_queue_start(self, *args, **kwargs):
    await _orig_queue_start(self, *args, **kwargs)
    if self.queue_client is not None:
        self.queue_client.timeout = httpx.Timeout(300.0)


_gr_queueing.Queue.start = _long_timeout_queue_start

# Patch Gradio 3.23 audio_from_file so WAV/FLAC/OGG uploads work without ffprobe/ffmpeg on PATH.
_orig_audio_from_file = _gr_proc_utils.audio_from_file


def _soundfile_aware_audio_from_file(filename, crop_min=0, crop_max=100):
    suffix = Path(filename).suffix.lower()
    if suffix in {".wav", ".flac", ".ogg", ".aiff", ".aif"}:
        data, sr = sf.read(filename, dtype="int16")
        if crop_min != 0 or crop_max != 100:
            start = int(len(data) * crop_min / 100.0)
            end = int(len(data) * crop_max / 100.0)
            data = data[start:end]
        return int(sr), data
    return _orig_audio_from_file(filename, crop_min=crop_min, crop_max=crop_max)


_gr_proc_utils.audio_from_file = _soundfile_aware_audio_from_file

import analytics
from audio_utils import MAX_TEXT_CHARS, analyze_reference, normalize_text
from engines import (
    DEFAULT,
    DEFAULT_VOCODER_BACKEND,
    GenerationCancelled,
    bf16_supported,
    clear_embedding_cache,
    clone_models,
    generate_with_meta,
    get_engine_status,
    get_speakers,
    warm_models,
)
from studio_ui import (
    STUDIO_CSS,
    STUDIO_INIT_JS,
    THEME_TOGGLE_JS,
    render_diagnostics_table_html,
    render_empty_player_html,
    render_header_html,
    render_kpi_strip_html,
    render_ref_quality_html,
    render_script_meta_html,
    render_status_html,
    render_waveform_player_html,
)
from voices import get_voice_choices, resolve_voice_name

MAX_HISTORY = 12
BACKEND_LABELS = {
    "Balanced (FP32 · Exact)": "fast_fp32",
    "Turbo (BF16 · Fastest)": "turbo_bf16",
    "Baseline (Legacy WaveRNN)": "baseline",
}
BACKEND_DISPLAY = {v: k for k, v in BACKEND_LABELS.items()}

SAMPLE_PROMPTS = {
    "Intro": "Hello, welcome to Dhwaj Voice Studio. Everything runs locally on your computer with zero cloud uploads.",
    "Narration": (
        "The studio unifies neural text-to-speech and zero-shot voice cloning inside one lightweight Python workspace. "
        "It optimizes WaveRNN synthesis on CPU, caches embeddings in memory, and visualizes spectrograms and speaker space in real time."
    ),
    "Numbers & Dates": (
        "Dr. Mehta paid $1,250.50 on January 3rd, 2026 — a 12.5% discount! Did the voice handle it cleanly?\n\n"
        "Yes, with natural pauses and clear pronunciation."
    ),
}

# Session-scoped temp folder; automatically cleaned up on exit and bounded by MAX_HISTORY.
SESSION_DIR = Path(tempfile.mkdtemp(prefix="dhwaj-studio-"))
_session_lock = threading.Lock()
_tracked_files: set[Path] = set()
_cancel_event = threading.Event()
_prev_figs: dict[str, Any] = {"voice": None, "pipe": None, "map": None}


def _cleanup_session_dir() -> None:
    try:
        shutil.rmtree(SESSION_DIR, ignore_errors=True)
    except Exception:
        pass


atexit.register(_cleanup_session_dir)


def _save_temp_wav(wav: np.ndarray, sr: int, filename: str) -> Path:
    path = SESSION_DIR / filename
    sf.write(path, np.asarray(wav, dtype=np.float32), int(sr), subtype="PCM_16")
    with _session_lock:
        _tracked_files.add(path)
    return path


def _safe_remove(path_str):
    if not path_str:
        return
    try:
        p = Path(path_str).resolve()
        if SESSION_DIR.resolve() in p.parents and p.is_file():
            p.unlink(missing_ok=True)
            with _session_lock:
                _tracked_files.discard(p)
    except Exception:
        pass


def _copy_ref_for_player(ref_path):
    """Read reference audio and store a lightweight PCM16 copy inside SESSION_DIR for A/B playback."""
    if not ref_path:
        return None, None, None
    try:
        data, sr = sf.read(ref_path, dtype="float32", always_2d=True)
        mono = data.mean(axis=1)
        out_name = f"ref-preview-{int(time.time() * 1000)}.wav"
        dest = _save_temp_wav(mono, int(sr), out_name)
        return str(dest), mono, int(sr)
    except Exception:
        return None, None, None


def _backend_key(label: str) -> str:
    return BACKEND_LABELS.get(label, DEFAULT_VOCODER_BACKEND)


def _badge_status_text() -> str:
    st = get_engine_status()
    loaded = []
    if st.get("tts_loaded"):
        loaded.append("TTS ready")
    if st.get("clone_loaded"):
        loaded.append("Clone ready")
    if st.get("warming"):
        return "Prewarming…"
    return " · ".join(loaded) if loaded else "Lazy load"


def _store_fig(slot: str, fig):
    old = _prev_figs.get(slot)
    if old is not None and old is not fig:
        analytics.close_figure(old)
    _prev_figs[slot] = fig
    return fig


def _on_script_or_mode_change(text: str, mode: str, backend_label: str):
    key = _backend_key(backend_label)
    m_key = "clone" if mode == "Voice Cloning" else "tts"
    eta = analytics.estimate_eta(m_key, text or "", vocoder_backend=key)
    return render_script_meta_html(text or "", mode, key, eta)


def _inspect_reference(ref_path):
    if not ref_path:
        return render_ref_quality_html(None)
    try:
        with sf.SoundFile(ref_path) as f:
            data = f.read(dtype="float32", always_2d=True)
            info = analyze_reference(data, int(f.samplerate))
        return render_ref_quality_html(info)
    except Exception as exc:
        return render_status_html(f"Could not read reference file: {exc}", "err")


def _update_speakers(voice_label):
    try:
        spks = get_speakers(voice_label)
    except Exception:
        spks = []
    if spks:
        return gr.update(choices=spks, value=spks[0], visible=True)
    return gr.update(choices=[], value=None, visible=False)


def _format_history_choices(history: list[dict[str, Any]]) -> list[str]:
    return [item["label"] for item in history]


def _render_from_item(item: dict[str, Any], theme: str, embed_points: list[dict[str, Any]]):
    gen_wav, gen_sr = sf.read(item["gen_path"], dtype="float32")
    ref_wav, ref_sr = None, None
    if item.get("ref_path") and Path(item["ref_path"]).is_file():
        ref_wav, ref_sr = sf.read(item["ref_path"], dtype="float32")

    voice_fig = _store_fig(
        "voice",
        analytics.render_voice_analytics_figure(
            gen_wav, int(gen_sr),
            ref_wav=ref_wav, ref_sr=int(ref_sr) if ref_sr else None,
            gen_embed=item.get("gen_embed"),
            ref_embed=item.get("ref_embed"),
            cosine=item.get("cosine"),
            theme=theme,
        ),
    )
    pipe_fig = _store_fig(
        "pipe",
        analytics.render_pipeline_chart(item["meta"].get("stages_s"), item["meta"].get("rtf"), theme=theme),
    )
    map_fig = _store_fig("map", analytics.render_embedding_map(embed_points, theme=theme))

    player_html = render_waveform_player_html(
        gen_path=item["gen_path"],
        gen_peaks=item["gen_peaks"],
        gen_label=item["gen_label"],
        download_name=item["download_name"],
        ref_path=item.get("ref_path"),
        ref_peaks=item.get("ref_peaks"),
        ref_label=item.get("ref_label", "Reference Audio"),
    )
    kpi_html = render_kpi_strip_html(
        latency_s=item["meta"]["latency_s"],
        audio_s=item["meta"]["audio_s"],
        rtf=item["meta"]["rtf"],
        cosine=item.get("cosine"),
        rms_dbfs=item["metrics"]["rms_dbfs"],
        backend=item["meta"].get("vocoder_backend", "Coqui HiFi-GAN v2"),
    )
    diag_html = render_diagnostics_table_html(item["metrics"], item["meta"])
    return player_html, kpi_html, voice_fig, pipe_fig, map_fig, diag_html, item["gen_path"]


def run_generate(
    text, mode, voice_label, speaker, ref_source, upload_path, mic_path,
    consent, backend_label, cleanup_ref, chunk_long, pitch, speed, volume_db,
    normalize_peak, history, embed_points, theme,
):
    history = list(history or [])
    embed_points = list(embed_points or [])
    _cancel_event.clear()

    is_clone = mode == "Voice Cloning"
    ref_input = None
    if is_clone:
        ref_input = upload_path if ref_source == "Upload File" else mic_path
        if not ref_input:
            msg = render_status_html("Add or record a reference voice sample before cloning.", "err")
            return (
                msg, gr.update(), gr.update(), gr.update(), gr.update(),
                gr.update(), gr.update(), gr.update(), history, gr.update(), embed_points,
                render_header_html(models_badge=_badge_status_text()),
            )
        if not consent:
            msg = render_status_html("Confirm you own this voice or have permission to clone it.", "warn")
            return (
                msg, gr.update(), gr.update(), gr.update(), gr.update(),
                gr.update(), gr.update(), gr.update(), history, gr.update(), embed_points,
                render_header_html(models_badge=_badge_status_text()),
            )

    backend_key = _backend_key(backend_label)
    try:
        sr, wav, meta = generate_with_meta(
            text=text,
            voice=voice_label,
            pitch=pitch,
            speed=speed,
            reference=ref_input if is_clone else None,
            consent=bool(consent),
            speaker=speaker if (not is_clone and speaker) else None,
            volume_db=volume_db,
            vocoder_backend=backend_key,
            chunk_long_text=bool(chunk_long),
            cleanup_reference=bool(cleanup_ref),
            normalize_peak=bool(normalize_peak),
            cancel_event=_cancel_event,
        )
    except GenerationCancelled:
        msg = render_status_html("Generation cancelled.", "warn")
        return (
            msg, gr.update(), gr.update(), gr.update(), gr.update(),
            gr.update(), gr.update(), gr.update(), history, gr.update(), embed_points,
            render_header_html(models_badge=_badge_status_text()),
        )
    except (ValueError, RuntimeError) as exc:
        msg = render_status_html(str(exc), "err")
        return (
            msg, gr.update(), gr.update(), gr.update(), gr.update(),
            gr.update(), gr.update(), gr.update(), history, gr.update(), embed_points,
            render_header_html(models_badge=_badge_status_text()),
        )
    except Exception as exc:
        msg = render_status_html(f"Unexpected error: {exc}", "err")
        return (
            msg, gr.update(), gr.update(), gr.update(), gr.update(),
            gr.update(), gr.update(), gr.update(), history, gr.update(), embed_points,
            render_header_html(models_badge=_badge_status_text()),
        )

    # Save generated WAV with meaningful filename inside SESSION_DIR
    detail = meta.get("vocoder_backend", "") if is_clone else resolve_voice_name(voice_label).split("(")[-1].split(")")[0]
    dl_name = analytics.format_download_filename("clone" if is_clone else "tts", detail, text, sr)
    gen_path = str(_save_temp_wav(wav, sr, dl_name))
    gen_peaks = analytics.build_waveform_peaks(wav)
    metrics = analytics.compute_audio_metrics(wav, sr)

    ref_copy_path, ref_wav, ref_sr = (None, None, None)
    ref_peaks, ref_emb, gen_emb, cosine = None, None, None, None
    if is_clone and ref_input:
        ref_copy_path, ref_wav, ref_sr = _copy_ref_for_player(ref_input)
        if ref_wav is not None and ref_sr is not None:
            ref_peaks = analytics.build_waveform_peaks(ref_wav)
            try:
                enc, _, _ = clone_models()
                ref_pre = enc.preprocess_wav(ref_wav, source_sr=ref_sr)
                gen_pre = enc.preprocess_wav(wav, source_sr=sr)
                if len(ref_pre) >= 8000:
                    ref_emb = enc.embed_utterance(ref_pre)
                if len(gen_pre) >= 8000:
                    gen_emb = enc.embed_utterance(gen_pre)
                if ref_emb is not None and gen_emb is not None:
                    cosine = float(np.dot(ref_emb, gen_emb) / (np.linalg.norm(ref_emb) * np.linalg.norm(gen_emb)))
                    # Deduplicate identical reference embeddings in session PCA map
                    if not any(
                        pt.get("kind") == "ref" and pt.get("embed") is not None
                        and float(np.dot(pt["embed"], ref_emb)) > 0.9999
                        for pt in embed_points
                    ):
                        embed_points.append({"kind": "ref", "label": f"Ref {sum(1 for x in embed_points if x['kind']=='ref')+1}", "embed": ref_emb})
                    gen_idx = sum(1 for x in embed_points if x["kind"] == "gen") + 1
                    embed_points.append({"kind": "gen", "label": f"Clone #{gen_idx}", "embed": gen_emb})
                    embed_points = embed_points[-24:]
            except Exception:
                pass

    short_txt = normalize_text(text)[:36]
    tag = "Clone" if is_clone else "TTS"
    label = f"{time.strftime('%H:%M:%S')} · {tag} · {meta['audio_s']:.1f}s · {short_txt}"
    item = {
        "label": label,
        "gen_path": gen_path,
        "gen_peaks": gen_peaks,
        "gen_label": f"{tag} · {detail}" if is_clone else f"TTS · {resolve_voice_name(voice_label)}",
        "download_name": dl_name,
        "ref_path": ref_copy_path,
        "ref_peaks": ref_peaks,
        "ref_label": f"Reference ({Path(ref_input).name})" if ref_input else "Reference",
        "ref_embed": ref_emb,
        "gen_embed": gen_emb,
        "cosine": cosine,
        "metrics": metrics,
        "meta": meta,
    }
    history.insert(0, item)
    # Enforce bounded session memory & temp-file cleanup
    while len(history) > MAX_HISTORY:
        evicted = history.pop()
        _safe_remove(evicted.get("gen_path"))
        _safe_remove(evicted.get("ref_path"))

    player_html, kpi_html, voice_fig, pipe_fig, map_fig, diag_html, dl_path = _render_from_item(
        item, theme, embed_points
    )
    warn_suffix = f" · Note: {' | '.join(meta['warnings'])}" if meta.get("warnings") else ""
    status_html = render_status_html(
        f"Generated {meta['audio_s']:.2f}s audio in {meta['latency_s']:.2f}s (RTF {meta['rtf']:.2f}×){warn_suffix}",
        "warn" if meta.get("warnings") else "ok",
    )
    choices = _format_history_choices(history)
    return (
        status_html,
        player_html,
        kpi_html,
        voice_fig,
        pipe_fig,
        map_fig,
        diag_html,
        dl_path,
        history,
        gr.update(choices=choices, value=choices[0]),
        embed_points,
        render_header_html(models_badge=_badge_status_text()),
    )


def run_preview(voice_label, speaker):
    _cancel_event.clear()
    try:
        sr, wav, meta = generate_with_meta(
            text="Hello! This is a quick voice preview from Dhwaj Voice Studio.",
            voice=voice_label,
            speaker=speaker or None,
            cancel_event=_cancel_event,
        )
        fname = analytics.format_download_filename("preview", resolve_voice_name(voice_label).split("(")[-1].split(")")[0], "voice preview", sr)
        path = str(_save_temp_wav(wav, sr, fname))
        return (
            gr.update(value=path, visible=True),
            render_status_html(f"Preview ready in {meta['latency_s']:.2f}s ({meta['audio_s']:.1f}s audio).", "ok"),
            render_header_html(models_badge=_badge_status_text()),
        )
    except Exception as exc:
        return (
            gr.update(visible=False),
            render_status_html(f"Preview failed: {exc}", "err"),
            render_header_html(models_badge=_badge_status_text()),
        )


def trigger_cancel():
    _cancel_event.set()
    return render_status_html("Cancellation requested — stopping after active kernel step.", "warn")


def run_prewarm(voice_label):
    try:
        timings = warm_models(target="tts", voice=voice_label, background=False)
        msg = f"Default TTS prewarmed in {timings['total_s']:.2f}s (load {timings['tts_load_s']:.2f}s, warmup {timings['tts_warmup_s']:.2f}s)."
        return render_status_html(msg, "ok"), render_header_html(models_badge=_badge_status_text())
    except Exception as exc:
        return render_status_html(f"Prewarm failed: {exc}", "err"), render_header_html(models_badge=_badge_status_text())


def select_history_item(label, history, embed_points, theme):
    if not label or not history:
        return (gr.update(),) * 8
    item = next((x for x in history if x["label"] == label), None)
    if not item or not Path(item["gen_path"]).is_file():
        return (gr.update(),) * 8
    player_html, kpi_html, voice_fig, pipe_fig, map_fig, diag_html, dl_path = _render_from_item(
        item, theme, embed_points
    )
    return (
        player_html, kpi_html, voice_fig, pipe_fig, map_fig, diag_html, dl_path,
        render_status_html(f"Loaded from session history: {label}", "info"),
    )


def delete_history_item(label, history):
    history = list(history or [])
    remaining = []
    for item in history:
        if item["label"] == label:
            _safe_remove(item.get("gen_path"))
            _safe_remove(item.get("ref_path"))
        else:
            remaining.append(item)
    choices = _format_history_choices(remaining)
    return remaining, gr.update(choices=choices, value=choices[0] if choices else None), render_status_html("Removed item and cleaned up temporary audio.", "ok")


def clear_all_history(history):
    for item in (history or []):
        _safe_remove(item.get("gen_path"))
        _safe_remove(item.get("ref_path"))
    return (
        [],
        [],
        gr.update(choices=[], value=None),
        render_empty_player_html(),
        "",
        None,
        analytics.render_pipeline_chart(None),
        analytics.render_embedding_map([]),
        render_diagnostics_table_html(None, None),
        None,
        render_status_html("Session history and temporary files cleared.", "ok"),
    )


def on_theme_change(new_theme, history, selected_label, embed_points):
    if not history:
        return (
            analytics.render_voice_analytics_figure(theme=new_theme),
            analytics.render_pipeline_chart(None, theme=new_theme),
            analytics.render_embedding_map(embed_points, theme=new_theme),
        )
    item = next((x for x in history if x["label"] == selected_label), history[0])
    if not Path(item["gen_path"]).is_file():
        return gr.update(), gr.update(), gr.update()
    _, _, voice_fig, pipe_fig, map_fig, _, _ = _render_from_item(item, new_theme, embed_points)
    return voice_fig, pipe_fig, map_fig


def reset_controls():
    choices = get_voice_choices(include_remote=True)
    default_choice = next((c for c in choices if c.startswith(DEFAULT)), choices[0])
    return (
        "",
        default_choice,
        0,
        1.0,
        0.0,
        True,
        True,
        True,
        "Balanced (FP32 · Exact)",
        render_script_meta_html("", "Text to speech", "fast_fp32", None),
        render_status_html("Controls reset.", "info"),
    )


def build() -> gr.Blocks:
    start_clone = os.getenv("DHWAJ_START_MODE", "").lower() == "cloning"
    start_mode = "Voice Cloning" if start_clone else "Text to speech"
    voice_choices = get_voice_choices(include_remote=True)
    default_voice = next((c for c in voice_choices if c.startswith(DEFAULT)), voice_choices[0])
    bf16_ok = bf16_supported()
    bf16_note = "BF16 fast path detected on this CPU." if bf16_ok else "BF16 unavailable on this CPU; Turbo automatically falls back to Balanced FP32."
    security_note = (
        f"Privacy & Security: Bound strictly to `127.0.0.1` (`share=False`). "
        f"Only session temp files inside `{SESSION_DIR.name}` are served. "
        f"Audio & embeddings stay in local memory/temp storage and are auto-deleted on eviction or exit. "
        f"Note: locked `gradio=={gr.__version__}` has known advisories if exposed publicly — keep localhost-only until upgrading."
    )

    with gr.Blocks(title="Dhwaj Voice Studio", css=STUDIO_CSS) as studio:
        history_state = gr.State([])
        embed_state = gr.State([])
        theme_state = gr.State("dark")
        init_marker = gr.Textbox(value="", visible=False)

        with gr.Row(elem_classes=["dw-topbar"]):
            with gr.Column(scale=7, min_width=320):
                header_html = gr.HTML(render_header_html())
            with gr.Column(scale=1, min_width=120):
                prewarm_btn = gr.Button("Prewarm TTS", variant="secondary")
            with gr.Column(scale=1, min_width=110):
                theme_btn = gr.Button("Light / Dark", variant="secondary")

        status_html = gr.HTML(render_status_html("Ready. Select a mode, enter your script, and generate speech locally."))

        with gr.Row():
            # ── Left Workspace: Input & Controls ──────────────────────────
            with gr.Column(scale=5, elem_classes=["dw-card"]):
                mode = gr.Radio(
                    ["Text to speech", "Voice Cloning"],
                    value=start_mode,
                    label="Studio Mode",
                )
                text = gr.Textbox(
                    label="Script",
                    lines=5,
                    placeholder="Type English text to synthesize (supports punctuation, numbers, and multi-paragraph scripts)…",
                    elem_id="dw-script-box",
                )
                script_meta = gr.HTML(render_script_meta_html("", start_mode, "fast_fp32", None))

                with gr.Row(elem_classes=["dw-chip-row"]):
                    chip_intro = gr.Button("Sample: Intro", variant="secondary")
                    chip_narr = gr.Button("Sample: Narration", variant="secondary")
                    chip_num = gr.Button("Sample: Numbers & Dates", variant="secondary")

                # TTS panel
                with gr.Column(visible=not start_clone, elem_classes=["dw-panel-tight"]) as tts_panel:
                    voice = gr.Dropdown(voice_choices, value=default_voice, label="Voice Model (cached first)")
                    speaker = gr.Dropdown([], value=None, visible=False, label="Speaker (multi-speaker model)")
                    with gr.Row():
                        preview_btn = gr.Button("Preview Voice (~3s)", variant="secondary")
                    preview_audio = gr.Audio(label="Voice Preview", interactive=False, visible=False)

                # Cloning panel
                with gr.Column(visible=start_clone, elem_classes=["dw-panel-tight"]) as clone_panel:
                    ref_source = gr.Radio(
                        ["Upload File", "Record Mic"],
                        value="Upload File",
                        label="Reference Source",
                    )
                    upload = gr.Audio(source="upload", type="filepath", label="Upload Reference Audio (1–60s)")
                    mic = gr.Audio(source="microphone", type="filepath", visible=False, label="Record Reference Sample (1–60s)")
                    ref_quality = gr.HTML(render_ref_quality_html(None))
                    backend_radio = gr.Radio(
                        ["Balanced (FP32 · Exact)", "Turbo (BF16 · Fastest)"],
                        value="Balanced (FP32 · Exact)",
                        label="Cloning Speed Mode",
                    )
                    consent = gr.Checkbox(
                        value=False,
                        label="I own this voice or have explicit permission to clone it locally.",
                    )

                with gr.Accordion("Audio Controls", open=True):
                    with gr.Row():
                        pitch = gr.Slider(-6, 6, value=0, step=1, label="Pitch (semitones)")
                        speed = gr.Slider(0.5, 2.0, value=1.0, step=0.05, label="Speed (×)")
                    with gr.Row():
                        volume_db = gr.Slider(-12, 6, value=0, step=1, label="Volume (dB)")
                        normalize_peak = gr.Checkbox(value=True, label="Headroom limiter (-0.45 dBFS)")

                with gr.Accordion("Advanced Settings & Diagnostics", open=False):
                    adv_backend = gr.Radio(
                        list(BACKEND_LABELS.keys()),
                        value="Balanced (FP32 · Exact)",
                        label="Vocoder Backend (includes Baseline Legacy)",
                    )
                    with gr.Row():
                        cleanup_ref = gr.Checkbox(value=True, label="Reference cleanup (DC + 60 Hz HPF)")
                        chunk_long = gr.Checkbox(value=True, label="Auto-chunk long scripts")
                    gr.Markdown(f"*{bf16_note}*\n\n{security_note}")
                    with gr.Row():
                        clear_emb_btn = gr.Button("Clear Embedding Cache", variant="secondary")
                        diag_status_btn = gr.Button("Refresh Engine Status", variant="secondary")
                    engine_json = gr.JSON(label="Runtime Diagnostics", value=get_engine_status())

                with gr.Row():
                    gen_btn = gr.Button("Generate Speech", variant="primary", elem_id="dw-generate-btn")
                    cancel_btn = gr.Button("Cancel", variant="stop", elem_id="dw-cancel-btn")
                    reset_btn = gr.Button("Reset", variant="secondary")

                gr.HTML(
                    '<div class="dw-shortcuts">'
                    '<span><span class="dw-kbd">Ctrl</span>+<span class="dw-kbd">Enter</span> Generate</span>'
                    '<span><span class="dw-kbd">Space</span> Play / Pause</span>'
                    '<span><span class="dw-kbd">Esc</span> Cancel</span>'
                    '</div>'
                )

            # ── Right Workspace: Player, Analytics & History ──────────────
            with gr.Column(scale=7, elem_classes=["dw-card"]):
                player_html = gr.HTML(render_empty_player_html())
                kpi_html = gr.HTML("")

                with gr.Tabs():
                    with gr.TabItem("Spectrogram & Embedding"):
                        voice_plot = gr.Plot(value=analytics.render_voice_analytics_figure(theme="dark"), show_label=False)
                    with gr.TabItem("Pipeline & Speaker Map"):
                        with gr.Row():
                            pipe_plot = gr.Plot(value=analytics.render_pipeline_chart(None, theme="dark"), show_label=False)
                            map_plot = gr.Plot(value=analytics.render_embedding_map([], theme="dark"), show_label=False)
                    with gr.TabItem("Audio Diagnostics"):
                        diag_html = gr.HTML(render_diagnostics_table_html(None, None))
                        download_file = gr.File(label="Download WAV (fallback)")

                with gr.Accordion(f"Session History (memory/temp only · max {MAX_HISTORY})", open=True):
                    history_dd = gr.Dropdown([], value=None, label="Saved items in this session")
                    with gr.Row():
                        hist_load_btn = gr.Button("Replay Selected", variant="secondary")
                        hist_del_btn = gr.Button("Delete Selected", variant="secondary")
                        hist_clear_btn = gr.Button("Clear All History", variant="secondary")

        # ── Event Wiring ──────────────────────────────────────────────────
        def toggle_mode(val):
            is_tts = val == "Text to speech"
            hint = "Text-to-speech mode ready." if is_tts else "Voice cloning mode ready. Add a clear 5–15s reference sample and confirm consent."
            return gr.update(visible=is_tts), gr.update(visible=not is_tts), render_status_html(hint, "info")

        mode.change(toggle_mode, mode, [tts_panel, clone_panel, status_html], queue=False)
        ref_source.change(
            lambda v: (gr.update(visible=v == "Upload File"), gr.update(visible=v == "Record Mic")),
            ref_source,
            [upload, mic],
            queue=False,
        )

        # Keep quick speed mode and advanced backend selector synchronized.
        backend_radio.change(lambda v: v, backend_radio, adv_backend, queue=False)
        adv_backend.change(
            lambda v: v if v != "Baseline (Legacy WaveRNN)" else gr.update(),
            adv_backend,
            backend_radio,
            queue=False,
        )

        for trigger in (text, mode, adv_backend):
            trigger.change(_on_script_or_mode_change, [text, mode, adv_backend], script_meta, queue=False)

        chip_intro.click(lambda: SAMPLE_PROMPTS["Intro"], None, text, queue=False)
        chip_narr.click(lambda: SAMPLE_PROMPTS["Narration"], None, text, queue=False)
        chip_num.click(lambda: SAMPLE_PROMPTS["Numbers & Dates"], None, text, queue=False)

        upload.change(_inspect_reference, upload, ref_quality)
        mic.change(_inspect_reference, mic, ref_quality)
        voice.change(_update_speakers, voice, speaker)

        gen_event = gen_btn.click(
            run_generate,
            inputs=[
                text, mode, voice, speaker, ref_source, upload, mic,
                consent, adv_backend, cleanup_ref, chunk_long, pitch, speed, volume_db,
                normalize_peak, history_state, embed_state, theme_state,
            ],
            outputs=[
                status_html, player_html, kpi_html, voice_plot, pipe_plot, map_plot,
                diag_html, download_file, history_state, history_dd, embed_state, header_html,
            ],
        )

        preview_event = preview_btn.click(
            run_preview,
            inputs=[voice, speaker],
            outputs=[preview_audio, status_html, header_html],
        )

        cancel_btn.click(
            trigger_cancel,
            inputs=None,
            outputs=[status_html],
            cancels=[gen_event, preview_event],
            queue=False,
        )

        prewarm_btn.click(run_prewarm, inputs=[voice], outputs=[status_html, header_html])
        clear_emb_btn.click(
            lambda: (clear_embedding_cache(), get_engine_status(), render_status_html("In-memory embedding cache cleared.", "ok"))[1:],
            inputs=None,
            outputs=[engine_json, status_html],
        )
        diag_status_btn.click(get_engine_status, inputs=None, outputs=[engine_json])

        hist_load_btn.click(
            select_history_item,
            inputs=[history_dd, history_state, embed_state, theme_state],
            outputs=[player_html, kpi_html, voice_plot, pipe_plot, map_plot, diag_html, download_file, status_html],
        )
        hist_del_btn.click(
            delete_history_item,
            inputs=[history_dd, history_state],
            outputs=[history_state, history_dd, status_html],
        )
        hist_clear_btn.click(
            clear_all_history,
            inputs=[history_state],
            outputs=[
                history_state, embed_state, history_dd, player_html, kpi_html,
                voice_plot, pipe_plot, map_plot, diag_html, download_file, status_html,
            ],
        )

        reset_btn.click(
            reset_controls,
            inputs=None,
            outputs=[
                text, voice, pitch, speed, volume_db, normalize_peak,
                cleanup_ref, chunk_long, adv_backend, script_meta, status_html,
            ],
        )

        theme_btn.click(
            fn=lambda t: t,
            inputs=[theme_state],
            outputs=[theme_state],
            _js=THEME_TOGGLE_JS,
            queue=False,
        ).then(
            on_theme_change,
            inputs=[theme_state, history_state, history_dd, embed_state],
            outputs=[voice_plot, pipe_plot, map_plot],
            queue=False,
        )

        # Initialize offline interactive waveform JS & keyboard shortcuts once on page load.
        # Uses dummy inputs/outputs to avoid Gradio 3.23 Blocks.svelte:214 undefined.forEach error.
        studio.load(fn=lambda: "", inputs=[], outputs=[init_marker], _js=STUDIO_INIT_JS, queue=False)

    return studio


if __name__ == "__main__":
    import torch
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    app = build()
    app.queue(concurrency_count=1, max_size=8)
    port = int(os.getenv("DHWAJ_PORT", "7860"))
    app.launch(
        server_name="127.0.0.1",
        server_port=port,
        share=False,
        file_directories=[str(SESSION_DIR)],
        show_error=True,
    )
