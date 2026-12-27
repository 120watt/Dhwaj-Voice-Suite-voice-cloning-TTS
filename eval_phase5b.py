"""Phase 5B Independent Evaluation Suite for Dhwaj Voice Studio.

Evaluates:
1. Independent Speaker Verification using microsoft/wavlm-base-plus-sv (X-Vector),
   alongside the SV2TTS conditioning encoder cosine (clearly distinguished).
2. Offline ASR & Word Error Rate (WER) using openai/whisper-base.en (via transformers).
3. Multi-reference & condition matrix (real fixture + distinct synthetic LJSpeech voice
   + mild noisy/quiet variant + short 2.5s crop).
4. Acoustic/spectral diagnostics (RMS, floor, centroid, HF>4kHz, flatness, clipping).
5. Matched multi-trial latency stats (median, mean, p95) & RSS plateau.
6. Local blind A/B/C listening pack (WAVs stay gitignored/local only).

Requires zero extra pip installs beyond studio.lock.txt. Eval models cache in HF_HOME.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import statistics
import time
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import psutil
import soundfile as sf
import torch

import analytics
import engines

EVAL_SV_MODEL = "microsoft/wavlm-base-plus-sv"
EVAL_ASR_MODEL = "openai/whisper-base.en"

SCRIPTS = {
    "short": "Hello, welcome to our local artificial intelligence voice studio.",
    "medium": (
        "The project combines speech synthesis and voice cloning in a single application. "
        "It processes the reference recording locally, generates new speech, and allows users "
        "to adjust the pitch and playback speed."
    ),
    "long": (
        "Today we are testing the performance of an artificial intelligence voice studio. "
        "The system converts written text into spoken audio and can also create speech using "
        "a reference recording. Instead of running each model in a separate application, we "
        "use a shared Python environment. The models stay available in memory between requests, "
        "which helps us avoid repeated loading. We will evaluate the time required to generate "
        "the audio and check whether the output is clear and complete."
    ),
    "numeric": (
        "Doctor Mehta paid one thousand two hundred fifty dollars on January third, twenty twenty six. "
        "That was a twelve point five percent discount, and everything worked cleanly."
    ),
}

_PUNCT_RE = re.compile(r"[^a-z0-9\s]+")
_SPACE_RE = re.compile(r"\s+")


def normalize_for_wer(text: str) -> list[str]:
    t = text.lower().replace("-", " ")
    t = _PUNCT_RE.sub(" ", t)
    t = _SPACE_RE.sub(" ", t).strip()
    return t.split() if t else []


def compute_wer(reference: str, hypothesis: str) -> dict[str, Any]:
    ref = normalize_for_wer(reference)
    hyp = normalize_for_wer(hypothesis)
    if not ref:
        return {"wer": 0.0, "ref_words": 0, "hyp_words": len(hyp), "edits": len(hyp), "word_ratio": 1.0}
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        ri = ref[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ri == hyp[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    edits = dp[n][m]
    return {
        "wer": round(edits / n, 4),
        "ref_words": n,
        "hyp_words": m,
        "edits": edits,
        "word_ratio": round(m / n, 3),
    }


def spectral_flatness(wav: np.ndarray, sr: int) -> float:
    y = np.asarray(wav, dtype=np.float32)
    if y.size < 512:
        return 0.0
    S = np.abs(librosa.stft(y, n_fft=1024, hop_length=256))
    return round(float(np.mean(librosa.feature.spectral_flatness(S=S + 1e-12))), 5)


def p95(values: list[float]) -> float:
    if not values:
        return 0.0
    return float(np.percentile(values, 95))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--bench-repeats", type=int, default=5)
    parser.add_argument("--skip-hf", action="store_true", help="Skip downloading/running WavLM/Whisper.")
    args = parser.parse_args()

    out = args.output
    audio_dir = out / "audio"
    blind_dir = out / "listening-pack"
    audio_dir.mkdir(parents=True, exist_ok=True)
    blind_dir.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    proc = psutil.Process()

    def rss_mib() -> float:
        return proc.memory_info().rss / (1024 ** 2)

    report: dict[str, Any] = {
        "eval_models": {
            "speaker_verification": EVAL_SV_MODEL if not args.skip_hf else None,
            "asr_wer": EVAL_ASR_MODEL if not args.skip_hf else None,
            "note": (
                "Only 1 real human reference sample (sample3.wav) existed locally; "
                "a distinct synthetic LJSpeech voice plus controlled noisy/short variants "
                "were added locally to test cross-timbre and degraded-reference behavior."
            ),
        },
        "threads": args.threads,
        "references": [],
        "quality_runs": [],
        "bench_summary": [],
        "blind_pack_created": False,
        "rss_mib": {"start": round(rss_mib(), 1)},
    }

    # ── 1. Prepare multi-reference local fixture matrix ──────────────────
    print("=== 1. Preparing reference matrix ===", flush=True)
    ref_raw, ref_sr = sf.read(args.reference, dtype="float32", always_2d=True)
    ref_mono = ref_raw.mean(axis=1)

    ref_entries: list[tuple[str, str, Path]] = [
        ("sample3_real", "Real human reference (4.82s, 24 kHz)", args.reference),
    ]

    # Short 2.5s crop of sample3
    short_p = audio_dir / "ref_sample3_short.wav"
    sf.write(short_p, ref_mono[: int(2.5 * ref_sr)], ref_sr, subtype="PCM_16")
    ref_entries.append(("sample3_short_2p5s", "Short 2.5s crop of sample3", short_p))

    # Distinct synthetic voice from cached Coqui LJSpeech TTS
    torch.manual_seed(101)
    np.random.seed(101)
    lj_sr, lj_wav, _ = engines.generate_with_meta(
        "This clean reference sample provides a distinct speaker timbre for cross-voice evaluation."
    )
    lj_p = audio_dir / "ref_ljspeech_clean.wav"
    sf.write(lj_p, lj_wav, lj_sr, subtype="PCM_16")
    ref_entries.append(("ljspeech_synth_clean", "Synthetic LJSpeech voice (distinct timbre)", lj_p))

    # Mildly degraded version (SNR ~20 dB noise + -10 dB level)
    rng = np.random.default_rng(7)
    sig_rms = float(np.sqrt(np.mean(lj_wav ** 2))) + 1e-9
    noise_rms = sig_rms / (10.0 ** (20.0 / 20.0))
    noisy = (lj_wav + rng.normal(0.0, noise_rms, size=lj_wav.shape).astype(np.float32)) * (10.0 ** (-10.0 / 20.0))
    noisy_p = audio_dir / "ref_ljspeech_noisy.wav"
    sf.write(noisy_p, np.clip(noisy, -0.99, 0.99), lj_sr, subtype="PCM_16")
    ref_entries.append(("ljspeech_synth_noisy", "Synthetic LJSpeech + 20dB SNR noise & -10dB quiet", noisy_p))

    for rid, desc, path in ref_entries:
        info = analytics.compute_audio_metrics(*sf.read(path, dtype="float32"))
        report["references"].append({"id": rid, "desc": desc, "duration_s": info["duration_s"], "sr": info["sample_rate"], "rms_dbfs": info["rms_dbfs"]})
        print(f"  REF {rid:22s} | {info['duration_s']:.2f}s | {info['sample_rate']} Hz | {info['rms_dbfs']:.1f} dBFS", flush=True)

    # ── 2. Generate evaluation audio matrix ──────────────────────────────
    print("\n=== 2. Generating quality evaluation audio matrix ===", flush=True)
    eval_items: list[dict[str, Any]] = []

    def gen_item(item_id: str, mode: str, script_key: str, backend: str = "fast_fp32",
                 ref_id: str | None = None, ref_path: Path | None = None,
                 pitch: float = 0.0, speed: float = 1.0, trial: int = 0, cleanup: bool = True) -> Path:
        torch.manual_seed(42 + trial)
        np.random.seed(42 + trial)
        text = SCRIPTS[script_key]
        sr, wav, meta = engines.generate_with_meta(
            text=text,
            pitch=pitch,
            speed=speed,
            reference=ref_path if mode == "clone" else None,
            consent=(mode == "clone"),
            vocoder_backend=backend,
            cleanup_reference=cleanup,
        )
        fp = audio_dir / f"{item_id}.wav"
        sf.write(fp, wav, sr, subtype="PCM_16")
        am = analytics.compute_audio_metrics(wav, sr)
        am["spectral_flatness"] = spectral_flatness(wav, sr)
        rec = {
            "id": item_id,
            "mode": mode,
            "backend": backend if mode == "clone" else "coqui_hifigan_v2",
            "script": script_key,
            "ref_id": ref_id,
            "pitch": pitch,
            "speed": speed,
            "cleanup": cleanup,
            "latency_s": meta["latency_s"],
            "audio_s": meta["audio_s"],
            "rtf": meta["rtf"],
            "chunks": meta["chunks"],
            "acoustics": am,
            "file": str(fp.relative_to(out)),
        }
        eval_items.append(rec)
        print(f"  GEN {item_id:34s} | {meta['latency_s']:5.2f}s | {meta['audio_s']:5.2f}s | RTF {meta['rtf']:.2f}x", flush=True)
        return fp

    # Warm models once before timed matrix
    engines.generate_with_meta("Warmup.", reference=args.reference, consent=True, vocoder_backend="fast_fp32")
    engines.generate_with_meta("Warmup.", reference=args.reference, consent=True, vocoder_backend="turbo_bf16")

    # (a) TTS across scripts (also acts as negative speaker control against sample3)
    for sk in ("short", "medium", "long", "numeric"):
        gen_item(f"tts_{sk}", "tts", sk, ref_id="sample3_real")

    # (b) Backend A/B/C on sample3 across scripts
    for backend in ("baseline", "fast_fp32", "turbo_bf16"):
        for sk in ("short", "medium", "long", "numeric"):
            gen_item(f"clone_s3_{backend}_{sk}", "clone", sk, backend=backend, ref_id="sample3_real", ref_path=args.reference)

    # (c) FX check on fast_fp32
    gen_item("clone_s3_fast_fp32_fx", "clone", "short", backend="fast_fp32", ref_id="sample3_real",
             ref_path=args.reference, pitch=2.0, speed=1.15)

    # (d) Multi-reference matrix on fast_fp32 (short + medium)
    for rid, _, rpath in ref_entries[1:]:
        gen_item(f"clone_{rid}_fast_fp32_short", "clone", "short", backend="fast_fp32", ref_id=rid, ref_path=rpath)

    # ── 3. Compute SV2TTS encoder cosine (conditioning proxy) ────────────
    print("\n=== 3. Computing SV2TTS encoder cosine (diagnostic proxy) ===", flush=True)
    enc, _, _ = engines.clone_models()
    ref_sv2_embs: dict[str, np.ndarray] = {}
    for rid, _, rpath in ref_entries:
        d, sr_ = sf.read(rpath, dtype="float32", always_2d=True)
        pre = enc.preprocess_wav(d.mean(axis=1), source_sr=sr_)
        ref_sv2_embs[rid] = enc.embed_utterance(pre)

    for rec in eval_items:
        y, sr_ = sf.read(out / rec["file"], dtype="float32")
        pre = enc.preprocess_wav(y, source_sr=sr_)
        if len(pre) >= 8000 and rec["ref_id"] in ref_sv2_embs:
            ge = enc.embed_utterance(pre)
            re_ = ref_sv2_embs[rec["ref_id"]]
            rec["sv2tts_cosine"] = round(float(np.dot(re_, ge) / (np.linalg.norm(re_) * np.linalg.norm(ge))), 4)

    # ── 4. Independent WavLM-SV & Whisper-base.en WER ────────────────────
    if not args.skip_hf:
        from transformers import (
            AutoFeatureExtractor,
            AutoProcessor,
            WavLMForXVector,
            WhisperForConditionalGeneration,
        )

        print(f"\n=== 4a. Loading independent SV model: {EVAL_SV_MODEL} ===", flush=True)
        t0 = time.perf_counter()
        sv_feat = AutoFeatureExtractor.from_pretrained(EVAL_SV_MODEL)
        sv_model = WavLMForXVector.from_pretrained(EVAL_SV_MODEL).eval()
        print(f"  Loaded WavLM-SV in {time.perf_counter() - t0:.2f}s | RSS {rss_mib():.1f} MiB", flush=True)

        def wavlm_embed(path: Path) -> np.ndarray:
            wav, sr_ = sf.read(path, dtype="float32", always_2d=True)
            mono = wav.mean(axis=1)
            if sr_ != 16000:
                mono = librosa.resample(mono, orig_sr=sr_, target_sr=16000)
            inp = sv_feat(mono, sampling_rate=16000, return_tensors="pt", padding=True)
            with torch.inference_mode():
                emb = sv_model(**inp).embeddings[0].cpu().numpy()
            return emb / (np.linalg.norm(emb) + 1e-12)

        ref_wlm_embs = {rid: wavlm_embed(rpath) for rid, _, rpath in ref_entries}
        for rec in eval_items:
            if rec["ref_id"] in ref_wlm_embs:
                ge = wavlm_embed(out / rec["file"])
                re_ = ref_wlm_embs[rec["ref_id"]]
                rec["wavlm_sv_cosine"] = round(float(np.dot(re_, ge)), 4)

        del sv_model, sv_feat
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

        print(f"\n=== 4b. Loading offline ASR model: {EVAL_ASR_MODEL} ===", flush=True)
        t0 = time.perf_counter()
        asr_proc = AutoProcessor.from_pretrained(EVAL_ASR_MODEL)
        asr_model = WhisperForConditionalGeneration.from_pretrained(EVAL_ASR_MODEL).eval()
        print(f"  Loaded Whisper-base.en in {time.perf_counter() - t0:.2f}s | RSS {rss_mib():.1f} MiB", flush=True)

        def transcribe(path: Path) -> str:
            wav, sr_ = sf.read(path, dtype="float32", always_2d=True)
            mono = wav.mean(axis=1)
            if sr_ != 16000:
                mono = librosa.resample(mono, orig_sr=sr_, target_sr=16000)
            inp = asr_proc(mono, sampling_rate=16000, return_tensors="pt")
            with torch.inference_mode():
                pred_ids = asr_model.generate(inp["input_features"], max_new_tokens=220)
            return asr_proc.batch_decode(pred_ids, skip_special_tokens=True)[0].strip()

        for rec in eval_items:
            hyp = transcribe(out / rec["file"])
            wer_res = compute_wer(SCRIPTS[rec["script"]], hyp)
            rec["transcript"] = hyp
            rec["wer"] = wer_res["wer"]
            rec["word_ratio"] = wer_res["word_ratio"]
            rec["wer_detail"] = wer_res
            print(
                f"  EVAL {rec['id']:34s} | WER={wer_res['wer']*100:5.1f}% | "
                f"w_ratio={wer_res['word_ratio']:.2f} | wavlm={rec.get('wavlm_sv_cosine', 0):.3f} | "
                f"sv2={rec.get('sv2tts_cosine', 0):.3f}",
                flush=True,
            )

        del asr_model, asr_proc

    report["quality_runs"] = eval_items

    # ── 5. Final multi-trial performance stats (n=bench_repeats) ─────────
    print(f"\n=== 5. Final latency stats (n={args.bench_repeats} warm trials each) ===", flush=True)
    # Free audio/hf overhead check baseline
    bench_configs = [
        ("tts", "short", "coqui_hifigan_v2"),
        ("tts", "medium", "coqui_hifigan_v2"),
        ("clone", "short", "fast_fp32"),
        ("clone", "medium", "fast_fp32"),
        ("clone", "short", "turbo_bf16"),
        ("clone", "medium", "turbo_bf16"),
    ]
    for mode, sk, backend in bench_configs:
        lats, rtfs = [], []
        for t in range(args.bench_repeats):
            torch.manual_seed(200 + t)
            np.random.seed(200 + t)
            _, _, meta = engines.generate_with_meta(
                text=SCRIPTS[sk],
                reference=args.reference if mode == "clone" else None,
                consent=(mode == "clone"),
                vocoder_backend=backend if mode == "clone" else "fast_fp32",
            )
            lats.append(meta["latency_s"])
            rtfs.append(meta["rtf"])
        summary = {
            "mode": mode, "script": sk, "backend": backend, "n": args.bench_repeats,
            "median_s": round(statistics.median(lats), 3),
            "mean_s": round(statistics.mean(lats), 3),
            "p95_s": round(p95(lats), 3),
            "min_s": round(min(lats), 3),
            "max_s": round(max(lats), 3),
            "median_rtf": round(statistics.median(rtfs), 3),
            "p95_rtf": round(p95(rtfs), 3),
            "rss_mib": round(rss_mib(), 1),
        }
        report["bench_summary"].append(summary)
        print(
            f"  STAT {mode:5s} {sk:6s} {backend:16s} | med={summary['median_s']:.2f}s "
            f"p95={summary['p95_s']:.2f}s rtf_med={summary['median_rtf']:.2f}x",
            flush=True,
        )

    # ── 6. Blind A/B/C human listening pack (medium script on sample3) ───
    pack_sources = [
        ("baseline", audio_dir / "clone_s3_baseline_medium.wav"),
        ("fast_fp32", audio_dir / "clone_s3_fast_fp32_medium.wav"),
        ("turbo_bf16", audio_dir / "clone_s3_turbo_bf16_medium.wav"),
    ]
    labels = ["A", "B", "C"]
    rng_py = random.Random(42)
    shuffled = pack_sources[:]
    rng_py.shuffle(shuffled)
    key_map: dict[str, str] = {}
    for lbl, (backend, src_fp) in zip(labels, shuffled):
        if src_fp.is_file():
            y, sr_ = sf.read(src_fp, dtype="float32")
            peak = float(np.max(np.abs(y)))
            if peak > 0:
                y = y * (0.89 / peak)  # loudness-matched peak for fair blind comparison
            sf.write(blind_dir / f"sample_{lbl}.wav", y, sr_, subtype="PCM_16")
            key_map[f"sample_{lbl}.wav"] = backend
    (blind_dir / "KEY.json").write_text(json.dumps(key_map, indent=2), encoding="utf-8")
    # Also copy reference locally for side-by-side listening (stays gitignored)
    sf.write(blind_dir / "reference.wav", ref_mono, ref_sr, subtype="PCM_16")
    report["blind_pack_created"] = True
    report["rss_mib"]["final"] = round(rss_mib(), 1)

    (out / "eval_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    csv_cols = ["id", "mode", "backend", "script", "ref_id", "latency_s", "audio_s", "rtf", "chunks", "sv2tts_cosine", "wavlm_sv_cosine", "wer", "word_ratio"]
    with (out / "eval_metrics.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=csv_cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(eval_items)
    print("\n=== PHASE 5B EVALUATION COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
