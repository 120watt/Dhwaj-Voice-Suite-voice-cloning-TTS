"""Local CPU benchmark for Dhwaj Voice Studio. No model downloads required."""
import argparse
import json
import math
import os
import platform
import statistics
import threading
import time
from pathlib import Path

import numpy as np
import psutil
import soundfile as sf
import torch

from engines import generate, clone_models, speech_model, DEFAULT


TEXTS = {
    "short": "Hello, welcome to our local artificial intelligence voice studio.",
    "medium": "The project combines speech synthesis and voice cloning in a single application. It processes the reference recording locally, generates new speech, and allows users to adjust the pitch and playback speed.",
    "long": "Today we are testing the performance of an artificial intelligence voice studio. The system converts written text into spoken audio and can also create speech using a reference recording. Instead of running each model in a separate application, we use a shared Python environment. The models stay available in memory between requests, which helps us avoid repeated loading. We will evaluate the time required to generate the audio and check whether the output is clear and complete.",
}
MB = 1024**2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    process = psutil.Process()
    def rss():
        return process.memory_info().rss / MB
    reference, reference_rate = sf.read(args.reference, dtype="float32", always_2d=True)
    report = {
        "hardware": {
            "platform": platform.platform(), "processor": platform.processor(),
            "physical_cores": psutil.cpu_count(logical=False),
            "logical_cores": psutil.cpu_count(),
            "ram_gib": psutil.virtual_memory().total / 1024**3,
            "torch": torch.__version__, "cuda": torch.cuda.is_available(),
            "threads": torch.get_num_threads(),
        },
        "reference_seconds": len(reference) / reference_rate,
        "reference_sample_rate": reference_rate,
        "tts_model": DEFAULT,
        "baseline_rss_mib": rss(),
        "runs": [],
        "checks": [],
    }
    def save():
        (args.output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    def run(mode, size, trial, cold=False, pitch=0, speed=1):
        text = TEXTS[size]
        torch.manual_seed(42 + trial)
        np.random.seed(42 + trial)
        before = rss()
        peak = [before]
        event = threading.Event()
        def sample():
            while not event.wait(0.05):
                peak[0] = max(peak[0], rss())
        thread = threading.Thread(target=sample, daemon=True)
        options = {"reference": args.reference, "consent": True} if mode == "clone" else {}
        start = time.perf_counter()
        thread.start()
        try:
            rate, wave = generate(text, pitch=pitch, speed=speed, **options)
            elapsed = time.perf_counter() - start
        finally:
            event.set()
            thread.join()
        duration = len(wave) / rate
        name = f"{mode}-{size}-{'cold' if cold else trial}{'-fx' if pitch or speed != 1 else ''}.wav"
        sf.write(args.output / name, wave, rate, subtype="PCM_16")
        row = {
            "mode": mode, "size": size, "trial": trial, "cold": cold,
            "pitch": pitch, "speed": speed, "words": len(text.split()),
            "latency_s": elapsed, "audio_s": duration, "rtf": elapsed / duration,
            "sample_rate": rate, "rss_before_mib": before,
            "rss_after_mib": rss(), "peak_rss_mib": max(peak[0], rss()),
            "rms_dbfs": float(20 * np.log10(max(1e-12, np.sqrt(np.mean(wave**2))))),
            "peak_amplitude": float(np.max(np.abs(wave))),
            "near_full_scale_pct": float(np.mean(np.abs(wave) >= .999) * 100),
            "file": name,
        }
        report["runs"].append(row)
        save()
        print("METRIC", json.dumps(row), flush=True)

    # Fresh Python process; cached model files already downloaded.
    for mode in ["tts", "clone"]:
        run(mode, "short", 0, cold=True)
        for size in ["short", "medium", "long"]:
            for i in range(1, (args.repeat if size != "long" else 1) + 1):
                run(mode, size, i)
    run("tts", "short", 4, pitch=2, speed=1.15)
    run("clone", "short", 4, pitch=2, speed=1.15)

    # Compute only after the timed inference runs so evaluation does not warm the models.
    encoder, _, _ = clone_models()
    ref = encoder.preprocess_wav(reference.mean(axis=1), source_sr=reference_rate)
    emb = encoder.embed_utterance(ref)
    for row in report["runs"]:
        y, sr = sf.read(args.output / row["file"], dtype="float32")
        pre = encoder.preprocess_wav(y, source_sr=sr)
        if len(pre) >= 8000:
            generated = encoder.embed_utterance(pre)
            row["speaker_cosine"] = float(np.dot(emb, generated) / (np.linalg.norm(emb) * np.linalg.norm(generated)))
    for label, text, kw in [
        ("empty_text", "   ", {}),
        ("missing_consent", "Hello", {"reference": args.reference}),
    ]:
        try:
            generate(text, **kw)
        except ValueError as exc:
            report["checks"].append({"test": label, "pass": True, "message": str(exc)})
        else:
            report["checks"].append({"test": label, "pass": False})
    report["cache"] = {"tts": speech_model.cache_info()._asdict(), "clone": clone_models.cache_info()._asdict()}
    report["final_rss_mib"] = rss()
    save()
    print("BENCHMARK COMPLETE", flush=True)


if __name__ == "__main__":
    main()
