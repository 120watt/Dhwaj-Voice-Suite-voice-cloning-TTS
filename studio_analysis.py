"""Session-independent chart rendering. Audio and points stay with the browser between calls."""
import base64
import io
import threading
import wave

import numpy as np
from fastapi import HTTPException
from pydantic import BaseModel, Field

import analytics
import engines

plots = threading.Lock()


def measure(samples, sr, source):
    output = {"metrics": analytics.compute_audio_metrics(samples, sr)}
    if source is None:
        return output
    try:
        with engines.lock:
            encoder, _, _ = engines.clone_models()
            for key, (wav, rate) in (("ref", source), ("gen", (samples, sr))):
                audio = encoder.preprocess_wav(wav, source_sr=rate)
                if len(audio) >= 8000:
                    vec = encoder.embed_utterance(audio)
                    norm = np.linalg.norm(vec)
                    if np.isfinite(norm) and norm > 0:
                        output[key] = (vec / norm).tolist()
        if "gen" in output and "ref" in output:
            output["cosine"] = float(np.clip(np.dot(output["gen"], output["ref"]), -1, 1))
    except Exception:
        import logging
        logging.exception("Speaker analysis unavailable")
    return output


def decode(raw):
    with wave.open(io.BytesIO(raw)) as f:
        sr, n = f.getframerate(), f.getnframes()
        if not (8000 <= sr <= 96000 and 0 < n <= sr * 900
                and f.getnchannels() == 1 and f.getsampwidth() == 2):
            raise ValueError
        samples = np.frombuffer(f.readframes(n), "<i2")
        if samples.size != n:
            raise ValueError
        return samples.astype("float32") / 32768, sr


def png(fig):
    try:
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=145, bbox_inches="tight")
        return base64.b64encode(buf.getvalue()).decode()
    finally:
        analytics.close_figure(fig)


class Chart(BaseModel):
    wav: str
    ref: str = ""
    dark: bool
    stages: dict[str, float]
    rtf: float
    points: list[dict] = Field(default_factory=list, max_items=24)
    generated: list[float] | None = None
    original: list[float] | None = None


def vector(values):
    if values is None:
        return None
    vec = np.asarray(values, dtype=np.float32)
    if vec.shape != (256,) or not np.isfinite(vec).all() or np.max(np.abs(vec)) > 1.001:
        raise ValueError
    return vec


def charts(data: Chart):
    theme = "dark" if data.dark else "light"
    if not plots.acquire(timeout=10):
        raise HTTPException(409, "Chart renderer busy. Retry shortly.")
    try:
        wav, sr = decode(base64.b64decode(data.wav, validate=True))
        ref, rate = decode(base64.b64decode(data.ref, validate=True)) if data.ref else (None, None)
        gen, original = vector(data.generated), vector(data.original)
        cosine = float(np.dot(gen, original)) if gen is not None and original is not None else None
        points = []
        counts = {"ref": 0, "gen": 0}
        for point in data.points:
            kind = point["kind"]
            counts[kind] += 1
            label = ("Ref " if kind == "ref" else "Clone #") + str(counts[kind])
            points.append(dict(kind=kind, label=label, embed=vector(point["embed"])))
        if not set(data.stages) <= {"effects", "speaker_encoder", "tts_synthesis",
                                    "reference_preprocessing", "synthesizer", "vocoder"}:
            raise ValueError
        return dict(
            spectrum=png(analytics.render_voice_analytics_figure(
                wav, sr, ref_wav=ref, ref_sr=rate, gen_embed=gen,
                ref_embed=original, cosine=cosine, theme=theme)),
            pipeline=png(analytics.render_pipeline_chart(data.stages, data.rtf, theme)),
            space=png(analytics.render_embedding_map(points, theme)) if points else None,
        )
    except (ValueError, TypeError, KeyError, EOFError, wave.Error):
        raise HTTPException(400, "Could not render this recording. Check audio and retry.")
    finally:
        plots.release()
