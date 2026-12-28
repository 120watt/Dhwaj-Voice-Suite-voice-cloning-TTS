"""Dhwaj's loopback-only browser interface."""
import base64
import io
import os
import tempfile
import threading
import wave
from pathlib import Path

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StrictBool
from starlette.middleware.trustedhost import TrustedHostMiddleware

import engines as engine
import studio_analysis as analysis
from voices import get_voice_catalog, tts_models

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
busy = threading.Lock()
jobs = {}


@app.middleware("http")
async def restrict(request: Request, call_next):
    if request.method != "GET" and (
        request.headers.get("x-dhwaj") != "studio"
        or request.headers.get("origin") != str(request.base_url).rstrip("/")
        or not 0 < int(request.headers.get("content-length") or 0) <= (64_000_000 if request.url.path == "/charts" else 9_000_000)
    ):
        return Response(status_code=403)
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Frame-Options"] = "DENY"
    return response


@app.get("/catalog")
def catalog():
    return dict(voices=get_voice_catalog(), default=engine.DEFAULT,
                clone=os.getenv("DHWAJ_START_MODE", "").lower().startswith("clon"),
                turbo=engine.bf16_supported())


class Task(BaseModel):
    voice: str = engine.DEFAULT
    speaker: str | None = None
    clone: StrictBool = False
    download: StrictBool = False
    text: str = Field("", max_length=2000)
    reference: str = ""
    consent: StrictBool = False
    pitch: float = 0
    speed: float = 1
    volume_db: float = 0
    vocoder_backend: str = "fast_fp32"
    chunk_long_text: bool = True
    cleanup_reference: bool = True
    normalize_peak: bool = True


def reference(data):
    try:
        raw = base64.b64decode(data, validate=True)
        with wave.open(io.BytesIO(raw)) as f:
            sr, n = f.getframerate(), f.getnframes()
            if not (8000 <= sr <= 48000 and sr <= n <= sr * 60
                    and f.getnchannels() == 1 and f.getsampwidth() == 2):
                raise ValueError
            samples = np.frombuffer(f.readframes(n), "<i2")
            if samples.size != n:
                raise ValueError
    except (ValueError, EOFError, wave.Error, OverflowError):
        raise ValueError("Use a valid WAV between 1 and 60 seconds.") from None
    info = engine.analyze_reference(samples.astype("float32") / 32768, sr)
    if info["peak"] < 0.001:
        raise ValueError("No audible signal. Check your microphone and try again.")
    return raw, info


app.post("/charts")(analysis.charts)


@app.post("/status")
def status():
    return engine.get_engine_status()


@app.post("/estimate")
def estimate(task: Task):
    from audio_utils import normalize_text, split_text_chunks
    text = normalize_text(task.text)
    chunks = len(split_text_chunks(text, max_chars=300)) if text and task.clone and task.chunk_long_text else int(bool(text))
    return dict(seconds=analysis.analytics.estimate_eta("clone" if task.clone else "tts", text, task.vocoder_backend),
                chunks=chunks)


@app.post("/cancel/{key}")
def cancel(key: str):
    event = jobs.get(key)
    if event:
        event.set()
    return {"active": bool(event)}


@app.post("/run/{action}/{key}")
def run(action: str, key: str, task: Task):
    if not busy.acquire(False):
        raise HTTPException(409, "Another task is running. Try again shortly.")
    event = jobs[key] = threading.Event()
    try:
        if action == "clear":
            engine.clear_embedding_cache()
            return {}
        if action == "check":
            return reference(task.reference)[1]
        if task.voice not in tts_models or task.vocoder_backend not in engine.VOCODER_BACKENDS:
            raise ValueError("Unknown voice or preset.")
        if not task.clone and not task.download and not engine.is_voice_cached(tts_models[task.voice]):
            raise ValueError("Confirm the model download first.")
        if action == "warm":
            engine.warm_models("clone" if task.clone else "tts", task.voice)
            return dict(speakers=[] if task.clone else engine.get_speakers(task.voice))
        if action != "generate":
            raise HTTPException(404)
        options = task.dict(exclude={"download", "clone", "reference"})
        source = None
        with tempfile.TemporaryDirectory(prefix="dhwaj-") as folder:
            if task.clone:
                if not task.consent:
                    raise ValueError("Please confirm voice permission.")
                path = Path(folder) / "reference.wav"
                raw = reference(task.reference)[0]
                source = analysis.decode(raw)
                path.write_bytes(raw)
                options["reference"] = str(path)
            sr, samples, meta = engine.generate_with_meta(**options, cancel_event=event)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as f:
            f.setparams((1, 2, sr, 0, "NONE", "NONE"))
            f.writeframes((samples.clip(-1, 1) * 32767).astype("<i2").tobytes())
        return dict(wav=base64.b64encode(buf.getvalue()).decode(), meta=meta, rate=sr,
                    analysis=analysis.measure(samples, sr, source))
    except engine.GenerationCancelled:
        raise HTTPException(409, "Generation cancelled.")
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    except Exception:
        import logging
        logging.exception("Studio task failed")
        raise HTTPException(500, "Model failed. Check installed weights and the launcher log.")
    finally:
        jobs.pop(key, None)
        busy.release()


app.mount("/", StaticFiles(directory=Path(__file__).parent / "web", html=True))

if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    uvicorn.run(app, host="127.0.0.1", port=int(os.getenv("DHWAJ_PORT", "7860")))
