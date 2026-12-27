import os
import sys
from functools import lru_cache
from pathlib import Path
from threading import Lock

import numpy as np
from voices import tts_models

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / "Dhwaj Voice Cloning"))
DEFAULT = "English (LJSpeech) - Tacotron2 DDC"
MODELS = Path(os.getenv("DHWAJ_MODELS", BASE / "Dhwaj Voice Cloning" / "saved_models" / "default"))
lock = Lock()


@lru_cache(maxsize=1)
def speech_model(name):
    from TTS.api import TTS
    return TTS(model_name=tts_models[name])


@lru_cache(maxsize=1)
def clone_models():
    from encoder import inference as encoder
    from synthesizer.inference import Synthesizer
    from vocoder import inference as vocoder
    encoder.load_model(MODELS / "encoder.pt")
    synth = Synthesizer(MODELS / "synthesizer.pt")
    synth.load()
    vocoder.load_model(MODELS / "vocoder.pt")
    return encoder, synth, vocoder


def clone(text, reference):
    import soundfile as sf
    with sf.SoundFile(reference) as f:
        if not 1 <= len(f) / f.samplerate <= 60:
            raise ValueError("Choose a recording between 1 and 60 seconds.")
        samples = f.read(dtype="float32", always_2d=True).mean(axis=1)
        rate = f.samplerate
    if not np.isfinite(samples).all() or np.max(abs(samples)) < 0.001:
        raise ValueError("Use a clear recording with audible speech.")
    encoder, synth, vocoder = clone_models()
    speech = encoder.preprocess_wav(samples, source_sr=rate)
    if len(speech) < 8000:
        raise ValueError("Not enough speech detected. Try a longer recording.")
    embedding = encoder.embed_utterance(speech)
    mel = synth.synthesize_spectrograms([text], [embedding])[0]
    return synth.sample_rate, vocoder.infer_waveform(mel, progress_callback=lambda *args: None)


def generate(text, voice=DEFAULT, pitch=0, speed=1, reference=None, consent=False):
    text = text.strip()
    if not text:
        raise ValueError("Enter text to generate speech.")
    if reference is not None and not consent:
        raise ValueError("Confirm you have permission to use this voice.")
    with lock:
        if reference is None:
            model = speech_model(voice)
            options = {"speaker": model.speakers[0]} if model.is_multi_speaker else {}
            audio = model.tts(text=text, **options)
            rate = model.synthesizer.output_sample_rate
        else:
            rate, audio = clone(text, reference)
        audio = np.asarray(audio, dtype=np.float32)
        if pitch or speed != 1:
            import librosa
            if pitch:
                audio = librosa.effects.pitch_shift(audio, sr=rate, n_steps=pitch)
            if speed != 1:
                audio = librosa.effects.time_stretch(audio, rate=speed)
        if not audio.size or not np.isfinite(audio).all() or np.max(abs(audio)) < 0.0001:
            raise ValueError("No usable speech was generated.")
        return int(rate), audio / max(1.0, float(np.max(abs(audio))))
