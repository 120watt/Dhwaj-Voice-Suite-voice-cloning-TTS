from TTS.api import TTS
import os


tts_models = {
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
    "English (Multi-Dataset) - Tortoise V2": "tts_models/en/multi-dataset/tortoise-v2"
}

def generate_speech(text, model_friendly_name, output_file="output.wav"):
    """
    Generates speech using the specified model and saves to 'output_file'.
    Then it plays the file using a Windows-specific command (os.system('start ...')).
    """

    if model_friendly_name not in tts_models:
        raise ValueError(f"Model '{model_friendly_name}' not found in dictionary.")

    
    model_name = tts_models[model_friendly_name]
    tts = TTS(model_name=model_name)

    
    tts.tts_to_file(text=text, file_path=output_file)

    print(f"Speech saved to {output_file}")

    
    os.system(f"start {output_file}")

    return output_file
