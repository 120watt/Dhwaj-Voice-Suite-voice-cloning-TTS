import gradio as gr
from TTS.api import TTS
import os

try:
    from pydub import AudioSegment
except ImportError:
    AudioSegment = None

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

def generate_audio(text, model_friendly_name, pitch, speed):
    output_file = "output.wav"
    if model_friendly_name not in tts_models:
        raise ValueError(f"Model '{model_friendly_name}' not found.")
    model_name = tts_models[model_friendly_name]
    tts = TTS(model_name=model_name)
    tts.tts_to_file(text=text, file_path=output_file)

    if (pitch == 0 and speed == 0) or (AudioSegment is None):
        return output_file

    sound = AudioSegment.from_wav(output_file)
    speed_factor = 1.0 + (speed * 0.05)
    new_frame_rate = int(sound.frame_rate * speed_factor)
    sound = sound._spawn(sound.raw_data, overrides={"frame_rate": new_frame_rate})
    sound = sound.set_frame_rate(22050)

    if pitch != 0:
        pitch_shift = pitch * 20
        alt_frame_rate = max(1000, 22050 + pitch_shift)
        sound = sound._spawn(sound.raw_data, overrides={"frame_rate": alt_frame_rate})
        sound = sound.set_frame_rate(22050)

    processed_file = "processed_output.wav"
    sound.export(processed_file, format="wav")
    return processed_file

def launch_app():
    with gr.Blocks(theme=gr.themes.Soft(), css="""
        body { background-color: #222 !important; color: #eee !important; }
        .gradio-container { background-color: #222 !important; color: #eee !important; }
        .gr-button { background-color: #333 !important; color: #fff !important; }
        .gr-slider input[type=range] { accent-color: #f39c12 !important; }
    """) as demo:
        gr.Markdown(
            "<h1 style='text-align:center; color: #f39c12;'>DHWAJ Text-to-Speech Model</h1>",
            elem_id="title"
        )

        with gr.Row():
            text_input = gr.Textbox(label="Enter your text", placeholder="Type something...", lines=3)
            model_dropdown = gr.Dropdown(
                label="Select Voice Model",
                choices=list(tts_models.keys()),
                value=list(tts_models.keys())[0]
            )

        with gr.Row():
            pitch_slider = gr.Slider(minimum=-10, maximum=10, step=1, value=0, label="Pitch")
            speed_slider = gr.Slider(minimum=-10, maximum=10, step=1, value=0, label="Speed")

        generate_button = gr.Button("Generate Audio", variant="primary")
        audio_player = gr.Audio(label="Audio Player", interactive=False)

        generate_button.click(
            fn=generate_audio,
            inputs=[text_input, model_dropdown, pitch_slider, speed_slider],
            outputs=[audio_player],
        )

    demo.launch()

if __name__ == "__main__":
    launch_app()
