import gradio as gr
from engines import generate, DEFAULT, tts_models


def render(text, mode, voice, source, upload, mic, consent, pitch, speed):
    ref = None
    if mode == "Voice cloning":
        ref = upload if source == "Upload" else mic
        if not ref:
            raise gr.Error("Add a reference recording first.")
    try:
        return generate(text, voice, pitch, speed, ref, consent)
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc


def build():
    with gr.Blocks(title="Dhwaj Voice Studio") as studio:
        gr.Markdown("# Dhwaj Voice Studio\nGenerate speech locally. New voices may need a one-time download.")
        mode = gr.Radio(["Text to speech", "Voice cloning"], value="Text to speech", label="Mode")
        text = gr.Textbox(label="Script", lines=4, placeholder="Enter a short sentence in English")
        voice = gr.Dropdown(list(tts_models), value=DEFAULT, label="Voice model")
        with gr.Column(visible=False) as refs:
            source = gr.Radio(["Upload","Record"],value="Upload",label="Reference source")
            upload = gr.Audio(type="filepath", label="Reference audio")
            mic = gr.Audio(source="microphone", type="filepath", visible=False, label="Record a sample")
            consent = gr.Checkbox(label="I own this voice or have permission to use it.")
        with gr.Row():
            pitch = gr.Slider(-6,6,value=0,step=1,label="Pitch (semitones)")
            speed = gr.Slider(0.6,1.5,value=1,step=0.05,label="Speed")
        run = gr.Button("Generate speech",variant="primary")
        result = gr.Audio(label="Generated speech",interactive=False)
        def toggle(value):
            return gr.update(visible=value=="Text to speech"), gr.update(visible=value=="Voice cloning")
        mode.change(toggle, mode, [voice,refs])
        source.change(lambda v:(gr.update(visible=v=="Upload"),gr.update(visible=v=="Record")),source,[upload,mic])
        run.click(render,[text, mode, voice, source, upload, mic, consent, pitch, speed],result)
    return studio


if __name__ == "__main__":
    import torch
    torch.set_num_threads(4)
    build().launch(server_name="127.0.0.1",share=False)
