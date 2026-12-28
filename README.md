# Dhwaj Studio

**Local English text-to-speech and zero-shot voice cloning for Windows.** Write a script, choose a Coqui voice or supply a recording you have permission to use, then listen, inspect and export a WAV. Inference runs on your CPU. Cached models work offline.

![Dhwaj Studio speech editor with the default LJSpeech voice](docs/screenshots/editor.png)

## Get started

Download the [v1.0.0 source](https://github.com/120watt/Dhwaj-Voice-Suite-voice-cloning-TTS/releases/tag/v1.0.0) and extract it to a writable folder, or clone the repository. Install [uv](https://docs.astral.sh/uv/getting-started/installation/). In PowerShell from the project root, run

```powershell
.\Setup-Studio.cmd
.\Start-Studio.cmd
```

Setup creates a Python 3.10 environment in `.venv`, installs [the locked dependencies](studio.lock.txt) and checks available models. The first run needs internet access. Missing weights are expected on a fresh installation. Investigate any **MISMATCH** before loading that model.

1. Open [127.0.0.1:7860](http://127.0.0.1:7860) in Chrome. Keep the terminal open.
2. Select **Try a sample** and **Generate speech**. Confirm the first download for LJSpeech Tacotron2 DDC and HiFi-GAN v2. Of the 17 catalog entries, only this default pairing has been tested.
3. Seek in the waveform and select **WAV** to save the result. Reloading clears the editor and its history of up to 12 renders. Stop the server with **Ctrl+C**.

Keep Studio on loopback. Read the [security notes](SECURITY_NOTES.md) before using checkpoints or launching the legacy interface.

## Clone a voice

Obtain trusted, compatible [Real-Time Voice Cloning checkpoints](https://github.com/CorentinJ/Real-Time-Voice-Cloning) separately. Check their provenance and terms before use. Put these files in the project folder as shown.

```text
models/default/
  encoder.pt
  synthesizer.pt
  vocoder.pt
```

Choose **Voice cloning**, then record or upload a WAV (1–60 seconds, up to 32 MiB). Use 5–15 seconds of clear speech from one consenting speaker. Confirm permission for each replacement. Chrome recordings are converted to 24 kHz mono PCM. Compare the reference and output before exporting.

**Balanced FP32** uses TorchScript WaveRNN by default. **Turbo BF16** is optional on supported CPUs. The legacy vocoder remains available for comparison. Prewarm loads the selected model before generation. Settings include pitch, speed, volume, reference cleanup and long-text chunking.

## Inspect a render

Open **Advanced analysis** for waveforms, mel spectrograms and time spent in each inference stage. Cloning also shows speaker embeddings and cosine similarity. The PCA map needs three points. Similarity is an encoder diagnostic and cannot establish identity or consent.

<img src="docs/screenshots/analysis.png" width="640" alt="Dark theme showing a generated waveform, signal metrics, mel spectrogram and latency chart">

## CPU measurements

Warm medians over five trials on a Ryzen AI 9 HX 370 with four inference threads. Real-time factor (RTF) is processing time divided by output duration. Values below 1 mean generation finished faster than playback.

| Medium script | Median time | Median RTF |
| --- | ---: | ---: |
| Coqui TTS | 4.47 s | 0.31 |
| Balanced clone | 9.10 s | 0.97 |
| Turbo clone | 5.80 s | 0.62 |

One medium TTS trial took 42.19 s. The evaluation used one real speaker, so results cannot predict performance across voices or machines. See the [baseline](benchmarks/cpu-baseline/README.md), [optimization comparison](benchmarks/phase4-comparison.md) and [independent speaker and transcription evaluation](benchmarks/phase5b-eval/README.md).

## Configuration and troubleshooting

Set environment variables in the same terminal before starting Studio.

| Variable | Purpose | Default |
| --- | --- | --- |
| `DHWAJ_PORT` | Change if the port is occupied | 7860 |
| `DHWAJ_PYTHON` | Trusted interpreter for initial setup | 3.10.20 |
| `DHWAJ_MODELS` | Directory containing the three cloning files | `models/default` |
| `TTS_HOME` | Coqui cache root | `dhwaj-weights` |

- **Verify installed models** with `.\.venv\Scripts\python.exe setup_models.py`. Strict verification requires all seven [baseline files](model-checksums.json). A match confirms consistency with the tested files. Verify authenticity separately.
- **Switch workspaces** with `Start-TTS.cmd` or `Start-Cloning.cmd`. Stop the existing process first. The separate `Start-Analysis.cmd` uses an older Gradio version with [known security risks](SECURITY_NOTES.md).
- **Transfer a working Git checkout** with `Relocate-Studio.cmd` and an unused absolute destination path. Requires Git, uv, a clean checkout and all seven assets. It copies history and baseline assets, rebuilds the environment and leaves the original intact. The copy has no remote, private audio or optional caches. If installation fails, rerun setup at the destination.

## Development

```powershell
$env:TTS_HOME = "$PWD\dhwaj-weights"
# Optional for integration tests with installed models
$env:DHWAJ_TEST_REF = "C:\path\to\authorized-speech.wav"
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

See [browser testing and remaining checks](UI-REVIEW.md). The unified environment excludes the standalone PyQt toolbox.

## Credits and licensing

Dhwaj Studio integrates [Coqui TTS](https://github.com/idiap/coqui-ai-TTS) (MPL-2.0 dependency) and adapts Corentin Jemine’s SV2TTS toolbox. Retain the [cloning license and upstream notices](Dhwaj%20Voice%20Cloning/License.md) and [TTS application license](Dhwaj%20TTS/LICENSE.md). Model weights and recordings are excluded and have separate terms.
