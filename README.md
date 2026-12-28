# Dhwaj Voice Studio

Local English speech synthesis and reference-based voice cloning for Windows. This development build uses Python 3.10 and CPU inference. Use only recordings you own or have permission to use.

## Run on Windows

1. Install uv. Run Setup-Studio.cmd in the project folder. It creates a local .venv, installs studio.lock.txt and checks dependencies. The first setup may download Python 3.10.20 and packages. Set DHWAJ_PYTHON to a trusted Python 3.10 executable to reuse it.
2. For cloning, place trusted encoder.pt, synthesizer.pt and vocoder.pt in models/default or point DHWAJ_MODELS at the directory containing the three files. For checkpoint provenance see [Real-Time Voice Cloning](https://github.com/CorentinJ/Real-Time-Voice-Cloning). This repository does not distribute weights.
3. Start-Studio.cmd opens the local server. Visit http://127.0.0.1:7860 in your browser. Start-TTS.cmd and Start-Cloning.cmd select the initial workspace in the same application. Set DHWAJ_PORT to select a different port. Stop with Ctrl+C.
4. The default English LJSpeech Tacotron2 DDC voice uses HiFi-GAN v2. New voices require an initial download. The launcher uses dhwaj-weights for TTS_HOME unless overridden. Cached voices can run offline. Keep this development server on localhost only. Read SECURITY_NOTES.md before deployment.

The seven hashes in model-checksums.json identify the locally tested baseline files. Run .venv\Scripts\python.exe setup_models.py to check all seven. Missing models are reported during setup and fail strict verification. Hash matches establish consistency with the tested local files, not upstream authenticity.

## Transfer a working installation

On the source computer, with Git, uv and the studio environment installed, double-click Relocate-Studio.cmd from a clean checkout containing the seven baseline assets. It creates a new checkout under your Windows profile in Projects\Dhwaj-Studio. Alternatively pass a new absolute path as the first argument. Existing destinations are refused. The local history and baseline model assets are copied, a fresh environment is built and checksums are checked again. The original installation stays in place. No Git remote is configured on the copy. Private audio, ignored notes, optional model caches and other untracked files are excluded. If package installation fails after copying, rerun Setup-Studio.cmd from the destination.

## Development checks

In PowerShell from the repository root, set TTS_HOME to the absolute path of dhwaj-weights and DHWAJ_TEST_REF to an authorized local WAV. Run .\.venv\Scripts\python.exe -B -m unittest discover -s tests -v. Integration tests can skip without the reference. The studio.lock.txt environment covers the unified app, not the archived standalone PyQt toolbox.

See [baseline](benchmarks/cpu-baseline/README.md), [performance comparison](benchmarks/phase4-comparison.md) and [independent evaluation](benchmarks/phase5b-eval/README.md). Results cover one real reference speaker. Listening review and physical microphone testing remain open.

## Credits

The studio integrates Coqui TTS and adapts Corentin Jemine's SV2TTS toolbox. Retain the [cloning license](Dhwaj%20Voice%20Cloning/License.md) and [TTS app license](Dhwaj%20TTS/LICENSE.md). Model terms are separate.
## Browser editor

Start-Studio.cmd launches webstudio.py using FastAPI and local assets. See [UI review and remaining QA](UI-REVIEW.md). To open the previous Gradio analysis tools, stop Studio and run Start-Analysis.cmd. Keep both interfaces on loopback.
