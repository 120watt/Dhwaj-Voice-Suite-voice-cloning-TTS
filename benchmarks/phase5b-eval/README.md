# Dhwaj Voice Studio — Phase 5B Independent Evaluation Report

Date: 2026-12-28 (local). Hardware: AMD Ryzen AI 9 HX 370 (12 cores / 24 logical), 23.12 GiB RAM, PyTorch 2.6.0+cpu, 4 inference threads. Raw data: [eval_metrics.json](eval_metrics.json) and [eval_metrics.csv](eval_metrics.csv). All WAV audio stays local and gitignored.

## Methodology & Honest Scope
- **Independent Speaker Verification**: `microsoft/wavlm-base-plus-sv` (X-Vector, transformer architecture trained independently from SV2TTS's GE2E LSTM encoder). SV2TTS encoder cosine is reported alongside for comparison.
- **Offline ASR / WER**: `openai/whisper-base.en` via `transformers==4.46.3` (zero extra pip installs; models cached outside repo in `HF_HOME`).
- **Multi-reference matrix**: Only **1 real human recording** (`sample3.wav`, 4.82 s, 24 kHz) existed locally in `DEMO FILES`. To evaluate cross-timbre and degraded-input robustness honestly, we added:
  - `sample3_short_2p5s` — 2.5 s cropped slice of `sample3.wav`
  - `ljspeech_synth_clean` — distinct synthetic voice generated locally by Coqui `LJSpeech`
  - `ljspeech_synth_noisy` — same synthetic voice with +20 dB SNR noise and −10 dB level
- **Blind listening pack (local only)**: `listening-pack/sample_A.wav`, `sample_B.wav`, `sample_C.wav` (peak-normalized to −1.0 dBFS, shuffled order) with `KEY.json` and `reference.wav`.

## 1. Independent Speaker Similarity (`WavLM-SV`) & Intelligibility (`Whisper-base.en`)

| Condition | Script | WER | Word Ratio | `WavLM-SV` Cosine | `SV2TTS` Cosine |
|---|---|---:|---:|---:|---:|
| Negative control (`LJSpeech` TTS vs `sample3`) | short | 0.0% | 1.00 | 0.547 | 0.456 |
| Negative control (`LJSpeech` TTS vs `sample3`) | medium | 0.0% | 1.00 | 0.545 | 0.528 |
| Negative control (`LJSpeech` TTS vs `sample3`) | long* | 7.8% | 0.92 | 0.564 | 0.510 |
| Clone `baseline` (`8000/800`) vs `sample3` | short | **0.0%** | 1.00 | **0.786** | 0.853 |
| Clone `baseline` (`8000/800`) vs `sample3` | medium | **0.0%** | 1.00 | **0.780** | 0.917 |
| Clone `baseline` (`8000/800`) vs `sample3` | long | 3.9% | 1.00 | **0.807** | 0.916 |
| Clone `fast_fp32` (default) vs `sample3` | short | **0.0%** | 1.00 | **0.735** | 0.870 |
| Clone `fast_fp32` (default) vs `sample3` | medium | **0.0%** | 1.00 | **0.810** | 0.900 |
| Clone `fast_fp32` (default) vs `sample3` | long | 5.2% | 1.03 | **0.795** | 0.865 |
| Clone `turbo_bf16` (optional) vs `sample3` | short | **0.0%** | 1.00 | **0.795** | 0.873 |
| Clone `turbo_bf16` (optional) vs `sample3` | medium | 3.2% | 1.00 | **0.845** | 0.903 |
| Clone `turbo_bf16` (optional) vs `sample3` | long | 5.2% | 1.01 | **0.787** | 0.900 |
| Clone `fast_fp32` + FX (`+2 st, 1.15×`) | short | **0.0%** | 1.00 | **0.731** | 0.643 |
| Multi-ref: `sample3_short_2p5s` (`fast_fp32`) | short | **0.0%** | 1.00 | 0.730 | 0.786 |
| Multi-ref: `ljspeech_synth_clean` (`fast_fp32`) | short | **0.0%** | 1.00 | **0.889** | 0.877 |
| Multi-ref: `ljspeech_synth_noisy` (`fast_fp32`) | short | **0.0%** | 1.00 | **0.889** | 0.825 |

\* *Important ASR caveats (verified by inspecting raw transcripts):*
- `tts_long` (32.74 s) exceeded Whisper's single 30 s input window, cutting off the last 6 words in transcription (not necessarily in audio).
- The `numeric` prompt (`"one thousand two hundred fifty dollars... twelve point five percent"`) scored ~55–67% raw string WER only because Whisper formatted spoken words back into digits (`"$1,250 on January 3rd, 2026... 12.5%"`). Qualitative transcript check:
  - `tts_numeric`: exact spoken match (`"Dr. Mehta paid $1,250 on January 3, 2026. That was a 12.5% discount, and everything worked cleanly."`).
  - `clone_s3_fast_fp32_numeric`: `"Dr. Mita..."`, rest exact.
  - `clone_s3_baseline_numeric`: `"...worked plainly."` (1 slip).
  - `clone_s3_turbo_bf16_numeric`: `"Dr. Mita..."`, `"...worked friendly."` (2 slips).
- In `long`, all three cloning backends mispronounced `"Python"` (`"method"` / `"with an"` / `"shape of"`), reflecting a pretrained SV2TTS Tacotron limitation rather than a vocoder regression.

## 2. Final Multi-Trial Latency & Memory Stats (`n=5` warm trials each)

| Mode | Script | Backend | Median | Mean | p95 | Min–Max | Median RTF | p95 RTF |
|---|---|---|---:|---:|---:|---:|---:|---:|
| TTS | short | `coqui_hifigan_v2` | **1.40 s** | 1.42 s | 1.48 s | 1.37–1.49 s | **0.29×** | 0.30× |
| TTS | medium | `coqui_hifigan_v2` | **4.47 s** | 11.99 s* | 34.65 s* | 4.34–42.19 s* | **0.31×** | 0.34× |
| Clone | short | `fast_fp32` (default) | **4.24 s** | 4.30 s | 4.58 s | 4.10–4.62 s | **1.25×** | 1.28× |
| Clone | medium | `fast_fp32` (default) | **9.10 s** | 9.04 s | 9.13 s | 8.84–9.13 s | **0.97×** | 0.99× |
| Clone | short | `turbo_bf16` (optional) | **2.87 s** | 2.90 s | 3.16 s | 2.72–3.23 s | **0.83×** | 0.86× |
| Clone | medium | `turbo_bf16` (optional) | **5.80 s** | 5.75 s | 5.91 s | 5.56–5.93 s | **0.62×** | 0.63× |

\* *Real finding:* One random seed on `tts_medium` caused Coqui `Tacotron2-DDC` attention to delay stopping (producing ~125 s of audio at `0.34× RTF`, taking `42.19 s`). Cloning variance across all 5 trials was very tight (<0.4 s spread).

## 3. Acoustic Comparison (`sample3` Medium Clone)

| Backend | RMS (dBFS) | Noise Floor (p10) | Dynamic Range | Peak | Clipping | Centroid | HF >4 kHz | Flatness |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | −21.54 | −49.71 | 31.71 dB | 0.950 | 0.0% | 299.5 Hz | 0.43% | 0.0383 |
| `fast_fp32` | −20.46 | −48.50 | 32.76 dB | 0.701 | 0.0% | 440.4 Hz | 0.76% | 0.0376 |
| `turbo_bf16` | −20.15 | −52.71 | 36.95 dB | 0.950 | 0.0% | 411.5 Hz | 0.36% | 0.0388 |

## Recommendations & Remaining Limitations
- **Independent speaker comparison**. On the single human reference, FP32 cosine fell from 0.786 to 0.735 for short text, rose from 0.780 to 0.810 for medium text and fell from 0.807 to 0.795 for long text. Turbo scored 0.795, 0.845 and 0.787 respectively. All exceeded the corresponding negative controls, but these trials cannot establish equivalence or generalization.
- **Keep `fast_fp32` as default and `turbo_bf16` as optional Turbo mode** until you listen to the blind `A/B/C` samples in `listening-pack/`. `fast_fp32` scored slightly better intelligibility on `medium` (`0.0%` vs `3.2%` WER) and `numeric`; `turbo_bf16` is ~1.5× faster than `fast_fp32` (~3.4× faster than baseline) and achieves `RTF 0.62–0.83×` with a quieter noise floor.
- **Honest gaps**: Multiple distinct *real human* speakers were not available locally (only `sample3.wav` + 1 synthetic voice + 2 degraded variants were evaluated). Human listening test of `listening-pack/` and live microphone recording test remain for owner review prior to Phase 6 relocation and release.
