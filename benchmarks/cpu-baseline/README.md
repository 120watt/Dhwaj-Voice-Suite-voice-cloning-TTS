# Dhwaj CPU performance baseline

Date: 2026-12-28 (local time). Ryzen AI 9 HX 370 (12 cores / 24 logical processors), 23.12 GiB usable memory. PyTorch 2.6.0 CPU, four inference threads, one interop thread. Existing local weights, no download time. Reference recording: 4.8185 seconds. TTS: English LJSpeech Tacotron2 DDC. Clone: SV2TTS + WaveRNN. All audio stayed local.

## Inference results

Warm values are medians of three trials, except long text (one trial). RTF = wall-clock latency / generated seconds. First requests are in the same process, TTS first, clone second, so the two initial calls are not independently cold process startups.

| Engine | Script | Words | Latency (s) | Audio (s) | Median RTF |
|---|---|---:|---:|---:|---:|
| TTS | First short | 9 | 63.32 | 4.62 | 13.70 |
| TTS | Short | 9 | 3.08 | 4.63 | 0.68 |
| TTS | Medium | 31 | 10.54 | 14.58 | 0.72 |
| TTS | Long | 77 | 27.27 | 33.49 | 0.81 |
| Cloning | First short | 9 | 21.73 | 3.31 | 6.56 |
| Cloning | Short | 9 | 10.72 | 3.52 | 3.01 |
| Cloning | Medium | 31 | 19.79 | 9.36 | 2.11 |
| Cloning | Long | 77 | 36.92 | 21.36 | 1.73 |

18/18 audio-generation calls returned finite, non-silent audio. Zero near-full-scale samples across all outputs (threshold 0.999). Empty text and missing consent rejected. Peak sampled process RSS 5690.45 MiB (5.56 GiB), final RSS 3596.91 MiB. TTS RSS increased across repeated tests; this requires investigation but does not establish a leak. Both model caches missed once each. TTS+FX took 8.41 s; cloning+FX took 14.28 s (includes pitch +2 semitones, speed 1.15x).

## Speaker similarity

Unmodified cloned speech had cosine similarity 0.850-0.906 to the provided reference. Regular TTS had 0.454-0.547. The FX clone scored about 0.58. The evaluator is the same speaker encoder used for cloning, so these are diagnostic scores on one reference voice, not independent human similarity or accuracy rates. See the [later transcription evaluation](../phase5b-eval/README.md). Listening review remains separate.

## CPU profiling

Single warm same-seed trial per thread count, same short script, 3.65 seconds of audio. Run after the baseline in a separate process.

| CPU threads | Latency (s) | RTF | WaveRNN (s) |
|---:|---:|---:|---:|
| 1 | 18.11 | 4.96 | 17.40 |
| 2 | 17.06 | 4.67 | 16.36 |
| 4 | 9.75 | 2.67 | 9.06 |
| 8 | 10.91 | 2.99 | 10.09 |

Four-thread stage profile: preprocessing 0.004 s, speaker encoding 0.012 s, synthesizer 0.672 s, WaveRNN 9.058 s (~93% of wall-clock). Four threads were fastest in this small screening.

## Follow-up

Prioritize memory profiling and inference prewarming. Evaluate a faster compatible vocoder, preserve the original output as a comparison, and compare full-script transcription quality and independent speaker similarity across several authorized samples. Benchmark the front-end request path and additional TTS voices before release. No release or core engine changes were made during this baseline.

Raw metrics are in this directory. Audio samples are excluded. Repeat using benchmark.py and profile_clone.py with the local model and cache environment variables set as in Start-Studio.cmd.
