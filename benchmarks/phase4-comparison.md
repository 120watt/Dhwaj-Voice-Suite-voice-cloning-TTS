# Dhwaj Voice Studio — Phase 4 Performance & Quality Comparison

Date: 2026-12-28 (local). Hardware: AMD Ryzen AI 9 HX 370 (12 physical / 24 logical cores), 23.12 GiB usable RAM, PyTorch 2.6.0+cpu, 4 inference threads, 1 interop thread. All runs used the same scripts, seeds, local checkpoints, and 4.8185 s reference audio (`sample3.wav`, kept local).

Baseline directory [cpu-baseline](cpu-baseline/) was preserved untouched.

## Summary of Changes
1. **Scoped `torch.backends.mkldnn.flags(enabled=False)` for Coqui TTS only**: Reduced observed RSS growth and improved warm TTS latency by about 2.2–2.7× on these scripts. The samples alone cannot establish an unbounded leak. Kept oneDNN enabled for voice cloning so AVX-512 BF16 kernels remain fast.
2. **Compiled `FastWaveRNN` TorchScript backend (`vocoder/fast_wavernn.py`)**: Precomputes static conditioning projections (`mel`, `a1..a4`) once before the autoregressive loop, eliminates per-sample `nn.Module` / `Categorical` overhead via TorchScript and inverse-CDF sampling, and uses `target=3000, overlap=400` to raise batch size and cut sequential steps.
   - `fast_fp32` (default): FP32 weights and arithmetic (regression test requires logit `max_abs_diff < 5e-4` across random steps).
   - `turbo_bf16` (optional): BF16 hidden/recurrent matmuls with FP32 `fc3` output logits.
   - `baseline`: original upstream `WaveRNN.generate()` preserved verbatim for A/B comparison.
3. **Correctness & inference hygiene**: Added `torch.no_grad()` / `torch.inference_mode()` to `Tacotron.generate()`, `Synthesizer.synthesize_spectrograms()`, `SpeakerEncoder.embed_frames_batch()`, and TTS calls; removed `self.train()` resets after inference; guarded empty-mel trimming; replaced removed `np.complex` with `complex`.
4. **Long-text chunking, preprocessing & caching**: `audio_utils.py` adds typography/percent normalization, `pysbd`-backed sentence/paragraph chunking (`>280` chars or `\n\n`, `max_chars=300`) with natural pauses and micro-fades, conservative reference cleanup (DC removal + 60 Hz high-pass), bounded LRU SHA256 embedding cache (8 entries, memory-only), and peak headroom limiting (`0.95`).

## Matched CPU Benchmark (4 threads)

Warm figures are medians of 3 trials (except `long`, 1 trial). Cold figures are first request per mode in the same fresh process (TTS first, clone second).

| Workload | Baseline | `fast_fp32` (default) | `turbo_bf16` (optional) |
|---|---:|---:|---:|
| TTS short (first) | 63.32 s (`RTF 13.70`) | **11.16 s** (`RTF 2.42`) | **10.99 s** (`RTF 2.38`) |
| TTS short (warm) | 3.08 s (`RTF 0.68`) | **1.42 s** (`RTF 0.32`, 2.2×) | **1.37 s** (`RTF 0.29`, 2.2×) |
| TTS medium (warm) | 10.54 s (`RTF 0.72`) | **4.60 s** (`RTF 0.31`, 2.3×) | **4.49 s** (`RTF 0.31`, 2.3×) |
| TTS long (warm) | 27.27 s (`RTF 0.81`) | **10.42 s** (`RTF 0.31`, 2.6×) | **10.25 s** (`RTF 0.31`, 2.7×) |
| TTS + FX (+2 st, 1.15×) | 8.41 s (`RTF 1.88`) | **1.98 s** (`RTF 0.44`, 4.2×) | **1.88 s** (`RTF 0.42`, 4.5×) |
| Clone short (first) | 21.73 s (`RTF 6.56`) | **5.74 s** (`RTF 1.73`, 3.8×) | **4.29 s** (`RTF 1.29`, 5.1×) |
| Clone short (warm) | 10.72 s (`RTF 3.01`) | **4.33 s** (`RTF 1.23`, 2.5×) | **2.87 s** (`RTF 0.83`, 3.7×) |
| Clone medium (warm) | 19.79 s (`RTF 2.11`) | **9.31 s** (`RTF 0.98`, 2.1×) | **5.80 s** (`RTF 0.62`, 3.4×) |
| Clone long (warm, 2 chunks) | 36.92 s (`RTF 1.73`) | **20.52 s** (`RTF 0.96`, 1.8×) | **12.84 s** (`RTF 0.60`, 2.9×) |
| Clone + FX (+2 st, 1.15×) | 14.28 s (`RTF 4.35`) | **4.33 s** (`RTF 1.37`, 3.3×) | **3.01 s** (`RTF 0.95`, 4.7×) |
| Warm WaveRNN stage (3.65 s, 4t) | 9.06 s | **3.77 s** (2.4×) | **2.33 s** (3.9×) |
| Peak sampled RSS | 5690.4 MiB | **5162.3 MiB** (-9.3%) | **3788.1 MiB** (-33.4%) |
| Final RSS | 3596.9 MiB | **1323.0 MiB** (-63.2%) | **1431.1 MiB** (-60.2%) |
| Clone speaker cosine (unmod.) | 0.850–0.906 | 0.834–0.912 | 0.833–0.914 |
| Clone + FX speaker cosine | 0.578 | 0.612 | 0.652 |
| Near-full-scale clipping (≥0.999) | 0.000% | 0.000% | 0.000% |

Note on TTS cold start: the 63.32 s → 11.16 s drop may reflect both avoiding oneDNN primitive compilation on the first TTS call and warm OS filesystem caching for `import TTS.api`.

## Memory Stability Check (10 Varied-Length TTS Calls)
- `phase4-fast-fp32`: RSS went `1768.8 -> 1306.3 MiB` (`-462.5 MiB` total after earlier cloning peak released), per-iteration median **`+0.98 MiB`**, max **`+2.30 MiB`**.

## Thread Screening (Warm 3.65 s Clone)
- `baseline`: `1t=18.11s`, `2t=17.06s`, **`4t=9.75s`**, `8t=10.91s`
- `fast_fp32`: `1t=9.35s`, `2t=7.76s`, **`4t=4.42s`**, `8t=4.94s`
- `turbo_bf16`: `1t=5.14s`, `2t=3.73s`, **`4t=2.94s`**, `8t=3.59s`

Four threads were fastest in this screening. The two optimized columns use the same TTS path. The backend selection affects cloning only.

## Audio Checks & Limitations
- The [baseline](cpu-baseline/metrics.json), [FP32](phase4-fast-fp32/metrics.json) and [BF16](phase4-turbo-bf16/metrics.json) runs cover one reference voice and one cached TTS voice. Speaker cosine uses the conditioning encoder.
- See the [independent evaluation](phase5b-eval/README.md) for transcription, numeric prompts, acoustic measurements and WavLM-SV comparisons. Separate exploratory cleanup and spectral probes are omitted because their raw measurements are absent from these reports.
