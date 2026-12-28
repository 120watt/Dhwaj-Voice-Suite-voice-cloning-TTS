# Dhwaj browser editor review

## Findings from the previous UI and changes

| Issue | Editor behaviour |
|---|---|
| Logo, runtime badges and hardware details competed with the editor | Wave mark and wordmark, icon buttons for theme and menu, labelled lightning button for prewarm |
| Mode and voice selection looked like configuration fields | Two direct mode buttons and a searchable Coqui picker with sample preview and explicit download confirmation |
| Speaker choices depended on model state | Prewarm a multi-speaker voice to populate the speaker list |
| Advanced controls and blank diagnostics consumed the first screen | Settings expand on request. Output appears after a successful render. Timings and history expand separately |
| Chrome recording format depended on browser and decoder support | Browser decodes the recording, mixes to mono and writes PCM16 WAV at 24 kHz. The engine checks duration and silence before cloning |
| Recording lacked elapsed time and obvious stop feedback | Red indicator, elapsed time, labelled stop, automatic stop near 60 seconds, preview and remove |
| Upload requirements were unclear | WAV, 1–60 seconds, up to 32 MiB. Prefer 5–15 s of clear speech. Quality feedback describes the converted input |
| Old consent could be ambiguous after changing samples | Each replacement clears consent. Both UI and server require permission for cloning |
| Separate player controls and analysis competed for space | Seekable waveform and keyboard slider, playback clock, WAV download and reference/output switch |
| Session boundaries were unclear | Reload or reset clears the editor and browser history of up to 12 renders. Download before leaving. The engine retains loaded models and a separate embedding cache. Clear embeddings from the menu |
| Narrow screens had too many simultaneous controls | Single column with wrapping controls and stacked settings. Text labels and accessible names supplement icons |

## Implementation and limitations

The Windows launcher now serves local HTML, CSS and JavaScript through FastAPI on loopback. No new packages. It accepts bounded audio data instead of client file paths. A private temporary reference file is removed when the cloning call returns. One inference task runs at a time. Cancel is cooperative. Reload can leave inference running until it finishes.

Open Advanced analysis below a generated clip or from the Studio menu for mel spectrograms, waveforms, latency bars and audio metrics. Cloning also compares speaker embeddings and plots PCA once three points are available. Repeat references count once. Cosine is an encoder diagnostic. Engine diagnostics and refresh are under the menu. Prewarm displays elapsed time and completion or failure. Start-Analysis.cmd keeps the legacy interface available separately. Do not expose either server publicly.

## Checks and handoff

- Headless Chrome with simulated microphone: recording timer, conversion, cloning and rendered output. Default cached TTS generation, playback control, WAV download signature and reload reset checked.
- Stereo WAV upload, permission guard, removal and menu reset checked. No horizontal page overflow observed at 320, 375, 390, 768 and 1366 px.
- Browser audio unit tests cover malformed, silent, out-of-range and boundary lengths.
- Before release, verify a physical microphone and real permission denial, listen to both modes, check 60 s recording on a slow device, test cancellation during generation and multi-tab contention. Check additional models individually, especially speaker switching and download failures. Only default TTS generation was exercised. Compare the new editor and legacy analysis launcher on the relocated installation.
- Keep the old checkout until private listening samples, ignored notes and any extra caches have been backed up and the destination passes QA.
