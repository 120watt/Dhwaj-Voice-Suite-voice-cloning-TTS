# Dhwaj Voice Studio — Dependency & Security Review

Date: 2026-12-28 (local). Scope: locked runtime environment ([studio.lock.txt](studio.lock.txt)) used for Phase 5 local Studio.

## Key Finding: `gradio==3.23.0`
- **Known advisory (`CVE-2023-51449`)**: Gradio versions prior to `3.33.0` (and `4.x` prior to `4.11.0`) contain path traversal / arbitrary local file read and SSRF vulnerabilities in `/file` handling if exposed to untrusted clients or public networks.
- **Current local mitigations enforced in `studio.py`**:
  1. Server binds strictly to `127.0.0.1` (`share=False` hardcoded; never exposed to LAN or Gradio tunnel).
  2. `file_directories=[str(SESSION_DIR)]` restricts served paths to the session-scoped temp folder.
  3. All dynamic text, warnings, model names, and download filenames injected into `gr.HTML` are escaped via `html.escape()` (covered by `tests/test_studio_ui.py::test_html_escaping_blocks_xss`).
  4. Download filenames are sanitized to ASCII `[a-z0-9-]`.
  5. Session history is bounded (`MAX_HISTORY = 12`) and temp WAVs are auto-deleted on eviction, manual delete, and process exit (`atexit`).
  6. Gradio analytics are disabled (`GRADIO_ANALYTICS_ENABLED=False`).
- **Recommended pre-public-release upgrade**: Before exposing the app beyond localhost (or for a production deployment), test upgrading Gradio to a patched release (`>=4.11.0` or current `5.x`) in a **separate virtual environment** against `coqui-tts`, `pydantic`, and `fastapi` constraints. Do **not** upgrade blindly in the locked `.dh-tts` environment.

## Other Security Notes
- **`torch.load` checkpoint deserialization (`encoder.pt`, `synthesizer.pt`, `vocoder.pt`)**: Upstream CorentinJ loaders use standard `torch.load` (pickle-based). Only load trusted, checksum-verified local checkpoints; do not load untrusted user-supplied `.pt` files.
- **Local privacy & consent**: Reference recordings stay local, embeddings are cached only in RAM (LRU max 8, SHA256-keyed, clearable via UI), and voice cloning requires explicit consent on every session.
- **Dependency hygiene**: `uv pip check` reports all 156 installed packages compatible. Note `pydantic==1.10.27` is pinned by Gradio `3.23.0` + `spacy==3.7.5` / `coqui-tts==0.24.3`.
