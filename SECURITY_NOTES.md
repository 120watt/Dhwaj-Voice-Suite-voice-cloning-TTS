# Security and privacy

Dhwaj Studio is a single-user desktop application. Run it on a trusted Windows account. Do not expose either launcher through a tunnel, shared proxy or LAN. Neither server authenticates users.

## Default browser editor

[webstudio.py](webstudio.py) binds FastAPI to 127.0.0.1. It checks the host, requires a matching origin and a Studio header for POST requests, limits declared request sizes and serves static files from `web/`. These checks do not isolate other processes on the same machine.

Cloning requires permission and accepts audio data instead of a client-supplied path. Reference WAVs use a temporary directory during inference. Abrupt termination can leave temporary files. Browser history clears on reload, while the engine keeps up to eight reference embeddings in memory across tabs. Clear embeddings from the Studio menu or stop the server. Downloaded WAVs remain on disk.

Use only trusted model sources. Checkpoints may be deserialized by PyTorch. Compare the seven local baseline files with [the manifest](model-checksums.json) using `.\.venv\Scripts\python.exe setup_models.py`. These hashes cannot authenticate the original publisher or verify optional catalog models.

## Legacy analysis launcher

`Start-Analysis.cmd` runs Gradio 3.23.0, affected by [CVE-2023-51449](https://github.com/advisories/GHSA-6qm2-wpxq-7qh2) involving file traversal and server-side request forgery. Prefer the default FastAPI editor. The legacy server uses loopback, disables public sharing and configures a session directory. These settings do not patch Gradio. Avoid running it with untrusted clients or content.

The [runtime lock](studio.lock.txt) preserves tested compatibility. Dependency checks do not certify security. Test any Gradio upgrade together with FastAPI, Pydantic and Coqui before changing the lock.
