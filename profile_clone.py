"""Warm cloning stage profiler. Same seed/script/reference per thread count and backend."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from engines import DEFAULT_VOCODER_BACKEND, VOCODER_BACKENDS, clear_embedding_cache, clone_models, generate_with_meta


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--backend", choices=VOCODER_BACKENDS, default=DEFAULT_VOCODER_BACKEND)
    p.add_argument("--threads", type=int, nargs="+", default=[4, 1, 2, 8])
    args = p.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    clone_models()
    text = "Hello, welcome to our local artificial intelligence voice studio."
    # Warm models and TorchScript compilation before timing.
    generate_with_meta(text, reference=args.reference, consent=True, vocoder_backend=args.backend)

    results = []
    for n in args.threads:
        torch.set_num_threads(n)
        torch.manual_seed(43)
        np.random.seed(43)
        clear_embedding_cache()
        rate, wave, meta = generate_with_meta(
            text, reference=args.reference, consent=True, vocoder_backend=args.backend
        )
        result = {
            "backend": args.backend,
            "threads": n,
            "latency_s": meta["latency_s"],
            "audio_s": meta["audio_s"],
            "rtf": meta["rtf"],
            "stages_s": meta["stages_s"],
        }
        results.append(result)
        args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print("PROFILE", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
