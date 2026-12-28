"""Check the seven local baseline assets without loading model code."""
import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify(allow_missing=False):
    clone = Path(os.environ.get("DHWAJ_MODELS") or ROOT / "models/default")
    tts = Path(os.environ.get("TTS_HOME") or ROOT / "dhwaj-weights")
    failed = False
    for name, expected in json.loads((ROOT / "model-checksums.json").read_text()).items():
        path = clone / Path(name).name if name.startswith("models/") else tts / name.split("/", 1)[1]
        if not path.is_file():
            print("MISSING", path)
            failed |= not allow_missing
        elif digest(path) != expected:
            print("MISMATCH", path)
            failed = True
        else:
            print("OK", name)
    return int(failed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-missing", action="store_true")
    raise SystemExit(verify(parser.parse_args().allow_missing))
