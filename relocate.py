"""Transfer committed source and verified local model files to a fresh checkout."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from setup_models import ROOT, digest


def run(*args, cwd=ROOT):
    subprocess.run(args, cwd=cwd, check=True)


def clean(folder):
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=folder).strip():
        raise SystemExit(f"Review uncommitted changes in {folder} before continuing.")


def move_copy(dest):
    dest = dest.resolve()
    if dest.exists() or dest.is_relative_to(ROOT):
        raise SystemExit(f"Choose a new destination outside the source folder: {dest}")
    clean(ROOT)
    assets = json.loads((ROOT / "model-checksums.json").read_text())
    for name, expected in assets.items():
        path = (ROOT / name).resolve()
        if not (path.is_relative_to(ROOT / "models/default") or path.is_relative_to(ROOT / "dhwaj-weights/tts")):
            raise SystemExit(f"Unexpected asset path: {name}")
        if not path.is_file() or digest(path) != expected:
            raise SystemExit(f"Missing or changed asset: {name}")
    branch = subprocess.check_output(["git","symbolic-ref","HEAD"], cwd=ROOT, text=True).strip()
    with tempfile.TemporaryDirectory() as temporary:
        bundle = Path(temporary) / "studio.bundle"
        run("git", "bundle", "create", bundle, "HEAD", branch)
        run("git", "clone", "--", bundle, dest)
    if subprocess.check_output(["git","rev-parse","HEAD"], cwd=dest) != subprocess.check_output(["git","rev-parse","HEAD"], cwd=ROOT):
        raise SystemExit("Destination commit mismatch.")
    run("git", "remote", "remove", "origin", cwd=dest)
    for name in assets:
        target = dest / name
        target.parent.mkdir(exist_ok=True, parents=True)
        with (ROOT / name).open("rb") as src, target.open("xb") as dst:
            shutil.copyfileobj(src, dst)
    os.environ["DHWAJ_MODELS"] = str(dest / "models/default")
    os.environ["TTS_HOME"] = str(dest / "dhwaj-weights")
    run("cmd.exe", "/d", "/c", "Setup-Studio.cmd", cwd=dest)
    run(dest / ".venv/Scripts/python.exe", "-B", "setup_models.py", cwd=dest)
    clean(dest)
    print("Verified destination:", dest)


if __name__ == "__main__":
    move_copy(Path(sys.argv[1]))
