"""Exchange matrices and results with the isolated Pertpy runtime."""

from importlib.util import find_spec
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd


def uv_command():
    path = shutil.which("uv")
    if path:
        return [path]
    return [sys.executable, "-m", "uv"] if find_spec("uv") else []


def run_analysis(task, arrays, progress, *, jax=False, **options):
    launcher = uv_command()
    if not launcher:
        raise RuntimeError("Install uv to run Pertpy.")
    requirement = "pertpy[jax]==1.5.1" if jax else "pertpy==1.5.1"
    with TemporaryDirectory(prefix="scmm-pertpy-") as directory:
        folder = Path(directory)
        np.savez(folder / "input.npz", **arrays)
        (folder / "options.json").write_text(json.dumps(dict(task=task, **options)), encoding="utf-8")
        progress(0.25, "运行 Pertpy")
        result = subprocess.run(
            [
                *launcher,
                "run",
                "--no-project",
                "--python",
                "3.13",
                "--with",
                requirement,
                "python",
                "-m",
                "scmm_pertpy.worker",
                directory,
            ],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
        )
        if result.returncode:
            raise RuntimeError(result.stderr.strip()[-4500:] or result.stdout.strip()[-4500:])
        progress(0.9, "读取 Pertpy 结果")
        payload = {}
        for file in folder.glob("*.json"):
            if file.name != "options.json":
                payload[file.stem] = pd.DataFrame(**json.loads(file.read_text(encoding="utf-8")))
        if (folder / "coordinates.npy").exists():
            payload["coordinates"] = np.load(folder / "coordinates.npy", allow_pickle=False)
        return payload
