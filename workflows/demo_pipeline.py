"""Fast end-to-end check of every numerical study in the package."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable


def run_script(name: str) -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    subprocess.run([PYTHON, "-B", str(ROOT / "workflows" / name)], cwd=ROOT, env=env, check=True)


def main() -> None:
    run_script("smoke_post_jasa_definitive_protocol.py")

    from workflows import run_fashion_upper_body_full as fashion
    fashion.N_DRAWS = 1
    fashion.OUTPUT = ROOT / "results" / "demo" / "fashion"
    fashion.main()

    manifest = {
        "status": "complete",
        "master_seed": 2026,
        "simulation_replications": 2,
        "fashion_draws": 1,
        "studies": ["Models 1--2", "Model 3", "Model 4", "Fashion-MNIST"],
    }
    (ROOT / "results" / "demo" / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
