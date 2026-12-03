"""Run the complete IBSD reproduction pipeline sequentially."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PYTHON = sys.executable


def run(name: str, *arguments: str) -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[variable] = "1"
    command = [PYTHON, "-B", str(ROOT / "workflows" / name), *arguments]
    print("Running:", " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, env=env, check=True)


def main(workers: int) -> None:
    started = time.time()
    run("run_post_jasa_models12_full.py", "--replications", "200", "--workers", str(workers))
    run("run_post_jasa_model3_full.py")
    run("run_post_jasa_model4_full.py")
    run("summarize_post_jasa_definitive_full.py")
    run("run_fashion_upper_body_full.py")
    run("generate_fashion_figure5.py")
    run("build_paper_figures.py")
    run("verify_reproduction.py")
    manifest = {
        "status": "complete",
        "master_seed": 2026,
        "simulation_replications_per_condition": 200,
        "fashion_paired_draws": 30,
        "elapsed_seconds": time.time() - started,
        "python": sys.version,
    }
    output = ROOT / "paper_outputs"
    output.mkdir(parents=True, exist_ok=True)
    (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4, help="parallel workers for Models 1--2")
    args = parser.parse_args()
    main(args.workers)
