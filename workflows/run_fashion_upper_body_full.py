"""Run the frozen 30-draw Fashion-MNIST upper-body comparison.

The four reported methods are C-IBSD, F-IBSD, a raw-pixel RBF SVM with fixed
C=1 and gamma=0.25/p, and the fixed compact CNN. The script checkpoints after
every completed fit and can be resumed safely.
"""

from __future__ import annotations

import csv
import json
import sys
from itertools import combinations
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(PROJECT_ROOT / "src"),
]

import numpy as np

from ibsdcode.baselines import RawPixelSVMClassifier
from ibsdcode.benchmark_search import BenchmarkSearchConfig, load_fashion_benchmark
from ibsdcode.definitive_protocol import (
    MASTER_SEED,
    evaluate_models12_method,
    fit_models12_method,
    replication_seeds,
)
from ibsdcode.realdata import balanced_subsample


CLASS_NAMES = {0: "T-shirt/top", 2: "Pullover", 4: "Coat", 6: "Shirt"}
TASKS = tuple(combinations(CLASS_NAMES, 2))
METHODS = ("C-IBSD", "F-IBSD", "SVM", "CNN")
METHOD_SEED_OFFSETS = {"C-IBSD": 0, "F-IBSD": 1009, "SVM": 4036, "CNN": 7063}
N_DRAWS = 30
N_TRAIN_PER_CLASS = 10
DATA = PROJECT_ROOT / "data" / "fashion-mnist"
OUTPUT = PROJECT_ROOT / "results" / "post_jasa_fashion_upper_body_full"


def pair_data(
    split: tuple[np.ndarray, np.ndarray], task: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray]:
    images, labels = split
    selected = np.isin(labels, task)
    return images[selected].copy(), (labels[selected] == task[1]).astype(np.int64)


def task_name(task: tuple[int, int]) -> str:
    return f"{CLASS_NAMES[task[0]]}--{CLASS_NAMES[task[1]]}"


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    fields = sorted({field for row in rows for field in row})
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def read_checkpoint(path: Path) -> list[dict[str, object]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def standard_error(values: np.ndarray) -> float:
    if values.size < 2:
        return float("nan")
    return float(np.std(values, ddof=1) / np.sqrt(values.size))


def fit_method(
    method: str, X: np.ndarray, y: np.ndarray, seed: int
) -> tuple[object, dict[str, object]]:
    if method != "SVM":
        return fit_models12_method(method, X, y, seed=seed)
    n_pixels = int(np.prod(X.shape[1:]))
    estimator = RawPixelSVMClassifier(
        C=1.0,
        gamma=0.25 / n_pixels,
        calibrate_probabilities=False,
        random_state=seed,
    ).fit(X, y)
    return estimator, {
        "selected": "fixed:C=1,gamma=0.25/p",
        "rule": "fixed",
    }


def summarize(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    summaries: list[dict[str, object]] = []
    for task in (task_name(value) for value in TASKS):
        for method in METHODS:
            selected = [
                row
                for row in rows
                if row["task"] == task
                and row["method"] == method
                and row["status"] == "ok"
            ]
            accuracy = np.asarray(
                [float(row["balanced_accuracy"]) for row in selected]
            )
            summaries.append(
                {
                    "task": task,
                    "method": method,
                    "n_draws": len(selected),
                    "mean_balanced_accuracy": float(np.mean(accuracy)),
                    "se_balanced_accuracy": standard_error(accuracy),
                    "convergence_rate": float(
                        np.mean(
                            [str(row["converged"]).lower() == "true" for row in selected]
                        )
                    ),
                }
            )
    return summaries


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    config = BenchmarkSearchConfig()
    splits, _ = load_fashion_benchmark(config, DATA)
    draw_seeds = replication_seeds(N_DRAWS)
    protocol = {
        "protocol_version": "post-jasa-fashion-upper-body-full-v1",
        "master_seed": MASTER_SEED,
        "draw_seeds": draw_seeds,
        "classes": CLASS_NAMES,
        "tasks": [task_name(task) for task in TASKS],
        "methods": METHODS,
        "n_draws": N_DRAWS,
        "n_train_per_class": N_TRAIN_PER_CLASS,
        "test_split": "fixed official Fashion-MNIST test split; 1000 images per class",
        "svm": "raw standardized pixels; fixed C=1; fixed gamma=0.25/p; uncalibrated",
        "task_selection": "all unordered pairs in the prespecified upper-body cluster",
    }
    (OUTPUT / "protocol.json").write_text(
        json.dumps(protocol, indent=2) + "\n", encoding="utf-8"
    )

    checkpoint = OUTPUT / "rows.csv"
    rows = read_checkpoint(checkpoint)
    completed = {
        (str(row["task"]), int(row["draw"]), str(row["method"])) for row in rows
    }

    for task_index, task in enumerate(TASKS, start=1):
        train_pool = pair_data(splits["train"], task)
        X_test, y_test = pair_data(splits["test"], task)
        for draw, data_seed in enumerate(draw_seeds, start=1):
            X_train, y_train = balanced_subsample(
                *train_pool, N_TRAIN_PER_CLASS, data_seed
            )
            for method in METHODS:
                key = (task_name(task), draw, method)
                if key in completed:
                    continue
                fit_seed = int(data_seed + METHOD_SEED_OFFSETS[method])
                try:
                    estimator, tuning = fit_method(
                        method, X_train, y_train, fit_seed
                    )
                    metrics = evaluate_models12_method(
                        method, estimator, X_test, y_test
                    )
                    row: dict[str, object] = {
                        "task": task_name(task),
                        "class_0": CLASS_NAMES[task[0]],
                        "class_1": CLASS_NAMES[task[1]],
                        "draw": draw,
                        "data_seed": data_seed,
                        "fit_seed": fit_seed,
                        "method": method,
                        "selected": tuning["selected"],
                        "status": "ok",
                        **metrics,
                    }
                except Exception as error:
                    row = {
                        "task": task_name(task),
                        "class_0": CLASS_NAMES[task[0]],
                        "class_1": CLASS_NAMES[task[1]],
                        "draw": draw,
                        "data_seed": data_seed,
                        "fit_seed": fit_seed,
                        "method": method,
                        "status": "failed",
                        "error": f"{type(error).__name__}: {error}",
                    }
                rows.append(row)
                completed.add(key)
                write_csv(checkpoint, rows)
            print(
                f"task={task_index}/{len(TASKS)} {task_name(task)} "
                f"draw={draw}/{N_DRAWS}",
                flush=True,
            )

    summaries = summarize(rows)
    write_csv(OUTPUT / "task_summary.csv", summaries)
    expected = len(TASKS) * N_DRAWS * len(METHODS)
    keys = [(row["task"], int(row["draw"]), row["method"]) for row in rows]
    audit = {
        "status": "complete"
        if len(rows) == expected
        and len(set(keys)) == expected
        and all(row["status"] == "ok" for row in rows)
        else "failed",
        "expected_rows": expected,
        "observed_rows": len(rows),
        "duplicate_keys": len(keys) - len(set(keys)),
        "failed_fits": sum(row["status"] != "ok" for row in rows),
    }
    (OUTPUT / "audit.json").write_text(
        json.dumps(audit, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
