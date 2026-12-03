"""Checkpointed 200-replication run for post-JASA Simulation Models 1--2."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(PROJECT_ROOT / "src"),
]

import numpy as np

from ibsdcode.definitive_protocol import (
    MASTER_SEED,
    MODELS12_METHODS,
    SAMPLE_SIZES,
    evaluate_models12_method,
    fit_models12_method,
    replication_seeds,
)
from ibsdcode.simulations import generate_coefficient_simulation


OUTPUT = PROJECT_ROOT / "results" / "post_jasa_definitive_full" / "models12"
MODELS = (("grouped", "Model 1"), ("continuous", "Model 2"))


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


def read_csv(path: Path) -> list[dict[str, object]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def summarize(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for _, model in MODELS:
        for n_train in SAMPLE_SIZES:
            for method in MODELS12_METHODS:
                selected = [
                    row
                    for row in rows
                    if row["model"] == model
                    and int(row["n_train_per_class"]) == n_train
                    and row["method"] == method
                    and row["status"] == "ok"
                ]
                accuracy = np.asarray(
                    [float(row["balanced_accuracy"]) for row in selected]
                )
                n_groups = np.asarray(
                    [float(row["n_groups"]) for row in selected if str(row.get("n_groups", "")) not in {"", "nan"}]
                )
                output.append(
                    {
                        "model": model,
                        "n_train_per_class": n_train,
                        "method": method,
                        "n_replications": len(selected),
                        "mean_balanced_accuracy": float(np.mean(accuracy)),
                        "se_balanced_accuracy": float(
                            np.std(accuracy, ddof=1) / np.sqrt(accuracy.size)
                        ),
                        "mean_n_groups": float(np.mean(n_groups)) if n_groups.size else "",
                        "se_n_groups": float(
                            np.std(n_groups, ddof=1) / np.sqrt(n_groups.size)
                        ) if n_groups.size > 1 else "",
                        "convergence_rate": float(
                            np.mean(
                                [str(row["converged"]).lower() == "true" for row in selected]
                            )
                        ),
                    }
                )
    return output


def audit(rows: list[dict[str, object]], n_replications: int) -> dict[str, object]:
    expected = len(MODELS) * len(SAMPLE_SIZES) * n_replications * len(MODELS12_METHODS)
    keys = [
        (
            row["model"],
            int(row["n_train_per_class"]),
            int(row["repetition"]),
            row["method"],
        )
        for row in rows
    ]
    failed = sum(row["status"] != "ok" for row in rows)
    return {
        "status": "complete"
        if len(rows) == expected and len(set(keys)) == expected and failed == 0
        else "incomplete",
        "expected_rows": expected,
        "observed_rows": len(rows),
        "duplicate_keys": len(keys) - len(set(keys)),
        "failed_fits": failed,
    }


def run_cell(
    n_train: int,
    repetition: int,
    seed: int,
    scenario: str,
    model: str,
    methods: tuple[str, ...],
) -> list[dict[str, object]]:
    """Fit the requested methods for one paired design cell."""

    dataset = generate_coefficient_simulation(
        seed=seed,
        n_train_per_class=n_train,
        n_test_per_class=250,
        image_shape=(16, 16),
        n_levels=4,
        scenario=scenario,
        basis_strategy="hierarchical",
    )
    output: list[dict[str, object]] = []
    for method in methods:
        method_index = MODELS12_METHODS.index(method)
        fit_seed = int(seed + 1009 * method_index)
        try:
            estimator, tuning = fit_models12_method(
                method, dataset.X_train, dataset.y_train, seed=fit_seed
            )
            metrics = evaluate_models12_method(
                method,
                estimator,
                dataset.X_tests["clean"],
                dataset.y_test,
            )
            row: dict[str, object] = {
                "model": model,
                "scenario": scenario,
                "n_train_per_class": n_train,
                "repetition": repetition,
                "data_seed": seed,
                "fit_seed": fit_seed,
                "method": method,
                "status": "ok",
                "selected": tuning["selected"],
                **metrics,
            }
        except Exception as error:
            row = {
                "model": model,
                "scenario": scenario,
                "n_train_per_class": n_train,
                "repetition": repetition,
                "data_seed": seed,
                "fit_seed": fit_seed,
                "method": method,
                "status": "failed",
                "error": f"{type(error).__name__}: {error}",
            }
        output.append(row)
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replications", type=int, default=200)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.replications < 1 or args.replications > 200:
        raise ValueError("replications must be between 1 and 200")
    if args.workers < 1:
        raise ValueError("workers must be positive")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    seeds = replication_seeds(args.replications)
    protocol = {
        "protocol_version": "post-jasa-models12-full-v1",
        "master_seed": MASTER_SEED,
        "n_replications": args.replications,
        "replication_seeds": seeds,
        "sample_sizes_per_class": SAMPLE_SIZES,
        "models": [model for _, model in MODELS],
        "methods": MODELS12_METHODS,
        "n_test_per_class": 250,
        "image_shape": [16, 16],
        "n_levels": 4,
        "basis_strategy": "hierarchical",
    }
    (OUTPUT / "protocol.json").write_text(
        json.dumps(protocol, indent=2) + "\n", encoding="utf-8"
    )

    results_path = OUTPUT / "results.csv"
    rows = read_csv(results_path)
    completed = {
        (
            str(row["model"]),
            int(row["n_train_per_class"]),
            int(row["repetition"]),
            str(row["method"]),
        )
        for row in rows
    }
    total_cells = len(SAMPLE_SIZES) * args.replications * len(MODELS)
    pending: list[tuple[int, int, int, str, str, tuple[str, ...]]] = []
    completed_cells = 0
    for n_train in SAMPLE_SIZES:
        for repetition, seed in enumerate(seeds, start=1):
            for scenario, model in MODELS:
                missing = tuple(
                    method
                    for method in MODELS12_METHODS
                    if (model, n_train, repetition, method) not in completed
                )
                if missing:
                    pending.append(
                        (n_train, repetition, seed, scenario, model, missing)
                    )
                else:
                    completed_cells += 1

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(run_cell, *cell): cell for cell in pending}
        for future in as_completed(futures):
            cell_rows = future.result()
            for row in cell_rows:
                key = (
                    str(row["model"]),
                    int(row["n_train_per_class"]),
                    int(row["repetition"]),
                    str(row["method"]),
                )
                if key not in completed:
                    rows.append(row)
                    completed.add(key)
            completed_cells += 1
            write_csv(results_path, rows)
            if completed_cells % 10 == 0 or completed_cells == total_cells:
                print(
                    f"Models 1--2 cells={completed_cells}/{total_cells} rows={len(rows)}",
                    flush=True,
                )

    write_csv(OUTPUT / "summary.csv", summarize(rows))
    audit_result = audit(rows, args.replications)
    (OUTPUT / "audit.json").write_text(
        json.dumps(audit_result, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(audit_result, indent=2), flush=True)


if __name__ == "__main__":
    main()
