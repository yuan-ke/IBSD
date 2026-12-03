"""Two-replication end-to-end smoke test of the locked Models 1--4 protocol."""

from __future__ import annotations

import csv
import json
import sys
from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import asdict, replace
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
from ibsdcode.experiments import Model3OcclusionConfig, run_paired_pilot
from ibsdcode.explainability_experiments import (
    ExplainabilityConfig,
    run_explainability_pilot,
)
from ibsdcode.simulations import generate_coefficient_simulation


N_REPLICATIONS = 2
OUTPUT = PROJECT_ROOT / "results" / "post_jasa_definitive_smoke"


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    fields = sorted({field for row in rows for field in row})
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run_models12(seeds: tuple[int, ...]) -> Path:
    output = OUTPUT / "models12"
    output.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    for n_train in SAMPLE_SIZES:
        for repetition, seed in enumerate(seeds, start=1):
            for scenario, model in (("grouped", "Model 1"), ("continuous", "Model 2")):
                dataset = generate_coefficient_simulation(
                    seed=seed,
                    n_train_per_class=n_train,
                    n_test_per_class=250,
                    image_shape=(16, 16),
                    n_levels=4,
                    scenario=scenario,
                    basis_strategy="hierarchical",
                )
                for method_index, method in enumerate(MODELS12_METHODS):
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
                        rows.append(
                            {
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
                        )
                    except Exception as error:
                        rows.append(
                            {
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
                        )
                print(
                    f"Models 1--2 n={n_train} repetition={repetition}/{N_REPLICATIONS} "
                    f"scenario={scenario}",
                    flush=True,
                )
    write_csv(output / "results.csv", rows)
    return output / "results.csv"


def run_model3(seeds: tuple[int, ...]) -> list[Path]:
    paths = []
    base = Model3OcclusionConfig()
    for n_train in SAMPLE_SIZES:
        config = replace(
            base,
            protocol_version=f"post-jasa-definitive-smoke-model3-n{n_train}",
            seeds=seeds,
            n_train_per_class=n_train,
            n_test_per_class=250,
        )
        directory = run_paired_pilot(config, OUTPUT / "model3" / f"n{n_train}")
        paths.append(directory / "results.csv")
        print(f"Model 3 n={n_train}: {directory}", flush=True)
    return paths


def run_model4(seeds: tuple[int, ...]) -> Path:
    config = replace(
        ExplainabilityConfig(),
        protocol_version="post-jasa-definitive-smoke-model4",
        seeds=seeds,
        methods=("c_ibsd", "f_ibsd"),
    )
    directory = run_explainability_pilot(config, OUTPUT / "model4")
    print(f"Model 4: {directory}", flush=True)
    return directory / "level_metrics.csv"


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def audit(
    seeds: tuple[int, ...], models12_path: Path, model3_paths: list[Path], model4_path: Path
) -> dict[str, object]:
    errors: list[str] = []
    models12 = read_rows(models12_path)
    expected_models12 = len(SAMPLE_SIZES) * 2 * len(seeds) * len(MODELS12_METHODS)
    if len(models12) != expected_models12:
        errors.append(f"Models 1--2 rows: expected {expected_models12}, found {len(models12)}")
    if {row["method"] for row in models12} != set(MODELS12_METHODS):
        errors.append("Models 1--2 method labels do not match the locked set")
    if any(row["status"] != "ok" for row in models12):
        errors.append("Models 1--2 contain failed fits")
    key_counts12 = Counter(
        (
            int(row["n_train_per_class"]),
            row["model"],
            int(row["repetition"]),
            row["method"],
        )
        for row in models12
    )
    expected_keys12 = {
        (sample_size, model, repetition, method)
        for sample_size in SAMPLE_SIZES
        for model in ("Model 1", "Model 2")
        for repetition in range(1, len(seeds) + 1)
        for method in MODELS12_METHODS
    }
    if set(key_counts12) != expected_keys12 or any(
        count != 1 for count in key_counts12.values()
    ):
        errors.append("Models 1--2 have missing or duplicate design keys")
    paired_seeds: dict[tuple[int, str, int], set[int]] = defaultdict(set)
    for row in models12:
        paired_seeds[
            (
                int(row["n_train_per_class"]),
                row["model"],
                int(row["repetition"]),
            )
        ].add(int(row["data_seed"]))
    if any(len(values) != 1 for values in paired_seeds.values()):
        errors.append("Models 1--2 methods are not paired on a common data seed")
    if models12 and "adjusted_rand" in models12[0]:
        errors.append("obsolete ARI output is present")
    if any(row["log_loss"] for row in models12 if row["method"] == "SVM"):
        errors.append("SVM log loss was not excluded")
    if any(not row["log_loss"] for row in models12 if row["method"] != "SVM"):
        errors.append("a calibrated method is missing log loss")

    model3_by_size = {
        sample_size: read_rows(path)
        for sample_size, path in zip(SAMPLE_SIZES, model3_paths, strict=True)
    }
    model3 = [row for values in model3_by_size.values() for row in values]
    conditions3 = {
        "clean",
        "blur",
        "partial_occlusion",
        "rotation",
        "impulse_corruption",
        "aggregate",
    }
    expected_model3 = len(SAMPLE_SIZES) * len(seeds) * 2 * len(conditions3)
    if len(model3) != expected_model3:
        errors.append(f"Model 3 rows: expected {expected_model3}, found {len(model3)}")
    if {row["condition"] for row in model3} != conditions3:
        errors.append("Model 3 condition labels do not match the locked set")
    if any(row["status"] != "ok" for row in model3):
        errors.append("Model 3 contains failed fits")
    for sample_size, values in model3_by_size.items():
        counts = Counter(
            (int(row["seed"]), row["method"], row["condition"]) for row in values
        )
        expected = {
            (seed, method, condition)
            for seed in seeds
            for method in ("c_ibsd", "f_ibsd")
            for condition in conditions3
        }
        if set(counts) != expected or any(count != 1 for count in counts.values()):
            errors.append(f"Model 3 n={sample_size} has missing or duplicate keys")
    aggregates = [row for row in model3 if row["condition"] == "aggregate"]
    if any(not row.get("mean_perturbed_balanced_accuracy") for row in aggregates):
        errors.append("Model 3 aggregate perturbation summaries are missing")
    if any(row.get("robustness_auc") for row in aggregates):
        errors.append("obsolete Model 3 robustness AUC is present")

    model4 = read_rows(model4_path)
    expected_model4 = 4 * len(seeds) * 2 * 5
    if len(model4) != expected_model4:
        errors.append(f"Model 4 rows: expected {expected_model4}, found {len(model4)}")
    required4 = {
        "resolution_centroid",
        "cumulative_log_loss",
        "ablation_log_loss_increase",
        "total_localization_rank_correlation",
        "localization_average_precision_lift",
    }
    if model4 and not required4 <= set(model4[0]):
        errors.append("Model 4 is missing locked diagnostic fields")
    counts4 = Counter(
        (row["scenario"], int(row["seed"]), row["method"], int(row["level"]))
        for row in model4
    )
    expected4 = {
        (scenario, seed, method, level)
        for scenario in ("coarse", "intermediate", "fine", "mixed")
        for seed in seeds
        for method in ("c_ibsd", "f_ibsd")
        for level in range(1, 6)
    }
    if set(counts4) != expected4 or any(count != 1 for count in counts4.values()):
        errors.append("Model 4 has missing or duplicate design keys")
    for row in model4:
        if any(not np.isfinite(float(row[field])) for field in required4):
            errors.append("Model 4 contains a nonfinite locked diagnostic")
            break

    neural_cap_hits = {
        method: sum(
            row["method"] == method and row["selected_epoch"] == "60"
            for row in models12
        )
        for method in ("DNN", "CNN")
    }

    return {
        "status": "complete" if not errors else "failed",
        "master_seed": MASTER_SEED,
        "replication_seeds": seeds,
        "n_replications": len(seeds),
        "models12_rows": len(models12),
        "model3_rows": len(model3),
        "model4_rows": len(model4),
        "failed_models12_fits": sum(row["status"] != "ok" for row in models12),
        "failed_model3_fits": sum(row["status"] != "ok" for row in model3),
        "neural_epoch_cap_hits": neural_cap_hits,
        "errors": errors,
        "paths": {
            "models12": str(models12_path.relative_to(PROJECT_ROOT)),
            "model3": [str(path.relative_to(PROJECT_ROOT)) for path in model3_paths],
            "model4": str(model4_path.relative_to(PROJECT_ROOT)),
        },
    }


def main(*, audit_only: bool = False) -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    seeds = replication_seeds(N_REPLICATIONS)
    protocol = {
        "protocol_version": "post-jasa-definitive-smoke-v1",
        "master_seed": MASTER_SEED,
        "n_replications": N_REPLICATIONS,
        "replication_seeds": seeds,
        "sample_sizes_per_class": SAMPLE_SIZES,
        "models12_methods": MODELS12_METHODS,
        "model3_methods": ("c_ibsd", "f_ibsd"),
        "model4_methods": ("c_ibsd", "f_ibsd"),
        "purpose": "integration smoke test only; not manuscript estimates",
    }
    (OUTPUT / "protocol.json").write_text(
        json.dumps(protocol, indent=2) + "\n", encoding="utf-8"
    )
    if audit_only:
        previous = json.loads((OUTPUT / "audit.json").read_text(encoding="utf-8"))
        models12_path = PROJECT_ROOT / previous["paths"]["models12"]
        model3_paths = [PROJECT_ROOT / value for value in previous["paths"]["model3"]]
        model4_path = PROJECT_ROOT / previous["paths"]["model4"]
    else:
        models12_path = run_models12(seeds)
        model3_paths = run_model3(seeds)
        model4_path = run_model4(seeds)
    result = audit(seeds, models12_path, model3_paths, model4_path)
    (OUTPUT / "audit.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2), flush=True)
    if result["status"] != "complete":
        raise RuntimeError("definitive protocol smoke audit failed")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--audit-only", action="store_true")
    arguments = parser.parse_args()
    main(audit_only=arguments.audit_only)
