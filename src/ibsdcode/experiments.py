"""Configuration-hashed, paired Step 3 pilot experiment runner."""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import scipy
import sklearn
from sklearn.base import clone
from sklearn.metrics import adjusted_rand_score, log_loss
from sklearn.model_selection import StratifiedKFold

from .baselines import (
    IBSDFeatureRidgeClassifier,
    RawPixelRandomForestClassifier,
    RawPixelRidgeClassifier,
    RawPixelSVMClassifier,
    RidgeLogisticClassifier,
)
from .ibsd import CIBSDClassifier
from .metrics import binary_metrics, perturbation_summary, robustness_summary
from .neural import TorchImageClassifier
from .rhibsd import FIBSDClassifier
from .simulations import (
    SimulationDataset,
    generate_coefficient_simulation,
    generate_shape_simulation,
)


@dataclass(frozen=True)
class PilotConfig:
    """Complete reproducible configuration for the deliberately small pilot."""

    protocol_version: str = "0.3.0-pilot1"
    seeds: tuple[int, ...] = (101, 202)
    scenarios: tuple[str, ...] = (
        "coefficient_grouped",
        "coefficient_continuous",
        "shape_bars",
    )
    methods: tuple[str, ...] = (
        "ibsd",
        "rh_ibsd",
        "ibsd_feature_ridge",
        "raw_ridge",
        "svm_rbf",
        "dnn",
        "cnn",
    )
    n_train_per_class: int = 15
    n_test_per_class: int = 60
    image_shape: tuple[int, int] = (16, 16)
    max_levels: int = 4
    inner_folds: int = 2
    neural_max_epochs: int = 40
    neural_patience: int = 6


@dataclass(frozen=True)
class Step4Config:
    """Broad-grid calibration configuration used before locking full simulations."""

    protocol_version: str = "0.4.0-calibration1"
    seeds: tuple[int, ...] = tuple(range(1001, 1021))
    scenarios: tuple[str, ...] = (
        "coefficient_grouped",
        "coefficient_continuous",
        "shape_hard",
    )
    methods: tuple[str, ...] = (
        "ibsd",
        "rh_ibsd",
        "ibsd_feature_ridge",
        "raw_ridge",
        "svm_rbf",
        "dnn",
        "cnn",
    )
    n_train_per_class: int = 20
    n_test_per_class: int = 100
    image_shape: tuple[int, int] = (16, 16)
    max_levels: int = 4
    inner_folds: int = 3
    neural_max_epochs: int = 60
    neural_patience: int = 8
    tuning_profile: str = "broad_v1"


@dataclass(frozen=True)
class Step4FullConfig:
    """Locked full-simulation configuration after broad-grid calibration."""

    protocol_version: str = "0.4.0-full1"
    seeds: tuple[int, ...] = tuple(range(2001, 2061))
    scenarios: tuple[str, ...] = (
        "coefficient_grouped",
        "coefficient_continuous",
        "shape_hard",
    )
    methods: tuple[str, ...] = (
        "ibsd",
        "rh_ibsd",
        "ibsd_feature_ridge",
        "raw_ridge",
        "svm_rbf",
        "dnn",
        "cnn",
    )
    n_train_per_class: int = 20
    n_test_per_class: int = 250
    image_shape: tuple[int, int] = (16, 16)
    max_levels: int = 4
    inner_folds: int = 3
    neural_max_epochs: int = 80
    neural_patience: int = 10
    tuning_profile: str = "narrow_v1"


@dataclass(frozen=True)
class Model3NoiselessConfig(Step4FullConfig):
    """Locked Model 3 revision with noiseless baseline images."""

    protocol_version: str = "1.0.0-model3-noiseless"
    scenarios: tuple[str, ...] = ("shape_hard",)
    methods: tuple[str, ...] = ("c_ibsd", "f_ibsd")
    shape_signal_scale: float = 1.0
    shape_noise_scale: float = 0.0
    shape_high_noise_scale: float = 1.10


@dataclass(frozen=True)
class Model3OcclusionConfig(Model3NoiselessConfig):
    """Definitive Model 3 design with strong partial occlusion."""

    protocol_version: str = "1.1.0-model3-impulse"
    shape_replacement_condition: str = "partial_occlusion"
    shape_occlusion_size: int = 6
    shape_stress_condition: str = "impulse_corruption"
    shape_impulse_probability: float = 0.10


def config_hash(config: PilotConfig) -> str:
    canonical = json.dumps(asdict(config), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def _positive_probability(estimator, X) -> np.ndarray:
    probabilities = estimator.predict_proba(X)
    positive_index = int(np.flatnonzero(np.asarray(estimator.classes_) == 1)[0])
    return np.asarray(probabilities[:, positive_index], dtype=np.float64)


def _method_candidates(name: str, config: PilotConfig, seed: int):
    common = dict(max_levels=config.max_levels)
    profile = getattr(config, "tuning_profile", "pilot")
    broad = profile == "broad_v1"
    narrow = profile == "narrow_v1"
    if name in {"c_ibsd", "ibsd"}:
        if broad:
            triples = (
                (0.2, 0.05, 0.2),
                (0.2, 0.01, 0.2),
                (0.2, 0.01, 0.05),
                (0.05, 0.01, 0.2),
                (0.05, 0.01, 0.05),
                (0.2, 0.002, 0.05),
                (0.05, 0.002, 0.2),
                (0.05, 0.002, 0.05),
                (0.01, 0.002, 0.05),
                (0.05, 0.002, 0.01),
                (0.01, 0.002, 0.01),
                (0.05, 0.0005, 0.05),
                (0.01, 0.0005, 0.01),
                (0.01, 0.0001, 0.01),
                (0.005, 0.0001, 0.005),
            )
        elif narrow:
            triples = (
                (0.2, 0.05, 0.2),
                (0.2, 0.01, 0.2),
                (0.05, 0.01, 0.2),
                (0.2, 0.002, 0.05),
                (0.05, 0.002, 0.2),
                (0.01, 0.0005, 0.01),
                (0.005, 0.0001, 0.005),
            )
        else:
            triples = (
                (0.05, 0.01, 0.05),
                (0.05, 0.002, 0.05),
            )
        return [
            (
                f"initial={initial:g},change={delta:g},final={final:g}",
                CIBSDClassifier(
                    **common,
                    segmentation_delta=delta,
                    initial_ridge_penalty=initial,
                    final_ridge_penalty=final,
                ),
            )
            for initial, delta, final in triples
        ]
    if name in {"f_ibsd", "rh_ibsd"}:
        if broad:
            triples = (
                (0.2, 2.0, 0.2),
                (0.2, 0.5, 0.2),
                (0.2, 0.5, 0.05),
                (0.05, 0.5, 0.2),
                (0.05, 0.5, 0.05),
                (0.2, 0.1, 0.05),
                (0.05, 0.1, 0.2),
                (0.05, 0.1, 0.05),
                (0.01, 0.1, 0.05),
                (0.05, 0.1, 0.01),
                (0.01, 0.1, 0.01),
                (0.05, 0.02, 0.05),
                (0.01, 0.02, 0.01),
                (0.01, 0.005, 0.01),
                (0.005, 0.005, 0.005),
            )
            return [
                (
                    f"initial={initial:g},fusion={fusion:g},final={final:g}",
                    FIBSDClassifier(
                        **common,
                        initial_ridge_penalty=initial,
                        fusion_penalty=fusion,
                        final_ridge_penalty=final,
                    ),
                )
                for initial, fusion, final in triples
            ]
        if narrow:
            triples = (
                (0.2, 2.0, 0.2),
                (0.2, 0.5, 0.2),
                (0.05, 0.5, 0.2),
                (0.2, 0.1, 0.05),
                (0.05, 0.1, 0.2),
                (0.01, 0.02, 0.01),
                (0.005, 0.005, 0.005),
            )
            return [
                (
                    f"initial={initial:g},fusion={fusion:g},final={final:g}",
                    FIBSDClassifier(
                        **common,
                        initial_ridge_penalty=initial,
                        fusion_penalty=fusion,
                        final_ridge_penalty=final,
                    ),
                )
                for initial, fusion, final in triples
            ]
        return [
            ("fusion=0.2", FIBSDClassifier(**common, fusion_penalty=0.2, initial_ridge_penalty=0.05, final_ridge_penalty=0.05)),
            ("fusion=0.05", FIBSDClassifier(**common, fusion_penalty=0.05, initial_ridge_penalty=0.05, final_ridge_penalty=0.05)),
        ]
    if name == "ibsd_feature_ridge":
        c_values = (
            (0.03, 0.1, 0.3, 1.0)
            if broad
            else ((0.03, 0.1, 1.0) if narrow else (0.1, 1.0))
        )
        return [
            (f"C={value:g}", IBSDFeatureRidgeClassifier(**common, C=value, random_state=seed))
            for value in c_values
        ]
    if name == "raw_ridge":
        c_values = (
            (0.01, 0.03, 0.1, 0.3, 1.0)
            if broad
            else ((0.01, 0.1, 1.0) if narrow else (0.1, 1.0))
        )
        return [
            (f"C={value:g}", RawPixelRidgeClassifier(C=value, random_state=seed))
            for value in c_values
        ]
    if name == "logistic":
        return [
            (
                f"ridge={penalty:g}",
                RidgeLogisticClassifier(ridge_penalty=penalty),
            )
            for penalty in (2.0, 0.2, 0.05, 0.01, 0.005)
        ]
    if name == "rf":
        settings = (
            (4, 4),
            (8, 2),
            (None, 1),
        )
        return [
            (
                f"depth={depth if depth is not None else 'none'},leaf={leaf}",
                RawPixelRandomForestClassifier(
                    n_estimators=200,
                    max_depth=depth,
                    min_samples_leaf=leaf,
                    random_state=seed,
                    n_jobs=1,
                ),
            )
            for depth, leaf in settings
        ]
    if name == "svm_rbf":
        c_values = (
            (0.1, 0.3, 1.0, 3.0, 10.0)
            if broad
            else ((0.1, 1.0, 3.0) if narrow else (1.0, 10.0))
        )
        return [
            (f"C={value:g}", RawPixelSVMClassifier(C=value, random_state=seed))
            for value in c_values
        ]
    neural_common = dict(
        max_epochs=config.neural_max_epochs,
        patience=config.neural_patience,
        random_state=seed,
        n_threads=1,
    )
    if name == "dnn":
        if broad:
            return [
                (
                    "width=64x32,lr=0.001,wd=0.001",
                    TorchImageClassifier(
                        architecture="dnn",
                        hidden_units=(64, 32),
                        learning_rate=1e-3,
                        weight_decay=1e-3,
                        **neural_common,
                    ),
                ),
                (
                    "width=128x64,lr=0.0003,wd=0.0001",
                    TorchImageClassifier(
                        architecture="dnn",
                        hidden_units=(128, 64),
                        learning_rate=3e-4,
                        weight_decay=1e-4,
                        **neural_common,
                    ),
                ),
            ]
        if narrow:
            return [
                (
                    "calibration_selected_64x32",
                    TorchImageClassifier(
                        architecture="dnn",
                        hidden_units=(64, 32),
                        learning_rate=1e-3,
                        weight_decay=1e-3,
                        **neural_common,
                    ),
                )
            ]
        return [("prespecified", TorchImageClassifier(architecture="dnn", **neural_common))]
    if name == "cnn":
        if broad:
            return [
                (
                    "channels=8x16,lr=0.001,wd=0.001",
                    TorchImageClassifier(
                        architecture="cnn",
                        cnn_channels=(8, 16),
                        cnn_dense_units=32,
                        learning_rate=1e-3,
                        weight_decay=1e-3,
                        **neural_common,
                    ),
                ),
                (
                    "channels=12x24,lr=0.0003,wd=0.0001",
                    TorchImageClassifier(
                        architecture="cnn",
                        cnn_channels=(12, 24),
                        cnn_dense_units=48,
                        learning_rate=3e-4,
                        weight_decay=1e-4,
                        **neural_common,
                    ),
                ),
            ]
        if narrow:
            return [
                (
                    "calibration_selected_8x16",
                    TorchImageClassifier(
                        architecture="cnn",
                        cnn_channels=(8, 16),
                        cnn_dense_units=32,
                        learning_rate=1e-3,
                        weight_decay=1e-3,
                        **neural_common,
                    ),
                )
            ]
        return [("prespecified", TorchImageClassifier(architecture="cnn", **neural_common))]
    raise ValueError(f"unknown method: {name}")


def select_one_standard_error(
    candidates,
    X: np.ndarray,
    y: np.ndarray,
    *,
    n_splits: int,
    random_state: int,
) -> tuple[Any, dict[str, Any]]:
    """Tune complete estimators by log loss; candidate order encodes simplicity."""

    if len(candidates) == 1:
        label, estimator = candidates[0]
        return clone(estimator), {"selected": label, "rule": "prespecified", "scores": {}}
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    scores: list[list[float]] = [[] for _ in candidates]
    for train_index, validation_index in splitter.split(X, y):
        for candidate_index, (_, estimator) in enumerate(candidates):
            try:
                fitted = clone(estimator).fit(X[train_index], y[train_index])
                probability = _positive_probability(fitted, X[validation_index])
                score = float(log_loss(y[validation_index], probability, labels=[0, 1]))
            except Exception:
                score = np.inf
            scores[candidate_index].append(score)
    means = np.asarray([np.mean(values) for values in scores])
    if not np.isfinite(means).any():
        raise RuntimeError("all tuning candidates failed")
    best_index = int(np.nanargmin(means))
    finite_best = np.asarray(scores[best_index], dtype=float)
    best_se = float(np.std(finite_best, ddof=1) / np.sqrt(n_splits)) if n_splits > 1 else 0.0
    eligible = np.flatnonzero(means <= means[best_index] + best_se)
    selected_index = int(eligible[0])
    selected_label, selected_estimator = candidates[selected_index]
    diagnostics = {
        "selected": selected_label,
        "rule": "one_standard_error",
        "best_mean_log_loss": float(means[best_index]),
        "best_standard_error": best_se,
        "scores": {
            label: {"fold_log_loss": values, "mean_log_loss": float(means[index])}
            for index, ((label, _), values) in enumerate(zip(candidates, scores, strict=True))
        },
    }
    return clone(selected_estimator), diagnostics


def _make_dataset(config: PilotConfig, scenario: str, seed: int) -> SimulationDataset:
    common = dict(
        seed=seed,
        n_train_per_class=config.n_train_per_class,
        n_test_per_class=config.n_test_per_class,
        image_shape=config.image_shape,
    )
    if scenario == "coefficient_grouped":
        return generate_coefficient_simulation(
            **common, scenario="grouped", n_levels=config.max_levels
        )
    if scenario == "coefficient_continuous":
        return generate_coefficient_simulation(
            **common, scenario="continuous", n_levels=config.max_levels
        )
    if scenario == "shape_bars":
        return generate_shape_simulation(**common)
    if scenario == "shape_hard":
        return generate_shape_simulation(
            **common,
            pattern="tee_ell",
            signal_scale=getattr(config, "shape_signal_scale", 0.75),
            noise_scale=getattr(config, "shape_noise_scale", 0.55),
            high_noise_scale=getattr(config, "shape_high_noise_scale", None),
            include_candidate_conditions=getattr(
                config, "shape_include_candidate_conditions", False
            ),
            replacement_condition=getattr(
                config, "shape_replacement_condition", None
            ),
            stress_condition=getattr(config, "shape_stress_condition", "high_noise"),
            impulse_probability=getattr(config, "shape_impulse_probability", 0.10),
            stroke_filter_size=getattr(config, "shape_stroke_filter_size", 3),
            occlusion_size=getattr(config, "shape_occlusion_size", 4),
        )
    raise ValueError(f"unknown scenario: {scenario}")


def _json_safe(value: Any) -> Any:
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"cannot JSON serialize {type(value).__name__}")


def _recovery_diagnostics(estimator, dataset: SimulationDataset) -> dict[str, Any]:
    if dataset.family != "coefficient" or "true_beta" not in dataset.metadata:
        return {}
    true_beta = np.asarray(dataset.metadata["true_beta"], dtype=float)
    estimated = np.asarray(
        getattr(estimator, "coef_", np.empty((1, 0))), dtype=float
    ).reshape(-1)
    output: dict[str, Any] = {}
    if estimated.shape == true_beta.shape and np.linalg.norm(estimated) > 0:
        true_direction = true_beta / np.linalg.norm(true_beta)
        estimated_direction = estimated / np.linalg.norm(estimated)
        output["coefficient_cosine"] = float(estimated_direction @ true_direction)
        output["normalized_coefficient_error"] = float(
            np.linalg.norm(estimated_direction - true_direction)
        )
    groups = getattr(estimator, "groups_", None)
    if groups is not None:
        predicted_labels = np.full(true_beta.size, -1, dtype=int)
        for label, group in enumerate(groups):
            predicted_labels[np.asarray(group, dtype=int)] = label
        true_labels = np.empty(true_beta.size, dtype=int)
        start = 0
        label_offset = 0
        for block in dataset.metadata["true_groups_by_level"]:
            block = np.asarray(block, dtype=int)
            _, relabeled = np.unique(block, return_inverse=True)
            true_labels[start : start + block.size] = relabeled + label_offset
            label_offset += int(np.max(relabeled)) + 1
            start += block.size
        retained = predicted_labels >= 0
        if np.sum(retained) >= 2:
            output["group_adjusted_rand"] = float(
                adjusted_rand_score(true_labels[retained], predicted_labels[retained])
            )
    return output


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    metric_names = ("balanced_accuracy", "roc_auc", "log_loss", "brier_score")
    groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    for row in rows:
        if row.get("status") != "ok" or row.get("condition") == "aggregate":
            continue
        key = (row["family"], row["scenario"], row["method"], row["condition"])
        groups.setdefault(key, []).append(row)
    summary = []
    for key, values in sorted(groups.items()):
        output = dict(zip(("family", "scenario", "method", "condition"), key, strict=True))
        output["n_repetitions"] = len(values)
        for metric in metric_names:
            array = np.asarray([value[metric] for value in values], dtype=float)
            output[f"mean_{metric}"] = float(np.mean(array))
            output[f"se_{metric}"] = (
                float(np.std(array, ddof=1) / np.sqrt(array.size)) if array.size > 1 else np.nan
            )
        output["mean_fit_seconds"] = float(np.mean([value["fit_seconds"] for value in values]))
        summary.append(output)
    aggregate_groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in rows:
        if row.get("status") == "ok" and row.get("condition") == "aggregate":
            key = (row["family"], row["scenario"], row["method"])
            aggregate_groups.setdefault(key, []).append(row)
    for key, values in sorted(aggregate_groups.items()):
        output = dict(zip(("family", "scenario", "method"), key, strict=True))
        output["condition"] = "aggregate"
        output["n_repetitions"] = len(values)
        aggregate_metrics = (
            "clean_balanced_accuracy",
            "mean_perturbed_balanced_accuracy",
            "worst_perturbed_balanced_accuracy",
            "clean_to_mean_drop",
            "clean_to_worst_drop",
        ) if "mean_perturbed_balanced_accuracy" in values[0] else (
            "worst_balanced_accuracy",
            "robustness_auc",
        )
        for metric in aggregate_metrics:
            array = np.asarray([value[metric] for value in values], dtype=float)
            output[f"mean_{metric}"] = float(np.mean(array))
            output[f"se_{metric}"] = (
                float(np.std(array, ddof=1) / np.sqrt(array.size)) if array.size > 1 else np.nan
            )
        summary.append(output)
    return summary


def run_paired_pilot(config: PilotConfig, output_root: str | Path) -> Path:
    """Run and persist the paired pilot; return its configuration-hash directory."""

    run_id = config_hash(config)
    output_directory = Path(output_root) / run_id
    output_directory.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    started = time.time()
    for seed in config.seeds:
        for scenario in config.scenarios:
            dataset = _make_dataset(config, scenario, seed)
            for method_index, method in enumerate(config.methods):
                method_seed = int(seed + 1009 * method_index)
                candidates = _method_candidates(method, config, method_seed)
                tuning_start = time.perf_counter()
                try:
                    estimator, tuning = select_one_standard_error(
                        candidates,
                        dataset.X_train,
                        dataset.y_train,
                        n_splits=config.inner_folds,
                        random_state=method_seed,
                    )
                    tuning_seconds = time.perf_counter() - tuning_start
                    fit_start = time.perf_counter()
                    estimator.fit(dataset.X_train, dataset.y_train)
                    fit_seconds = time.perf_counter() - fit_start
                    recovery = _recovery_diagnostics(estimator, dataset)
                    condition_accuracy = {}
                    for condition, X_test in dataset.X_tests.items():
                        prediction_start = time.perf_counter()
                        probability = _positive_probability(estimator, X_test)
                        prediction_seconds = time.perf_counter() - prediction_start
                        metrics = binary_metrics(dataset.y_test, probability)
                        condition_accuracy[condition] = metrics["balanced_accuracy"]
                        rows.append(
                            {
                                "run_id": run_id,
                                "seed": seed,
                                "family": dataset.family,
                                "scenario": dataset.scenario,
                                "method": method,
                                "condition": condition,
                                "severity": dataset.condition_severity[condition],
                                "status": "ok",
                                "selected_candidate": tuning["selected"],
                                "tuning_json": json.dumps(tuning, sort_keys=True, default=_json_safe),
                                "tuning_seconds": tuning_seconds,
                                "fit_seconds": fit_seconds,
                                "prediction_seconds": prediction_seconds,
                                "converged": bool(getattr(estimator, "converged_", True)),
                                "separation_detected": bool(getattr(estimator, "separation_detected_", False)),
                                "n_groups": getattr(estimator, "n_groups_", ""),
                                **recovery,
                                **metrics,
                            }
                        )
                    if getattr(config, "shape_stress_condition", None) == "impulse_corruption":
                        robustness = perturbation_summary(condition_accuracy)
                    else:
                        robustness = robustness_summary(
                            condition_accuracy, dataset.condition_severity
                        )
                    rows.append(
                        {
                            "run_id": run_id,
                            "seed": seed,
                            "family": dataset.family,
                            "scenario": dataset.scenario,
                            "method": method,
                            "condition": "aggregate",
                            "status": "ok",
                            **recovery,
                            **robustness,
                        }
                    )
                except Exception as error:
                    rows.append(
                        {
                            "run_id": run_id,
                            "seed": seed,
                            "family": dataset.family,
                            "scenario": dataset.scenario,
                            "method": method,
                            "condition": "fit_failure",
                            "status": "failed",
                            "error": f"{type(error).__name__}: {error}",
                        }
                    )
    summary = _summarize(rows)
    _write_csv(output_directory / "results.csv", rows)
    _write_csv(output_directory / "summary.csv", summary)
    try:
        import torch

        torch_version = torch.__version__
    except ImportError:
        torch_version = None
    manifest = {
        "run_id": run_id,
        "config": asdict(config),
        "started_unix": started,
        "elapsed_seconds": time.time() - started,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "torch": torch_version,
        },
        "result_rows": len(rows),
        "failed_fits": sum(row.get("status") == "failed" for row in rows),
    }
    (output_directory / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, default=_json_safe) + "\n",
        encoding="utf-8",
    )
    return output_directory
