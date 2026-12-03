"""Controlled multiscale experiments for intrinsic IBSD explanations."""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import rotate, shift
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, balanced_accuracy_score

from .explain import explain_multilevel, level_ablated_scores
from .ibsd import CIBSDClassifier
from .rhibsd import FIBSDClassifier


FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]


@dataclass(frozen=True)
class MultiscaleDataset:
    """Off-basis images with known class-relevant spatial components."""

    scenario: str
    seed: int
    X_train: FloatArray
    y_train: IntArray
    X_test: FloatArray
    y_test: IntArray
    test_component_masks: BoolArray
    test_component_signals: FloatArray
    component_names: tuple[str, ...]
    active_components: tuple[str, ...]
    component_templates: FloatArray


@dataclass(frozen=True)
class ExplainabilityConfig:
    """Frozen configuration for the controlled explainability pilot."""

    protocol_version: str = "0.6.0-explainability-pilot1"
    seeds: tuple[int, ...] = tuple(range(6101, 6109))
    scenarios: tuple[str, ...] = ("coarse", "intermediate", "fine", "mixed")
    methods: tuple[str, ...] = ("c_ibsd", "f_ibsd")
    n_train_per_class: int = 20
    n_test_per_class: int = 150
    image_shape: tuple[int, int] = (24, 24)
    max_levels: int = 5
    signal_strength: float = 4.0
    noise_scale: float = 0.40
    max_rotation_degrees: float = 5.0
    max_shift_pixels: float = 1.0


def _balanced_labels(n_per_class: int, rng: np.random.Generator) -> IntArray:
    if n_per_class < 2:
        raise ValueError("n_per_class must be at least two")
    labels = np.repeat(np.asarray([0, 1], dtype=np.int64), n_per_class)
    return labels[rng.permutation(labels.size)]


def _normalize(template: FloatArray) -> FloatArray:
    centered = template - np.mean(template)
    norm = float(np.linalg.norm(centered))
    if norm <= np.finfo(float).eps:
        raise RuntimeError("constructed signal template is numerically zero")
    return centered / norm


def _component_templates(shape: tuple[int, int]) -> tuple[tuple[str, ...], FloatArray]:
    """Construct analytic spatial signals unrelated to the spline design matrix."""

    height, width = shape
    yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, height),
        np.linspace(-1.0, 1.0, width),
        indexing="ij",
    )
    coarse = np.exp(-((xx + 0.45) ** 2 / 0.35 + yy**2 / 0.85))
    coarse -= np.exp(-((xx - 0.45) ** 2 / 0.35 + yy**2 / 0.85))

    sigma = 0.08
    intermediate = np.zeros(shape, dtype=np.float64)
    for x0, y0, sign in (
        (-0.40, -0.40, 1.0),
        (0.40, -0.40, -1.0),
        (-0.40, 0.40, -1.0),
        (0.40, 0.40, 1.0),
    ):
        intermediate += sign * np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / sigma)

    stroke_width = 0.003
    fine = np.exp(-((xx - yy - 0.20) ** 2) / stroke_width)
    fine -= np.exp(-((xx + yy + 0.20) ** 2) / stroke_width)
    radial_window = np.exp(-(xx**2 + yy**2) / 1.25)
    fine *= radial_window

    names = ("coarse", "intermediate", "fine")
    templates = np.stack([_normalize(value) for value in (coarse, intermediate, fine)])
    return names, templates


def _transform_image(
    image: FloatArray, angle: float, displacement: FloatArray
) -> FloatArray:
    turned = rotate(
        image,
        angle=angle,
        reshape=False,
        order=1,
        mode="constant",
        cval=0.0,
        prefilter=False,
    )
    return shift(
        turned,
        shift=displacement,
        order=1,
        mode="constant",
        cval=0.0,
        prefilter=False,
    )


def generate_multiscale_simulation(
    *,
    seed: int,
    scenario: str,
    n_train_per_class: int = 20,
    n_test_per_class: int = 150,
    image_shape: tuple[int, int] = (24, 24),
    signal_strength: float = 4.0,
    noise_scale: float = 0.40,
    max_rotation_degrees: float = 5.0,
    max_shift_pixels: float = 1.0,
) -> MultiscaleDataset:
    """Generate jittered, noisy images with a known discriminating scale."""

    if scenario not in {"coarse", "intermediate", "fine", "mixed"}:
        raise ValueError("unknown multiscale scenario")
    if min(image_shape) < 12:
        raise ValueError("each image dimension must be at least 12")
    for name, value in (
        ("signal_strength", signal_strength),
        ("noise_scale", noise_scale),
        ("max_rotation_degrees", max_rotation_degrees),
        ("max_shift_pixels", max_shift_pixels),
    ):
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")

    rng = np.random.default_rng(seed)
    component_names, templates = _component_templates(image_shape)
    active = component_names if scenario == "mixed" else (scenario,)
    active_indices = [component_names.index(name) for name in active]
    height, width = image_shape
    yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, height),
        np.linspace(-1.0, 1.0, width),
        indexing="ij",
    )
    background = 0.40 * np.exp(-(xx**2 / 0.60 + yy**2 / 0.90))

    def sample(
        labels: IntArray, *, retain_truth: bool
    ) -> tuple[FloatArray, BoolArray, FloatArray]:
        images = np.empty((labels.size, height, width), dtype=np.float64)
        masks = np.zeros((labels.size, len(component_names), height, width), dtype=bool)
        signals = np.zeros(
            (labels.size, len(component_names), height, width), dtype=np.float64
        )
        for index, label in enumerate(labels):
            angle = float(rng.uniform(-max_rotation_degrees, max_rotation_degrees))
            displacement = rng.uniform(-max_shift_pixels, max_shift_pixels, size=2)
            moved_background = _transform_image(background, angle, displacement)
            signal = np.zeros(image_shape, dtype=np.float64)
            for component_index in active_indices:
                moved = _transform_image(templates[component_index], angle, displacement)
                signal += moved
                if retain_truth:
                    threshold = 0.20 * float(np.max(np.abs(moved)))
                    masks[index, component_index] = np.abs(moved) >= threshold
                    signals[index, component_index] = moved
            signal /= np.sqrt(len(active_indices))
            signed_label = 2.0 * float(label) - 1.0
            nuisance = rng.normal(scale=0.05) * moved_background
            images[index] = (
                moved_background
                + nuisance
                + signed_label * signal_strength * signal
                + rng.normal(scale=noise_scale, size=image_shape)
            )
        return images, masks, signals

    y_train = _balanced_labels(n_train_per_class, rng)
    X_train, _, _ = sample(y_train, retain_truth=False)
    y_test = _balanced_labels(n_test_per_class, rng)
    X_test, test_masks, test_signals = sample(y_test, retain_truth=True)
    return MultiscaleDataset(
        scenario=scenario,
        seed=int(seed),
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        test_component_masks=test_masks,
        test_component_signals=test_signals,
        component_names=component_names,
        active_components=active,
        component_templates=templates,
    )


def level_bands(n_levels: int) -> Mapping[str, tuple[int, ...]]:
    """Prespecify coarse/intermediate/fine bands over ordered levels."""

    if n_levels < 3:
        raise ValueError("at least three representation levels are required")
    pieces = np.array_split(np.arange(n_levels), 3)
    return {
        name: tuple(int(value) for value in values)
        for name, values in zip(("coarse", "intermediate", "fine"), pieces, strict=True)
    }


def _models(config: ExplainabilityConfig, seed: int) -> Mapping[str, Any]:
    common = {"max_levels": config.max_levels}
    c_model = CIBSDClassifier(
        **common,
        initial_ridge_penalty=0.05,
        segmentation_delta=0.002,
        final_ridge_penalty=0.05,
    )
    f_model = FIBSDClassifier(
        **common,
        initial_ridge_penalty=0.05,
        fusion_penalty=0.1,
        final_ridge_penalty=0.05,
    )
    return {
        "c_ibsd": c_model,
        "f_ibsd": f_model,
    }


def _mass_inside(score: FloatArray, mask: BoolArray) -> float:
    weight = np.abs(score)
    denominator = float(np.sum(weight))
    return float(np.sum(weight[mask]) / denominator) if denominator > 0 else np.nan


def _localization_metrics(score_maps: FloatArray, masks: BoolArray) -> tuple[float, float]:
    average_precisions = []
    inside_masses = []
    for score, mask in zip(score_maps, masks, strict=True):
        average_precisions.append(
            average_precision_score(mask.reshape(-1), np.abs(score).reshape(-1))
        )
        inside_masses.append(_mass_inside(score, mask))
    return float(np.mean(average_precisions)), float(np.mean(inside_masses))


def _logistic_loss(scores: FloatArray, labels: IntArray) -> float:
    return float(np.mean(np.logaddexp(0.0, scores) - labels * scores))


def _mean_spatial_rank_correlation(
    evidence_maps: FloatArray, truth_surfaces: FloatArray
) -> float:
    correlations = []
    for evidence, truth in zip(evidence_maps, truth_surfaces, strict=True):
        evidence_rank = rankdata(np.abs(evidence).reshape(-1))
        truth_rank = rankdata(np.abs(truth).reshape(-1))
        if np.std(evidence_rank) <= 0 or np.std(truth_rank) <= 0:
            continue
        correlations.append(float(np.corrcoef(evidence_rank, truth_rank)[0, 1]))
    return float(np.mean(correlations)) if correlations else np.nan


def evaluate_multiscale_model(
    model: Any, dataset: MultiscaleDataset, *, method: str
) -> tuple[list[dict[str, Any]], dict[str, FloatArray]]:
    """Fit one model and compute completeness-compatible faithfulness metrics."""

    model.fit(dataset.X_train, dataset.y_train)
    explanation = explain_multilevel(model, dataset.X_test)
    full_scores = explanation.decision_scores
    full_predictions = (full_scores >= 0.0).astype(np.int64)
    full_ba = float(balanced_accuracy_score(dataset.y_test, full_predictions))
    full_log_loss = _logistic_loss(full_scores, dataset.y_test)
    ablated_scores = level_ablated_scores(explanation)
    absolute_contributions = np.abs(explanation.level_contributions)
    sample_denominator = np.sum(absolute_contributions, axis=1, keepdims=True)
    normalized_mass = np.divide(
        absolute_contributions,
        sample_denominator,
        out=np.zeros_like(absolute_contributions),
        where=sample_denominator > 0,
    )
    level_numbers = np.arange(1, normalized_mass.shape[1] + 1, dtype=np.float64)
    resolution_centroid = float(np.mean(normalized_mass @ level_numbers))
    bands = level_bands(explanation.level_contributions.shape[1])
    active_mask = np.any(
        dataset.test_component_masks[
            :, [dataset.component_names.index(name) for name in dataset.active_components]
        ],
        axis=1,
    )
    total_evidence = np.sum(explanation.evidence_maps, axis=1)
    total_ap, total_inside = _localization_metrics(total_evidence, active_mask)
    active_indices = [
        dataset.component_names.index(name) for name in dataset.active_components
    ]
    truth_surface = np.sum(
        dataset.test_component_signals[:, active_indices], axis=1
    ) / np.sqrt(len(active_indices))
    total_rank_correlation = _mean_spatial_rank_correlation(
        total_evidence, truth_surface
    )
    mask_fraction = float(np.mean(active_mask))
    band_masses = {
        name: float(np.mean(np.sum(normalized_mass[:, indices], axis=1)))
        for name, indices in bands.items()
    }
    dominant_band = max(band_masses, key=band_masses.get)
    target_band_mass = (
        np.nan if dataset.scenario == "mixed" else band_masses[dataset.scenario]
    )

    rows: list[dict[str, Any]] = []
    for level in range(explanation.level_contributions.shape[1]):
        ablated_predictions = (ablated_scores[:, level] >= 0.0).astype(np.int64)
        ablated_ba = float(
            balanced_accuracy_score(dataset.y_test, ablated_predictions)
        )
        ablated_log_loss = _logistic_loss(ablated_scores[:, level], dataset.y_test)
        cumulative_predictions = (
            explanation.cumulative_scores[:, level] >= 0.0
        ).astype(np.int64)
        cumulative_ba = float(
            balanced_accuracy_score(dataset.y_test, cumulative_predictions)
        )
        cumulative_log_loss = _logistic_loss(
            explanation.cumulative_scores[:, level], dataset.y_test
        )
        level_ap, level_inside = _localization_metrics(
            explanation.evidence_maps[:, level], active_mask
        )
        band = next(name for name, indices in bands.items() if level in indices)
        rows.append(
            {
                "scenario": dataset.scenario,
                "seed": dataset.seed,
                "method": method,
                "level": level + 1,
                "band": band,
                "balanced_accuracy": full_ba,
                "log_loss": full_log_loss,
                "mean_absolute_contribution_mass": float(np.mean(normalized_mass[:, level])),
                "resolution_centroid": resolution_centroid,
                "ablation_balanced_accuracy": ablated_ba,
                "ablation_accuracy_drop": full_ba - ablated_ba,
                "ablation_log_loss": ablated_log_loss,
                "ablation_log_loss_increase": ablated_log_loss - full_log_loss,
                "cumulative_balanced_accuracy": cumulative_ba,
                "cumulative_log_loss": cumulative_log_loss,
                "level_localization_average_precision": level_ap,
                "level_localization_mass_inside": level_inside,
                "total_localization_average_precision": total_ap,
                "total_localization_mass_inside": total_inside,
                "true_mask_fraction": mask_fraction,
                "localization_average_precision_lift": total_ap - mask_fraction,
                "localization_mass_enrichment": total_inside / mask_fraction,
                "total_localization_rank_correlation": total_rank_correlation,
                "target_band_mass": target_band_mass,
                "dominant_band": dominant_band,
                "dominant_band_correct": int(
                    dataset.scenario == "mixed" or dominant_band == dataset.scenario
                ),
            }
        )
    arrays = {
        "X_test": dataset.X_test,
        "y_test": dataset.y_test,
        "active_mask": active_mask,
        "truth_surface": truth_surface,
        "level_contributions": explanation.level_contributions,
        "level_reconstructions": explanation.level_reconstructions,
        "evidence_maps": explanation.evidence_maps,
        "decision_scores": full_scores,
    }
    return rows, arrays


def _config_hash(config: ExplainabilityConfig) -> str:
    canonical = json.dumps(asdict(config), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()[:12]


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run_explainability_pilot(
    config: ExplainabilityConfig, output_root: str | Path
) -> Path:
    """Run the paired pilot, persisting tidy metrics and deterministic examples."""

    unknown = set(config.methods) - set(_models(config, config.seeds[0]))
    if unknown:
        raise ValueError(f"unknown methods: {sorted(unknown)}")
    output = Path(output_root) / _config_hash(config)
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.json").write_text(
        json.dumps(asdict(config), indent=2), encoding="utf-8"
    )
    rows: list[dict[str, Any]] = []
    for scenario in config.scenarios:
        for seed in config.seeds:
            dataset = generate_multiscale_simulation(
                seed=seed,
                scenario=scenario,
                n_train_per_class=config.n_train_per_class,
                n_test_per_class=config.n_test_per_class,
                image_shape=config.image_shape,
                signal_strength=config.signal_strength,
                noise_scale=config.noise_scale,
                max_rotation_degrees=config.max_rotation_degrees,
                max_shift_pixels=config.max_shift_pixels,
            )
            for method, model in _models(config, seed).items():
                if method not in config.methods:
                    continue
                method_rows, arrays = evaluate_multiscale_model(
                    model, dataset, method=method
                )
                rows.extend(method_rows)
                if seed == config.seeds[0]:
                    np.savez_compressed(
                        output / f"example_{scenario}_{method}.npz", **arrays
                    )
    _write_csv(output / "level_metrics.csv", rows)
    (output / "run_manifest.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "run_id": output.name,
                "n_metric_rows": len(rows),
                "level_bands": level_bands(config.max_levels),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return output
