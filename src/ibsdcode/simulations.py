"""Reproducible paired simulation families for IBSD experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter, maximum_filter, rotate, shift

from .basis import hierarchical_spline_detail_bases, tensor_product_basis


FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class SimulationDataset:
    """One paired training sample and multiple matched test conditions."""

    family: str
    scenario: str
    seed: int
    X_train: FloatArray
    y_train: IntArray
    X_tests: Mapping[str, FloatArray]
    y_test: IntArray
    condition_severity: Mapping[str, float]
    metadata: Mapping[str, object]


def _balanced_labels(n_per_class: int, rng: np.random.Generator) -> IntArray:
    if isinstance(n_per_class, bool) or not isinstance(n_per_class, (int, np.integer)):
        raise TypeError("n_per_class must be an integer")
    if n_per_class < 2:
        raise ValueError("n_per_class must be at least two")
    labels = np.repeat(np.asarray([0, 1], dtype=np.int64), n_per_class)
    return labels[rng.permutation(labels.size)]


def generate_coefficient_simulation(
    *,
    seed: int,
    n_train_per_class: int = 20,
    n_test_per_class: int = 100,
    image_shape: tuple[int, int] = (16, 16),
    initial_basis_count: int = 4,
    growth_factor: int = 2,
    n_levels: int = 4,
    scenario: str = "grouped",
    signal_strength: float = 1.25,
    pixel_noise: float = 1.0,
    basis_strategy: str = "hierarchical",
    detail_coordinate_system: str = "pivoted",
) -> SimulationDataset:
    """Generate images with a known population IBSD logistic coefficient.

    The coefficient pattern is defined on the population-standardized IBSD
    feature scale used by homogeneity pursuit. ``grouped`` uses three repeated
    values within each level. ``continuous`` uses a smooth gradient and
    deliberately violates the exact-group assumption.
    """

    if scenario not in {"grouped", "continuous"}:
        raise ValueError("scenario must be 'grouped' or 'continuous'")
    if basis_strategy not in {"complete", "hierarchical"}:
        raise ValueError("basis_strategy must be 'complete' or 'hierarchical'")
    for name, value in (
        ("signal_strength", signal_strength),
        ("pixel_noise", pixel_noise),
    ):
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")

    rng = np.random.default_rng(seed)
    n_pixels = int(np.prod(image_shape))
    residual_operator = np.eye(n_pixels)
    feature_blocks = []
    beta_blocks = []
    true_group_blocks = []
    basis_counts = tuple(
        int(initial_basis_count * growth_factor**level)
        for level in range(n_levels)
    )
    if basis_strategy == "hierarchical":
        bases = hierarchical_spline_detail_bases(
            image_shape,
            basis_counts,
            degree=1,
            coordinate_system=detail_coordinate_system,
            rcond=1e-12,
        )
    else:
        bases = tuple(
            tensor_product_basis(image_shape, count, degree=1)
            for count in basis_counts
        )
    for level, (count, basis) in enumerate(
        zip(basis_counts, bases, strict=True)
    ):
        pseudoinverse = np.linalg.pinv(basis.design, rcond=1e-12)
        feature_blocks.append(residual_operator @ pseudoinverse.T)
        residual_operator = residual_operator @ (
            np.eye(n_pixels) - pseudoinverse.T @ basis.design.T
        )
        if scenario == "grouped":
            block = np.zeros(count, dtype=np.float64)
            quarter = max(1, count // 4)
            block[:quarter] = -1.0
            block[-quarter:] = 1.0
            group_labels = np.where(block < 0, 0, np.where(block > 0, 2, 1))
        else:
            block = np.linspace(-1.0, 1.0, count, dtype=np.float64)
            group_labels = np.arange(count)
        beta_blocks.append(block / np.sqrt(count))
        true_group_blocks.append(group_labels)
    feature_operator = np.concatenate(feature_blocks, axis=1)
    coefficient_pattern = np.concatenate(beta_blocks)
    conditional_feature_covariance = feature_operator.T @ feature_operator
    conditional_feature_scales = np.sqrt(np.diag(conditional_feature_covariance))
    if np.any(conditional_feature_scales <= np.finfo(float).eps):
        raise RuntimeError("IBSD feature operator contains a zero-variance coordinate")

    # For A = F'X, the pooled feature variance includes both the conditional
    # noise variance and the variance of the two class means. The pooled
    # scales consequently depend on the discriminating direction. Solve this
    # deterministic fixed-point relation so that the target pattern is exact
    # on the same population-standardized scale used by the fitted methods.
    feature_scales = conditional_feature_scales.copy()
    for _ in range(1000):
        direction_coefficients = coefficient_pattern / feature_scales
        unnormalized_direction = feature_operator @ direction_coefficients
        direction_norm = float(np.linalg.norm(unnormalized_direction))
        if direction_norm <= np.finfo(float).eps:
            raise RuntimeError("constructed multilevel discriminant is numerically zero")
        candidate_direction = unnormalized_direction / direction_norm
        feature_mean = signal_strength * feature_operator.T @ candidate_direction
        updated_scales = np.sqrt(
            np.diag(conditional_feature_covariance) + feature_mean**2
        )
        if np.max(np.abs(updated_scales - feature_scales)) <= 1e-13:
            feature_scales = updated_scales
            break
        feature_scales = updated_scales
    else:
        raise RuntimeError("population feature-scale fixed point did not converge")

    direction_coefficients = coefficient_pattern / feature_scales
    pixel_direction = feature_operator @ direction_coefficients
    direction_norm = float(np.linalg.norm(pixel_direction))
    if direction_norm <= np.finfo(float).eps:
        raise RuntimeError("constructed multilevel discriminant is numerically zero")
    pixel_direction /= direction_norm
    population_original_beta = (
        2.0 * signal_strength / direction_norm
    ) * direction_coefficients
    population_standardized_beta = (
        2.0 * signal_strength / direction_norm
    ) * coefficient_pattern

    def image_sample(labels: IntArray, noise: float) -> FloatArray:
        signed = 2.0 * labels - 1.0
        flattened = signed[:, None] * signal_strength * pixel_direction
        flattened += rng.normal(scale=noise, size=(labels.size, n_pixels))
        return flattened.reshape(labels.size, *image_shape)

    y_train = _balanced_labels(n_train_per_class, rng)
    X_train = image_sample(y_train, pixel_noise)
    y_test = _balanced_labels(n_test_per_class, rng)
    clean = image_sample(y_test, pixel_noise)
    high_noise = image_sample(y_test, 1.8 * pixel_noise)

    return SimulationDataset(
        family="coefficient",
        scenario=scenario,
        seed=int(seed),
        X_train=np.asarray(X_train, dtype=np.float64),
        y_train=y_train,
        X_tests={"clean": clean, "high_noise": high_noise},
        y_test=y_test,
        condition_severity={"clean": 0.0, "high_noise": 1.0},
        metadata={
            "image_shape": image_shape,
            "basis_counts": tuple(
                initial_basis_count * growth_factor**level for level in range(n_levels)
            ),
            "basis_strategy": basis_strategy,
            "detail_coordinate_system": (
                detail_coordinate_system if basis_strategy == "hierarchical" else None
            ),
            "coefficient_pattern": coefficient_pattern,
            "true_original_beta": population_original_beta,
            "true_standardized_beta": population_standardized_beta,
            "true_beta": population_standardized_beta,
            "true_groups_by_level": tuple(true_group_blocks),
            "feature_operator": feature_operator,
            "conditional_feature_covariance": conditional_feature_covariance,
            "feature_covariance": (
                conditional_feature_covariance
                + np.outer(
                    signal_strength * feature_operator.T @ pixel_direction,
                    signal_strength * feature_operator.T @ pixel_direction,
                )
            ),
            "conditional_feature_scales": conditional_feature_scales,
            "feature_scales": feature_scales,
            "population_target_identified": bool(
                np.linalg.matrix_rank(feature_operator, tol=1e-10)
                == feature_operator.shape[1]
            ),
            "pixel_discriminant_direction": pixel_direction,
            "signal_strength": signal_strength,
            "pixel_noise": pixel_noise,
        },
    )


def generate_identified_logistic_simulation(
    *,
    seed: int,
    n_train_per_class: int = 20,
    n_test_per_class: int = 500,
    image_shape: tuple[int, int] = (16, 16),
    initial_basis_count: int = 4,
    growth_factor: int = 2,
    n_levels: int = 4,
    scenario: str = "grouped",
    signal_strength: float = 1.5,
    detail_coordinate_system: str = "pivoted",
) -> SimulationDataset:
    """Generate an identified logistic model on standardized IBSD features.

    Images are sampled from an isotropic Gaussian distribution. Binary labels
    follow a logistic model whose population-standardized hierarchical IBSD
    coefficients are either exactly grouped or continuously varying. Balanced
    case-control samples are drawn from this joint model; because the marginal
    class probability is one half, this preserves the logistic slopes.
    """

    if scenario not in {"grouped", "continuous"}:
        raise ValueError("scenario must be 'grouped' or 'continuous'")
    if not np.isfinite(signal_strength) or signal_strength <= 0:
        raise ValueError("signal_strength must be finite and positive")
    for name, value in (
        ("n_train_per_class", n_train_per_class),
        ("n_test_per_class", n_test_per_class),
        ("n_levels", n_levels),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise TypeError(f"{name} must be an integer")
        if value < 1:
            raise ValueError(f"{name} must be positive")

    rng = np.random.default_rng(seed)
    n_pixels = int(np.prod(image_shape))
    basis_counts = tuple(
        int(initial_basis_count * growth_factor**level)
        for level in range(n_levels)
    )
    bases = hierarchical_spline_detail_bases(
        image_shape,
        basis_counts,
        degree=1,
        coordinate_system=detail_coordinate_system,
        rcond=1e-12,
    )
    residual_operator = np.eye(n_pixels)
    feature_blocks: list[FloatArray] = []
    for basis in bases:
        pseudoinverse = np.linalg.pinv(basis.design, rcond=1e-12)
        feature_blocks.append(residual_operator @ pseudoinverse.T)
        residual_operator = residual_operator @ (
            np.eye(n_pixels) - pseudoinverse.T @ basis.design.T
        )
    feature_operator = np.concatenate(feature_blocks, axis=1)
    covariance = feature_operator.T @ feature_operator
    feature_scales = np.sqrt(np.diag(covariance))
    standardized_covariance = covariance / np.outer(feature_scales, feature_scales)

    coefficient_blocks: list[FloatArray] = []
    true_group_blocks: list[IntArray] = []
    for count in basis_counts:
        if scenario == "grouped":
            block = np.zeros(count, dtype=np.float64)
            quarter = max(1, count // 4)
            block[:quarter] = -1.0
            block[-quarter:] = 1.0
            group_labels = np.where(block < 0, 0, np.where(block > 0, 2, 1))
        else:
            block = np.linspace(-1.0, 1.0, count, dtype=np.float64)
            group_labels = np.arange(count, dtype=np.int64)
        coefficient_blocks.append(block / np.sqrt(count))
        true_group_blocks.append(np.asarray(group_labels, dtype=np.int64))
    standardized_beta = np.concatenate(coefficient_blocks)
    logit_variance = float(
        standardized_beta @ standardized_covariance @ standardized_beta
    )
    standardized_beta *= signal_strength / np.sqrt(logit_variance)
    original_beta = standardized_beta / feature_scales

    def balanced_sample(n_per_class: int) -> tuple[FloatArray, IntArray]:
        class_images: list[list[FloatArray]] = [[], []]
        remaining = [n_per_class, n_per_class]
        while remaining[0] or remaining[1]:
            batch_size = max(256, 4 * sum(remaining))
            flattened = rng.normal(size=(batch_size, n_pixels))
            features = flattened @ feature_operator
            logits = (features / feature_scales) @ standardized_beta
            probabilities = 1.0 / (1.0 + np.exp(-logits))
            labels = (rng.random(batch_size) < probabilities).astype(np.int64)
            for label in (0, 1):
                if remaining[label] == 0:
                    continue
                available = flattened[labels == label]
                take = min(remaining[label], available.shape[0])
                class_images[label].extend(available[:take])
                remaining[label] -= take
        images = np.vstack(
            (
                np.asarray(class_images[0], dtype=np.float64),
                np.asarray(class_images[1], dtype=np.float64),
            )
        )
        labels = np.repeat(np.asarray([0, 1], dtype=np.int64), n_per_class)
        permutation = rng.permutation(labels.size)
        return (
            images[permutation].reshape(labels.size, *image_shape),
            labels[permutation],
        )

    X_train, y_train = balanced_sample(n_train_per_class)
    X_test, y_test = balanced_sample(n_test_per_class)
    return SimulationDataset(
        family="identified_logistic",
        scenario=scenario,
        seed=int(seed),
        X_train=X_train,
        y_train=y_train,
        X_tests={"clean": X_test},
        y_test=y_test,
        condition_severity={"clean": 0.0},
        metadata={
            "image_shape": image_shape,
            "basis_counts": basis_counts,
            "basis_strategy": "hierarchical",
            "detail_coordinate_system": detail_coordinate_system,
            "true_standardized_beta": standardized_beta,
            "true_original_beta": original_beta,
            "true_beta": standardized_beta,
            "true_groups_by_level": tuple(true_group_blocks),
            "feature_operator": feature_operator,
            "feature_scales": feature_scales,
            "signal_strength": float(signal_strength),
        },
    )


def _shape_template(
    label: int,
    shape: tuple[int, int],
    thickness: int = 2,
    pattern: str = "bars",
) -> FloatArray:
    height, width = shape
    image = np.zeros(shape, dtype=np.float64)
    row_mid, column_mid = height // 2, width // 2
    if pattern == "bars":
        if label == 0:
            image[:, max(0, column_mid - thickness // 2) : column_mid + (thickness + 1) // 2] = 1.0
        else:
            image[max(0, row_mid - thickness // 2) : row_mid + (thickness + 1) // 2, :] = 1.0
        return image
    if pattern != "tee_ell":
        raise ValueError("pattern must be 'bars' or 'tee_ell'")
    top, bottom = height // 4, 3 * height // 4
    left, right = width // 4, 3 * width // 4
    half = max(1, thickness // 2)
    if label == 0:  # T
        image[top - half : top + half + 1, left:right] = 1.0
        image[top:bottom, column_mid - half : column_mid + half + 1] = 1.0
    else:  # L
        image[top:bottom, left - half : left + half + 1] = 1.0
        image[bottom - half : bottom + half + 1, left:right] = 1.0
    return image


def _individual_shapes(
    labels: IntArray,
    shape: tuple[int, int],
    rng: np.random.Generator,
    *,
    pattern: str,
    signal_scale: float,
) -> FloatArray:
    images = np.empty((labels.size, *shape), dtype=np.float64)
    for index, label in enumerate(labels):
        base = signal_scale * _shape_template(int(label), shape, pattern=pattern)
        moved = shift(
            base,
            shift=rng.uniform(-1.0, 1.0, size=2),
            order=1,
            mode="constant",
            cval=0.0,
            prefilter=False,
        )
        images[index] = rotate(
            moved,
            angle=float(rng.uniform(-7.0, 7.0)),
            reshape=False,
            order=1,
            mode="constant",
            cval=0.0,
            prefilter=False,
        )
    return images


def _partially_occlude(
    images: FloatArray,
    rng: np.random.Generator,
    *,
    square_size: int,
) -> FloatArray:
    """Remove a square centered on a randomly selected foreground location."""

    height, width = images.shape[1:]
    output = images.copy()
    for index, image in enumerate(images):
        foreground = np.argwhere(image >= 0.25 * float(np.max(image)))
        center_row, center_column = foreground[int(rng.integers(foreground.shape[0]))]
        row_start = int(np.clip(center_row - square_size // 2, 0, height - square_size))
        column_start = int(
            np.clip(center_column - square_size // 2, 0, width - square_size)
        )
        output[
            index,
            row_start : row_start + square_size,
            column_start : column_start + square_size,
        ] = 0.0
    return output


def generate_shape_simulation(
    *,
    seed: int,
    n_train_per_class: int = 20,
    n_test_per_class: int = 100,
    image_shape: tuple[int, int] = (16, 16),
    noise_scale: float = 0.35,
    high_noise_scale: float | None = None,
    pattern: str = "bars",
    signal_scale: float = 1.0,
    include_candidate_conditions: bool = False,
    replacement_condition: str | None = None,
    stress_condition: str = "high_noise",
    impulse_probability: float = 0.10,
    stroke_filter_size: int = 3,
    occlusion_size: int = 4,
) -> SimulationDataset:
    """Generate paired geometric-shape images with matched perturbations."""

    if not np.isfinite(noise_scale) or noise_scale < 0:
        raise ValueError("noise_scale must be finite and nonnegative")
    if stress_condition not in {"high_noise", "impulse_corruption"}:
        raise ValueError(
            "stress_condition must be 'high_noise' or 'impulse_corruption'"
        )
    resolved_high_noise_scale = (
        2.0 * noise_scale if high_noise_scale is None else high_noise_scale
    )
    if stress_condition == "high_noise" and (
        not np.isfinite(resolved_high_noise_scale) or resolved_high_noise_scale <= 0
    ):
        raise ValueError(
            "high_noise_scale must be finite and positive; provide it explicitly "
            "when noise_scale is zero"
        )
    if not np.isfinite(impulse_probability) or not 0 < impulse_probability < 1:
        raise ValueError("impulse_probability must lie strictly between zero and one")
    if pattern not in {"bars", "tee_ell"}:
        raise ValueError("pattern must be 'bars' or 'tee_ell'")
    if not np.isfinite(signal_scale) or signal_scale <= 0:
        raise ValueError("signal_scale must be finite and positive")
    if stroke_filter_size < 2 or stroke_filter_size % 2 == 0:
        raise ValueError("stroke_filter_size must be an odd integer of at least 3")
    if occlusion_size < 1 or occlusion_size > min(image_shape):
        raise ValueError("occlusion_size must fit inside the image")
    if replacement_condition not in {None, "stroke_width", "partial_occlusion"}:
        raise ValueError(
            "replacement_condition must be None, 'stroke_width', or "
            "'partial_occlusion'"
        )
    if include_candidate_conditions and replacement_condition is not None:
        raise ValueError(
            "include_candidate_conditions and replacement_condition cannot both be set"
        )
    rng = np.random.default_rng(seed)
    y_train = _balanced_labels(n_train_per_class, rng)
    train_signal = _individual_shapes(
        y_train, image_shape, rng, pattern=pattern, signal_scale=signal_scale
    )
    X_train = train_signal + rng.normal(scale=noise_scale, size=train_signal.shape)

    y_test = _balanced_labels(n_test_per_class, rng)
    test_signal = _individual_shapes(
        y_test, image_shape, rng, pattern=pattern, signal_scale=signal_scale
    )
    base_noise = rng.normal(scale=noise_scale, size=test_signal.shape)
    clean = test_signal + base_noise
    if stress_condition == "high_noise":
        stress_images = test_signal + rng.normal(
            scale=resolved_high_noise_scale, size=test_signal.shape
        )
    else:
        stress_images = test_signal.copy()
        selected = rng.random(test_signal.shape) < impulse_probability
        salt = rng.random(test_signal.shape) < 0.5
        stress_images[selected & salt] = signal_scale
        stress_images[selected & ~salt] = 0.0
    translation_vectors = rng.choice([-1.0, 1.0], size=(test_signal.shape[0], 2)) * 2.5
    translated = np.stack(
        [
            shift(image, vector, order=1, mode="constant", cval=0.0, prefilter=False)
            for image, vector in zip(test_signal, translation_vectors, strict=True)
        ]
    ) + base_noise
    rotated = np.stack(
        [rotate(image, 25.0, reshape=False, order=1, mode="constant", cval=0.0, prefilter=False) for image in test_signal]
    ) + base_noise
    blurred = np.stack([gaussian_filter(image, sigma=1.2) for image in test_signal]) + base_noise
    X_tests = {
        "clean": clean,
        stress_condition: stress_images,
        "translation": translated,
        "rotation": rotated,
        "blur": blurred,
    }
    condition_severity = {
        "clean": 0.0,
        "blur": 0.45,
        "translation": 0.65,
        "rotation": 0.80,
        stress_condition: 1.0,
    }
    if include_candidate_conditions:
        X_tests["stroke_width"] = maximum_filter(
            test_signal,
            size=(1, stroke_filter_size, stroke_filter_size),
            mode="constant",
            cval=0.0,
        ) + base_noise
        X_tests["partial_occlusion"] = _partially_occlude(
            test_signal, rng, square_size=occlusion_size
        ) + base_noise
        condition_severity.update({"stroke_width": 0.65, "partial_occlusion": 0.65})
    elif replacement_condition is not None:
        del X_tests["translation"]
        del condition_severity["translation"]
        if replacement_condition == "stroke_width":
            X_tests["stroke_width"] = maximum_filter(
                test_signal,
                size=(1, stroke_filter_size, stroke_filter_size),
                mode="constant",
                cval=0.0,
            ) + base_noise
        else:
            X_tests["partial_occlusion"] = _partially_occlude(
                test_signal, rng, square_size=occlusion_size
            ) + base_noise
        condition_severity[replacement_condition] = 0.65
    return SimulationDataset(
        family="shape",
        scenario=pattern,
        seed=int(seed),
        X_train=np.asarray(X_train, dtype=np.float64),
        y_train=y_train,
        X_tests=X_tests,
        y_test=y_test,
        condition_severity=condition_severity,
        metadata={
            "image_shape": image_shape,
            "noise_scale": noise_scale,
            "high_noise_scale": resolved_high_noise_scale,
            "stress_condition": stress_condition,
            "impulse_probability": impulse_probability,
            "pattern": pattern,
            "signal_scale": signal_scale,
            "include_candidate_conditions": include_candidate_conditions,
            "replacement_condition": replacement_condition,
            "stroke_filter_size": stroke_filter_size,
            "occlusion_size": occlusion_size,
        },
    )
