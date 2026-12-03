"""Generate the revised four-class Fashion-MNIST decomposition figure."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(PROJECT_ROOT / "src"),
]

import matplotlib.pyplot as plt
import numpy as np

from ibsdcode.benchmark_search import BenchmarkSearchConfig, load_fashion_benchmark
from ibsdcode.definitive_protocol import replication_seeds
from ibsdcode.realdata import balanced_subsample
from ibsdcode.representation import IBSDTransformer


CLASS_NAMES = {0: "T-shirt/top", 2: "Pullover", 4: "Coat", 6: "Shirt"}
DATA = PROJECT_ROOT / "data" / "fashion-mnist"
RUN = PROJECT_ROOT / "results" / "post_jasa_fashion_upper_body_full"


def medoid_by_class(
    images: np.ndarray, labels: np.ndarray
) -> tuple[np.ndarray, list[dict[str, object]]]:
    selected = []
    records: list[dict[str, object]] = []
    for label, name in CLASS_NAMES.items():
        locations = np.flatnonzero(labels == label)
        class_images = images[locations]
        center = np.mean(class_images, axis=0)
        distances = np.sum((class_images - center) ** 2, axis=(1, 2))
        local_index = int(np.argmin(distances))
        selected.append(class_images[local_index])
        records.append(
            {
                "class_label": label,
                "class_name": name,
                "validation_split_position": int(locations[local_index]),
                "squared_distance_to_class_mean": float(distances[local_index]),
                "selection_rule": "minimum squared pixel distance to validation-class mean",
            }
        )
    return np.asarray(selected), records


def reference_training_sample(
    split: tuple[np.ndarray, np.ndarray]
) -> np.ndarray:
    images, labels = split
    mask = np.isin(labels, (0, 2))
    pair_images = images[mask]
    pair_labels = (labels[mask] == 2).astype(np.int64)
    sample, _ = balanced_subsample(
        pair_images, pair_labels, 10, replication_seeds(30)[0]
    )
    return sample


def main() -> None:
    audit = json.loads((RUN / "audit.json").read_text(encoding="utf-8"))
    if audit.get("status") != "complete" or audit.get("observed_rows") != 720:
        raise RuntimeError("the definitive 30-draw run is not complete")

    config = BenchmarkSearchConfig()
    splits, _ = load_fashion_benchmark(config, DATA)
    validation_images, validation_labels = splits["validation"]
    medoids, records = medoid_by_class(validation_images, validation_labels)

    transformer = IBSDTransformer(
        max_levels=4,
        residual_tolerance=1e-14,
        basis_strategy="hierarchical",
        detail_coordinate_system="pivoted",
    ).fit(reference_training_sample(splits["train"]))
    if transformer.n_levels_ != 4:
        raise RuntimeError(f"expected four levels, found {transformer.n_levels_}")

    features = transformer.transform(medoids)
    levels = []
    for level_slice, basis in zip(
        transformer.level_slices_, transformer.bases_, strict=True
    ):
        level = (features[:, level_slice] @ basis.design.T).reshape(
            len(medoids), *transformer.image_shape_
        )
        levels.append(level)
    level_array = np.stack(levels, axis=1)
    reconstruction = np.sum(level_array, axis=1)
    residual = medoids - reconstruction

    columns = [
        "Input",
        "Level 1",
        "Level 2",
        "Level 3",
        "Level 4",
        "Reconstruction",
        "Boundary",
    ]
    figure, axes = plt.subplots(4, len(columns), figsize=(13.6, 7.6))
    for row, (_, name) in enumerate(CLASS_NAMES.items()):
        panels = [
            medoids[row],
            *level_array[row],
            reconstruction[row],
            residual[row],
        ]
        for column, panel in enumerate(panels):
            axis = axes[row, column]
            if column in (0, 5):
                axis.imshow(panel, cmap="gray", vmin=0.0, vmax=1.0)
            else:
                limit = max(float(np.max(np.abs(panel))), np.finfo(float).eps)
                axis.imshow(panel, cmap="RdBu_r", vmin=-limit, vmax=limit)
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_visible(False)
        axes[row, 0].set_ylabel(name, fontsize=12, rotation=90, labelpad=9)
    for axis, title in zip(axes[0], columns, strict=True):
        axis.set_title(title, fontsize=12)
    figure.suptitle(
        "IBSD decomposition of validation-set class medoids",
        fontsize=15,
        y=0.99,
    )
    figure.text(
        0.5,
        0.012,
        "Boundary denotes the terminal residual; level and boundary panels are independently scaled, while input and reconstruction use [0, 1].",
        ha="center",
        fontsize=9.5,
    )
    figure.tight_layout(rect=(0.02, 0.035, 1, 0.96), w_pad=0.35, h_pad=0.35)
    figure.savefig(RUN / "figure5_upper_body_decomposition.png", dpi=240, bbox_inches="tight")
    figure.savefig(RUN / "figure5_upper_body_decomposition.pdf", bbox_inches="tight")
    plt.close(figure)

    np.savez_compressed(
        RUN / "figure5_data.npz",
        images=medoids,
        level_reconstructions=level_array,
        reconstruction=reconstruction,
        residual=residual,
    )
    metadata = {
        "source_split": "Fashion-MNIST validation split created from the official training set",
        "fashion_split_seed": config.fashion_split_seed,
        "reference_training_pair": "T-shirt/top--Pullover",
        "reference_draw": 1,
        "reference_data_seed": replication_seeds(30)[0],
        "basis_strategy": transformer.basis_strategy,
        "detail_coordinate_system": transformer.detail_coordinate_system,
        "n_levels": transformer.n_levels_,
        "basis_counts": transformer.basis_counts_,
        "n_features_out": transformer.n_features_out_,
        "representatives": records,
    }
    (RUN / "figure5_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
