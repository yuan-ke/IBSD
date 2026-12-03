"""Regenerate every figure included in the JMLR manuscript."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ibsdcode.experiments import Model3OcclusionConfig, _make_dataset
from ibsdcode.explainability_experiments import generate_multiscale_simulation
from ibsdcode.explainability_reporting import plot_decomposition_gallery
from ibsdcode.simulations import generate_coefficient_simulation

OUTPUT = ROOT / "paper_outputs" / "figures"
RESULTS = ROOT / "results"
MODEL4 = RESULTS / "post_jasa_definitive_full" / "model4"


def classification_models() -> None:
    scenarios = (("grouped", "Model 1"), ("continuous", "Model 2"))
    datasets = [
        generate_coefficient_simulation(
            seed=2026,
            n_train_per_class=10,
            n_test_per_class=250,
            image_shape=(16, 16),
            n_levels=4,
            scenario=scenario,
            basis_strategy="hierarchical",
        )
        for scenario, _ in scenarios
    ]
    differences = [
        2.0 * float(data.metadata["signal_strength"])
        * np.asarray(data.metadata["pixel_discriminant_direction"])
        for data in datasets
    ]
    samples = []
    for data in datasets:
        labels = np.asarray(data.y_test)
        images = np.asarray(data.X_tests["clean"])
        samples.extend(images[np.flatnonzero(labels == label)[0]] for label in (0, 1))
    mean_limit = max(float(np.max(np.abs(value))) for value in differences)
    sample_limit = max(float(np.max(np.abs(value))) for value in samples)
    fig, axes = plt.subplots(
        2, 4, figsize=(10.8, 5.4),
        gridspec_kw={"width_ratios": (1.30, 1.0, 1.0, 1.0), "wspace": 0.10, "hspace": 0.36},
    )
    colors = plt.cm.viridis(np.linspace(0.15, 0.85, 4))
    for row, ((_, label), data, difference) in enumerate(zip(scenarios, datasets, differences, strict=True)):
        counts = tuple(int(value) for value in data.metadata["basis_counts"])
        beta = np.asarray(data.metadata["true_beta"], dtype=float)
        start = 0
        for level, (count, color) in enumerate(zip(counts, colors, strict=True), 1):
            stop = start + count
            axes[row, 0].plot(
                np.arange(start, stop), beta[start:stop] * np.sqrt(count),
                color=color, linewidth=3.0, label=f"Level {level}" if row == 0 else None,
            )
            if stop < beta.size:
                axes[row, 0].axvline(stop - 0.5, color="0.8", linewidth=0.7)
            start = stop
        axes[row, 0].axhline(0, color="0.35", linewidth=0.6)
        axes[row, 0].set_ylim(-1.15, 1.15)
        axes[row, 0].set_xlabel("Coefficient index", fontsize=12)
        axes[row, 0].set_ylabel(f"{label}\nCoefficient value", fontsize=12)
        axes[row, 0].tick_params(axis="both", labelsize=11)
        axes[row, 0].grid(alpha=0.15)
        axes[row, 1].imshow(difference.reshape(data.metadata["image_shape"]), cmap="RdBu_r", vmin=-mean_limit, vmax=mean_limit)
        labels = np.asarray(data.y_test)
        images = np.asarray(data.X_tests["clean"])
        for column, class_label in ((2, 0), (3, 1)):
            index = int(np.flatnonzero(labels == class_label)[0])
            axes[row, column].imshow(images[index], cmap="gray", vmin=-sample_limit, vmax=sample_limit)
        for column in (1, 2, 3):
            axes[row, column].set_xticks([])
            axes[row, column].set_yticks([])
    for column, title in enumerate(("True coefficients design", "Population mean difference", "Class 0 example", "Class 1 example")):
        axes[0, column].set_title(title, fontsize=13, pad=8)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=11)
    fig.subplots_adjust(left=0.105, right=0.995, top=0.90, bottom=0.18)
    fig.savefig(OUTPUT / "classification_models.png", dpi=220)
    plt.close(fig)


def model3_gallery() -> None:
    data = _make_dataset(Model3OcclusionConfig(n_train_per_class=10, n_test_per_class=250), "shape_hard", 2026)
    conditions = (("clean", "Clean"), ("blur", "Blur"), ("partial_occlusion", "Partial occlusion"), ("rotation", "Rotation"), ("impulse_corruption", "10% impulse"))
    figure, axes = plt.subplots(2, 5, figsize=(12.0, 4.9), constrained_layout=True)
    for row, label in enumerate((0, 1)):
        index = int(np.flatnonzero(data.y_test == label)[0])
        for column, (condition, title) in enumerate(conditions):
            axes[row, column].imshow(data.X_tests[condition][index], cmap="gray", vmin=0.0, vmax=1.0)
            axes[row, column].set_xticks([]); axes[row, column].set_yticks([])
            if row == 0:
                axes[row, column].set_title(title, fontsize=14)
        axes[row, 0].set_ylabel("T" if label == 0 else "L", fontsize=15)
    figure.savefig(OUTPUT / "model3_perturbations.png", dpi=240, bbox_inches="tight")
    plt.close(figure)


def model4_design() -> None:
    data = generate_multiscale_simulation(seed=2026, scenario="mixed")
    components = {name: np.asarray(value, dtype=float) for name, value in zip(data.component_names, data.component_templates, strict=True)}
    contrasts = {"Coarse": components["coarse"], "Intermediate": components["intermediate"], "Fine": components["fine"], "Mixed": sum(components.values()) / np.sqrt(3.0)}
    component_masks = {name: np.abs(value) >= 0.22 * float(np.max(np.abs(value))) for name, value in components.items()}
    masks = {"Coarse": component_masks["coarse"], "Intermediate": component_masks["intermediate"], "Fine": component_masks["fine"], "Mixed": np.logical_or.reduce(tuple(component_masks.values()))}
    figure, axes = plt.subplots(2, 4, figsize=(10.4, 5.0), gridspec_kw={"wspace": 0.08, "hspace": 0.18})
    for column, (name, contrast) in enumerate(contrasts.items()):
        axes[0, column].imshow(contrast / float(np.max(np.abs(contrast))), cmap="RdBu_r", vmin=-1, vmax=1)
        axes[1, column].imshow(masks[name], cmap="Greys", vmin=0, vmax=1)
        axes[0, column].set_title(name, fontsize=13, pad=7)
        for row in range(2):
            axes[row, column].set_xticks([]); axes[row, column].set_yticks([])
    axes[0, 0].set_ylabel("Signed contrast", fontsize=12)
    axes[1, 0].set_ylabel("Signal mask", fontsize=12)
    figure.subplots_adjust(left=0.09, right=0.99, top=0.91, bottom=0.03)
    figure.savefig(OUTPUT / "model4_signal_design.png", dpi=240)
    plt.close(figure)


def model4_summary() -> None:
    level = pd.read_csv(MODEL4 / "level_summary.csv")
    scenario = pd.read_csv(MODEL4 / "scenario_summary.csv")
    methods = (("c_ibsd", "C-IBSD", "#0072B2"), ("f_ibsd", "F-IBSD", "#D55E00"))
    scenarios = ("coarse", "intermediate", "fine", "mixed")
    labels = ("Coarse", "Intermediate", "Fine", "Mixed")
    figure, axes = plt.subplots(2, 2, figsize=(11.2, 8.0))
    for name, label in zip(scenarios, labels, strict=True):
        block = level[level.scenario == name].groupby("level", as_index=False)["mean_absolute_contribution_mass_mean"].mean()
        axes[0, 0].plot(block.level, block.mean_absolute_contribution_mass_mean, marker="o", linewidth=1.9, label=label)
    axes[0, 0].set_title("Decision-mass profiles"); axes[0, 0].set_xlabel("Resolution level"); axes[0, 0].set_ylabel("Normalized mass"); axes[0, 0].set_xticks(range(1, 6)); axes[0, 0].legend(frameon=False, fontsize=9)
    locations = np.arange(4)
    for method, label, color in methods:
        block = scenario[scenario.method == method].set_index("scenario").loc[list(scenarios)]
        axes[0, 1].errorbar(locations, block.resolution_centroid_mean, yerr=block.resolution_centroid_sem, marker="o", linewidth=1.9, capsize=2, label=label, color=color)
    axes[0, 1].set_title("Resolution centroid"); axes[0, 1].set_ylabel("Mass-weighted level"); axes[0, 1].set_xticks(locations, labels); axes[0, 1].legend(frameon=False)
    for method, label, color in methods:
        gains = []
        for name in scenarios:
            block = level[(level.scenario == name) & (level.method == method)].set_index("level")
            gains.append(block.loc[2, "cumulative_log_loss_mean"] - block.loc[5, "cumulative_log_loss_mean"])
        axes[1, 0].plot(locations, gains, marker="o", linewidth=1.9, label=label, color=color)
    axes[1, 0].set_title("Predictive gain from levels 3--5"); axes[1, 0].set_ylabel("Decrease in test log loss"); axes[1, 0].set_xticks(locations, labels)
    width = 0.36
    for offset, (method, label, color) in enumerate(methods):
        block = scenario[scenario.method == method].set_index("scenario").loc[list(scenarios)]
        axes[1, 1].bar(locations + (offset - 0.5) * width, block.total_localization_rank_correlation_mean, width, yerr=block.total_localization_rank_correlation_sem, capsize=2, label=label, color=color)
    axes[1, 1].set_title("Spatial agreement"); axes[1, 1].set_ylabel("Mean rank correlation"); axes[1, 1].set_xticks(locations, labels)
    for axis in axes.flat:
        axis.grid(axis="y", color="0.88", linewidth=0.7); axis.spines[["top", "right"]].set_visible(False)
    handles, legend_labels = axes[0, 1].get_legend_handles_labels()
    figure.legend(handles, legend_labels, loc="lower center", ncol=2, frameon=False)
    figure.tight_layout(rect=(0, 0.05, 1, 1))
    figure.savefig(OUTPUT / "simulation_explanation_summary.png", dpi=240, bbox_inches="tight")
    plt.close(figure)
    plot_decomposition_gallery(MODEL4, OUTPUT / "controlled_decomposition.png")


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    classification_models(); model3_gallery(); model4_design(); model4_summary()
    fashion = RESULTS / "post_jasa_fashion_upper_body_full" / "figure5_upper_body_decomposition.png"
    shutil.copy2(fashion, OUTPUT / "fashion_decomposition.png")
    print(f"Wrote manuscript figures to {OUTPUT}")


if __name__ == "__main__":
    main()
