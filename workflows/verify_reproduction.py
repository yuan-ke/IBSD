"""Verify completed runs and compare their summaries with archived results."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
REFERENCE = ROOT / "reference_outputs" / "results"

COMPARISONS = {
    RESULTS / "post_jasa_definitive_full" / "models12" / "summary.csv": REFERENCE / "models12_summary.csv",
    RESULTS / "post_jasa_definitive_full" / "model3" / "condition_summary.csv": REFERENCE / "model3_condition_summary.csv",
    RESULTS / "post_jasa_definitive_full" / "model3" / "aggregate_summary.csv": REFERENCE / "model3_aggregate_summary.csv",
    RESULTS / "post_jasa_definitive_full" / "model4" / "scenario_summary.csv": REFERENCE / "model4_scenario_summary.csv",
    RESULTS / "post_jasa_definitive_full" / "model4" / "level_summary.csv": REFERENCE / "model4_level_summary.csv",
    RESULTS / "post_jasa_fashion_upper_body_full" / "task_summary.csv": REFERENCE / "fashion_task_summary.csv",
}


def compare_csv(observed_path: Path, expected_path: Path) -> None:
    observed = pd.read_csv(observed_path).sort_values(list(pd.read_csv(observed_path).columns)).reset_index(drop=True)
    expected = pd.read_csv(expected_path).sort_values(list(pd.read_csv(expected_path).columns)).reset_index(drop=True)
    if list(observed.columns) != list(expected.columns) or observed.shape != expected.shape:
        raise AssertionError(f"structure differs: {observed_path.name}")
    for column in observed.columns:
        if pd.api.types.is_numeric_dtype(expected[column]):
            if not np.allclose(observed[column], expected[column], rtol=1e-9, atol=1e-11, equal_nan=True):
                raise AssertionError(f"numeric values differ: {observed_path.name}:{column}")
        elif not observed[column].fillna("").equals(expected[column].fillna("")):
            raise AssertionError(f"labels differ: {observed_path.name}:{column}")


def main() -> None:
    audits = (
        RESULTS / "post_jasa_definitive_full" / "audit.json",
        RESULTS / "post_jasa_fashion_upper_body_full" / "audit.json",
    )
    for path in audits:
        result = json.loads(path.read_text(encoding="utf-8"))
        if result.get("status") != "complete":
            raise AssertionError(f"incomplete run: {path}")
    for observed, expected in COMPARISONS.items():
        compare_csv(observed, expected)
    expected_figures = {"classification_models.png", "model3_perturbations.png", "model4_signal_design.png", "simulation_explanation_summary.png", "fashion_decomposition.png", "controlled_decomposition.png"}
    produced = {path.name for path in (ROOT / "paper_outputs" / "figures").glob("*.png")}
    if not expected_figures <= produced:
        raise AssertionError(f"missing figures: {sorted(expected_figures - produced)}")
    print("All completed runs, summary values, and manuscript figures passed verification.")


if __name__ == "__main__":
    main()
