"""Integrity checks for the standalone public release."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_frozen_protocols_and_reference_summaries_are_present() -> None:
    protocols = {path.stem for path in (ROOT / "protocols").glob("*.json")}
    assert protocols == {
        "models12", "model3", "model4", "fashion_upper_body"
    }
    summaries = {path.name for path in (ROOT / "reference_outputs" / "results").glob("*.csv")}
    assert summaries == {
        "models12_summary.csv",
        "model3_condition_summary.csv",
        "model3_aggregate_summary.csv",
        "model4_scenario_summary.csv",
        "model4_level_summary.csv",
        "fashion_task_summary.csv",
    }


def test_release_excludes_regenerable_and_obsolete_artifacts() -> None:
    assert not (ROOT / "requirements.txt").exists()
    assert not (ROOT / "reference_outputs" / "figures").exists()
    assert not (ROOT / "reference_outputs" / "tables").exists()
    assert not (ROOT / "data" / "fashion-mnist").exists()
    assert not (ROOT / "src" / "ibsdcode" / "reporting.py").exists()
    assert not (ROOT / "src" / "ibsdcode" / "fashion_explainability.py").exists()
