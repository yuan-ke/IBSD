import csv
import json

import numpy as np

from ibsdcode.explainability_experiments import (
    ExplainabilityConfig,
    generate_multiscale_simulation,
    level_bands,
    run_explainability_pilot,
)


def test_multiscale_generator_is_deterministic_and_masks_active_signal():
    first = generate_multiscale_simulation(
        seed=19,
        scenario="fine",
        n_train_per_class=4,
        n_test_per_class=5,
        image_shape=(16, 16),
    )
    second = generate_multiscale_simulation(
        seed=19,
        scenario="fine",
        n_train_per_class=4,
        n_test_per_class=5,
        image_shape=(16, 16),
    )
    np.testing.assert_allclose(first.X_train, second.X_train)
    np.testing.assert_allclose(first.X_test, second.X_test)
    np.testing.assert_array_equal(first.test_component_masks, second.test_component_masks)
    np.testing.assert_allclose(first.test_component_signals, second.test_component_signals)
    assert first.X_train.shape == (8, 16, 16)
    assert first.X_test.shape == (10, 16, 16)
    assert first.test_component_masks.shape == (10, 3, 16, 16)
    assert first.test_component_signals.shape == (10, 3, 16, 16)
    assert not first.test_component_masks[:, :2].any()
    assert first.test_component_masks[:, 2].any(axis=(1, 2)).all()
    assert np.any(first.test_component_signals[:, 2] != 0.0)


def test_level_bands_partition_all_levels_once():
    bands = level_bands(5)
    assert bands == {"coarse": (0, 1), "intermediate": (2, 3), "fine": (4,)}
    assert sorted(sum(bands.values(), ())) == list(range(5))


def test_pilot_runner_writes_complete_smoke_artifacts(tmp_path):
    config = ExplainabilityConfig(
        seeds=(31,),
        scenarios=("coarse",),
        methods=("c_ibsd",),
        n_train_per_class=5,
        n_test_per_class=6,
        image_shape=(16, 16),
        max_levels=3,
        signal_strength=4.0,
    )
    output = run_explainability_pilot(config, tmp_path / "explainability-smoke")
    rows = list(csv.DictReader((output / "level_metrics.csv").open(encoding="utf-8")))
    assert len(rows) == 3
    assert {row["level"] for row in rows} == {"1", "2", "3"}
    assert all(0.0 <= float(row["balanced_accuracy"]) <= 1.0 for row in rows)
    assert np.isclose(
        sum(float(row["mean_absolute_contribution_mass"]) for row in rows), 1.0
    )
    manifest = json.loads((output / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "complete"
    assert (output / "example_coarse_c_ibsd.npz").is_file()
