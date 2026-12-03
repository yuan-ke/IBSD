import csv
import json
from ibsdcode.experiments import (
    PilotConfig,
    Step4Config,
    Step4FullConfig,
    _method_candidates,
    config_hash,
    run_paired_pilot,
)


def test_configuration_hash_is_stable_and_sensitive():
    first = PilotConfig(seeds=(1,))
    second = PilotConfig(seeds=(1,))
    changed = PilotConfig(seeds=(2,))
    assert config_hash(first) == config_hash(second)
    assert config_hash(first) != config_hash(changed)


def test_step4_broad_profile_expands_all_key_grids():
    config = Step4Config(seeds=(1,))
    assert len(_method_candidates("c_ibsd", config, 1)) == 15
    assert len(_method_candidates("f_ibsd", config, 1)) == 15
    assert len(_method_candidates("dnn", config, 1)) == 2
    assert len(_method_candidates("cnn", config, 1)) == 2


def test_step4_full_profile_uses_calibration_narrowed_grids():
    config = Step4FullConfig(seeds=(1,))
    c_candidates = _method_candidates("c_ibsd", config, 1)
    f_candidates = _method_candidates("f_ibsd", config, 1)
    assert len(c_candidates) == 7
    assert len(f_candidates) == 7
    assert [
        (model.initial_ridge_penalty, model.final_ridge_penalty)
        for _, model in c_candidates
    ] == [
        (model.initial_ridge_penalty, model.final_ridge_penalty)
        for _, model in f_candidates
    ]
    assert len(_method_candidates("raw_ridge", config, 1)) == 3
    logistic_candidates = _method_candidates("logistic", config, 1)
    assert len(logistic_candidates) == 5
    assert [model.ridge_penalty for _, model in logistic_candidates] == [
        2.0,
        0.2,
        0.05,
        0.01,
        0.005,
    ]
    assert len(_method_candidates("rf", config, 1)) == 3
    assert len(_method_candidates("dnn", config, 1)) == 1
    assert len(_method_candidates("cnn", config, 1)) == 1


def test_minimal_paired_runner_writes_auditable_outputs(tmp_path):
    config = PilotConfig(
        seeds=(5,),
        scenarios=("coefficient_grouped",),
        methods=("raw_ridge",),
        n_train_per_class=4,
        n_test_per_class=5,
        image_shape=(8, 8),
        max_levels=2,
        inner_folds=2,
        neural_max_epochs=2,
        neural_patience=1,
    )
    output = run_paired_pilot(config, tmp_path / "runner-test-output")
    assert output.name == config_hash(config)
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["run_id"] == config_hash(config)
    assert manifest["failed_fits"] == 0
    with (output / "results.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert {row["condition"] for row in rows} == {"clean", "high_noise", "aggregate"}
    assert all(row["seed"] == "5" for row in rows)
    assert (output / "summary.csv").is_file()
