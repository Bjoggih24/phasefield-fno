"""Run explicitly after public archive restoration."""

from pathlib import Path

import pytest

from phaseops.artifacts import verify_manifest
from scripts import check_report_sensitivities as checks

ROOT = Path(__file__).resolve().parents[1]


def test_public_evidence():
    errors, counts = verify_manifest(scope="public", hash_contents=True)
    assert not errors, errors
    assert counts["checkpoint"] >= 154
    assert counts["dataset"] >= 18
    assert counts["rollout"] == 368


def test_report_input_pairing_and_aggregation(
    capsys: pytest.CaptureFixture[str],
) -> None:
    checks.check_ladder(ROOT)
    checks.check_coverage(ROOT)
    checks.check_conservation(ROOT)
    output = capsys.readouterr().out
    assert "A4 closer, higher terminal, both: 114 119 105" in output
    assert "S2 lowest of four: 114" in output
    assert "Largest relative error at 25" in output
    assert "Higher mean-free error by input and by seed: 49 2" in output


def test_development_and_ladder_inputs():
    """Follow the five development methods and four ladder conditions."""
    import csv
    import hashlib
    import math

    import yaml

    from phaseops.artifacts import load_manifest

    def config(filename):
        return yaml.safe_load((ROOT / filename).read_text())

    def table(filename):
        with (ROOT / filename).open() as handle:
            return list(csv.DictReader(handle))

    inventory = {row["path"]: row for row in load_manifest()}
    migration = {
        row["source_key"]: row["destination"]
        for row in table("tests/fixtures/migration.csv")
    }
    base = Path("results/support_geometry/allen_cahn/metric_selection")
    selected = {}
    for item in table(base / "rollout_geometry/selected_rollout_metrics_by_seed.csv"):
        key = hashlib.sha256(item["metrics_path"].encode()).hexdigest()
        pair = (migration[key], item["trajectory_index"])
        assert pair not in selected
        selected[pair] = float(item["model_relative_l2_final"])
    weights = {}
    for name, methods, sets in [
        ("support_metric_selection", 5, 4),
        ("support_ladder", 4, 5),
    ]:
        study = config(f"configs/studies/{name}.yaml")
        assert len(study["methods"]) == methods
        for output in study["canonical_outputs"]:
            assert (ROOT / output).exists()
        for dataset in set(sum(study["data"].values(), [])):
            entry = inventory[dataset]
            assert entry["storage_backend"] != "private_backup"
            assert (ROOT / dataset).is_file()
            assert config(entry["source_config"])["output_path"] == dataset
        for method, definition in study["methods"].items():
            prefix = definition["rollout_root"] + "/"
            runs = [r for p, r in inventory.items() if p.startswith(prefix)]
            assert len(runs) == sets * 3
            weights[method] = set()
            seeds = {r["seed"] for r in runs}
            evaluations = {r["evaluation_set"] for r in runs}
            assert len(seeds) == 3 and len(evaluations) == sets
            assert len({(r["seed"], r["evaluation_set"]) for r in runs}) == len(runs)
            for run in runs:
                evaluation = config(run["source_config"])
                assert evaluation["output_dir"] == run["path"]
                assert evaluation["dataset_path"] in study["data"]["evaluation"]
                checkpoint = evaluation["checkpoint_path"]
                weights[method].add(checkpoint)
                row = inventory[checkpoint]
                assert row["storage_backend"] != "private_backup"
                assert (ROOT / checkpoint).is_file()
                train = config(row["source_config"])
                assert str(train["seed"]) == run["seed"]
                assert train["dataset_path"] in study["data"]["training"]
                assert train["output_dir"] + "/best_model.pt" == checkpoint
                path = run["path"] + "/rollout_metrics.csv"
                metrics = table(path)
                if name == "support_metric_selection":
                    if run["evaluation_set"] == "ood_initial_conditions":
                        assert {int(r["trajectory_index"]) for r in metrics} == set(
                            range(64)
                        )
                    for r in metrics:
                        value = selected.pop((path, r["trajectory_index"]))
                        assert math.isclose(
                            value,
                            float(r["model_relative_l2_final"]),
                            rel_tol=0,
                            abs_tol=1e-15,
                        )
                else:
                    assert {int(r["trajectory_index"]) for r in metrics} == set(
                        range(128)
                    )
            assert len(weights[method]) == 3
    assert not selected
    assert weights["support_s0"] == weights["short_rollout_k3"]
    assert len(set.union(*weights.values())) == 24
    ranking = table(base / "comparison/rankings_primary_overall.csv")
    distances = [r for r in ranking if r["metric_source"] == "support"]
    assert len(distances) == 20
    assert distances[0]["candidate_key"] == "reduced__family__raw_knn_mean"
    assert ranking[0]["candidate_name"] == "direct_spectral_k95"
    for row, rho, skill in [
        (distances[0], "0.906", "0.823"),
        (ranking[0], "0.910", "0.851"),
    ]:
        assert format(float(row["mean_spearman"]), ".3f") == rho
        assert format(float(row["mean_cv_r2"]), ".3f") == skill
