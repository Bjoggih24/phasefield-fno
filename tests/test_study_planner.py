"""Tests for deterministic study planning and generic data generation."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import yaml

from phaseops.data.generate import load_generation_config
from phaseops.data.storage import load_trajectory_dataset
from phaseops.studies import (
    PLAN_SECTIONS,
    build_study_plan,
    expand_config_sets,
    list_studies,
    load_manifest,
)
from scripts import generate_data
from scripts.generate_data import generate_from_config

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_registered_studies_and_short_rollout_plan_are_deterministic() -> None:
    studies = list_studies()
    assert studies == tuple(sorted(studies))
    assert "allen_cahn_short_rollout" in studies

    manifest = load_manifest("allen_cahn_short_rollout")
    expanded = expand_config_sets(manifest)
    assert len(expanded["training"]) == 6
    assert len(expanded["evaluation"]) == 24

    first = build_study_plan(manifest)
    second = build_study_plan(manifest)
    assert first == second
    assert {command.section for command in first} == {
        "training",
        "evaluation",
        "comparison",
    }
    assert first[0].argv[:2] == ("python", "scripts/train_short_rollout_fno.py")


def test_planner_imports_without_torch() -> None:
    code = "import sys; import phaseops.studies; assert 'torch' not in sys.modules"
    subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )


def test_planner_sections_are_stable_and_execution_is_not_exposed() -> None:
    assert PLAN_SECTIONS == (
        "generation",
        "training",
        "evaluation",
        "comparison",
        "analysis",
    )
    help_result = subprocess.run(
        [sys.executable, "scripts/study.py", "plan", "--help"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "--execute" not in help_result.stdout


def _generation_config(equation: str, output_path: Path) -> dict[str, object]:
    initial_condition: dict[str, object]
    dt: float
    if equation == "allen_cahn":
        dt = 1.0e-4
        initial_condition = {
            "kind": "smooth_random",
            "modes": [2, 3],
            "amplitude": [0.1, 0.2],
            "mean": [-0.02, 0.02],
        }
    else:
        dt = 1.0e-6
        initial_condition = {
            "kind": "small_random_perturbation",
            "base": [-0.02, 0.02],
            "amplitude": [0.01, 0.02],
        }
    return {
        "equation": equation,
        "output_path": str(output_path),
        "seed": 7,
        "n_trajectories": 4,
        "grid": {"n": 16, "length": 1.0},
        "solver": {"dt": dt, "n_steps": 2, "save_every": 1},
        "params": {"epsilon": 0.05, "mobility": 1.0},
        "initial_condition": initial_condition,
        "splits": {"train": 0.5, "val": 0.25, "test": 0.25},
    }


def test_generic_generator_dispatches_both_equations(tmp_path: Path) -> None:
    for equation in ("allen_cahn", "cahn_hilliard"):
        output_path = tmp_path / f"{equation}.npz"
        config_path = tmp_path / f"{equation}.yaml"
        config_path.write_text(
            yaml.safe_dump(_generation_config(equation, output_path)),
            encoding="utf-8",
        )

        generated = generate_from_config(load_generation_config(config_path))
        loaded = load_trajectory_dataset(output_path)

        assert generated.equation == equation
        assert loaded.equation == equation
        assert loaded.trajectories.shape == (4, 3, 16)
        assert loaded.metadata["equation"] == equation


def test_generation_cli_loads_config_once(monkeypatch: Any, capsys: Any) -> None:
    config = SimpleNamespace(equation="allen_cahn", output_path="synthetic.npz")
    dataset = SimpleNamespace(n_trajectories=2, n_grid=16, n_saved=3)
    loads: list[str] = []
    generated: list[object] = []

    monkeypatch.setattr(
        generate_data,
        "parse_args",
        lambda: SimpleNamespace(config="synthetic.yaml"),
    )

    def fake_load(path: str) -> object:
        loads.append(path)
        return config

    def fake_generate(value: object) -> object:
        generated.append(value)
        return dataset

    monkeypatch.setattr(generate_data, "load_generation_config", fake_load)
    monkeypatch.setattr(generate_data, "generate_from_config", fake_generate)

    generate_data.main()

    assert loads == ["synthetic.yaml"]
    assert generated == [config]
    assert "Equation: allen_cahn" in capsys.readouterr().out
