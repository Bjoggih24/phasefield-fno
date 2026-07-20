"""Characterization tests for checkpoint metadata fallback behavior."""

from __future__ import annotations

import pytest

from phaseops.training.checkpoints import (
    checkpoint_metadata,
    resolve_checkpoint_prediction_mode,
)


@pytest.mark.parametrize(
    ("checkpoint", "expected"),
    [
        ({"training_config": {"prediction_mode": "residual"}}, "residual"),
        (
            {
                "training_config": {
                    "training": {"prediction_mode": "mean_free_residual"}
                }
            },
            "mean_free_residual",
        ),
        ({"training_config": {"prediction_mode": "direct"}}, "direct"),
        ({"training_config": "legacy"}, "direct"),
        ({}, "direct"),
    ],
)
def test_prediction_mode_fallback_order(
    checkpoint: dict[str, object],
    expected: str,
) -> None:
    assert checkpoint_metadata(checkpoint).prediction_mode == expected
    assert resolve_checkpoint_prediction_mode(checkpoint) == expected


def test_requested_rollout_prediction_mode_overrides_checkpoint() -> None:
    checkpoint = {"training_config": {"prediction_mode": "residual"}}

    assert (
        resolve_checkpoint_prediction_mode(checkpoint, requested_mode="direct")
        == "direct"
    )


def test_one_step_config_fallback_order() -> None:
    expected_default = {
        "include_x": True,
        "include_epsilon": True,
        "include_mobility": False,
    }

    assert checkpoint_metadata({}).one_step == {}
    assert checkpoint_metadata({"training_config": {}}).one_step == {}
    assert (
        checkpoint_metadata({"training_config": "legacy"}).one_step == expected_default
    )
    assert (
        checkpoint_metadata({"training_config": {"one_step": "legacy"}}).one_step
        == expected_default
    )
    assert checkpoint_metadata(
        {"training_config": {"one_step": {"include_x": False}}}
    ).one_step == {"include_x": False}


def test_model_config_and_equation_fallbacks() -> None:
    current = checkpoint_metadata(
        {
            "model_config": {"modes": 8},
            "training_config": {"model": {"modes": 4}, "equation": "allen_cahn"},
        }
    )
    nested = checkpoint_metadata(
        {"training_config": {"model": {"modes": 4}, "equation": "cahn_hilliard"}}
    )
    legacy = checkpoint_metadata({"model": {"modes": 2}, "equation": "allen_cahn"})

    assert current.model == {"modes": 8}
    assert current.equation == "allen_cahn"
    assert nested.model == {"modes": 4}
    assert nested.equation == "cahn_hilliard"
    assert legacy.model == {"modes": 2}
    assert legacy.equation == "allen_cahn"
