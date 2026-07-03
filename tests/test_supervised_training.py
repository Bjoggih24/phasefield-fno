"""Tests for supervised FNO training utilities."""

from __future__ import annotations

import numpy as np
import torch
from torch.optim import AdamW

from phaseops.data.datasets import OneStepDatasetConfig, make_dataloaders
from phaseops.data.generate import DataGenerationConfig, generate_trajectory_dataset
from phaseops.losses.supervised import (
    mass_conservation_loss,
    periodic_gradient_loss,
    relative_l2_error,
    weighted_supervised_loss,
)
from phaseops.models.fno1d import FNO1D, FNO1DConfig
from phaseops.training.supervised import (
    apply_prediction_mode,
    build_loss_weights,
    evaluate_supervised,
    mean_free_update,
    train_one_epoch,
)


def _make_tiny_dataset():
    config = DataGenerationConfig(
        equation="allen_cahn",
        output_path="unused.npz",
        seed=123,
        n_trajectories=4,
        grid_n=32,
        grid_length=1.0,
        dt=1e-4,
        n_steps=10,
        save_every=5,
        params={
            "epsilon": 0.05,
            "mobility": 1.0,
        },
        initial_condition={
            "kind": "smooth_random",
            "modes_min": 2,
            "modes_max": 4,
            "amplitude_min": 0.1,
            "amplitude_max": 0.2,
            "mean_min": -0.05,
            "mean_max": 0.05,
        },
        splits={
            "train": 0.5,
            "val": 0.25,
            "test": 0.25,
        },
    )

    return generate_trajectory_dataset(config)


def test_relative_l2_error_is_zero_for_exact_match() -> None:
    target = torch.randn(4, 32, 1)
    prediction = target.clone()

    error = relative_l2_error(prediction, target)

    assert torch.isclose(error, torch.tensor(0.0))


def test_relative_l2_error_is_finite() -> None:
    target = torch.randn(4, 32, 1)
    prediction = torch.zeros_like(target)

    error = relative_l2_error(prediction, target)

    assert torch.isfinite(error)


def test_train_one_epoch_and_evaluate_run() -> None:
    dataset = _make_tiny_dataset()
    pair_config = OneStepDatasetConfig(
        include_x=True,
        include_epsilon=True,
        include_mobility=False,
    )

    train_loader, val_loader, _ = make_dataloaders(
        dataset,
        batch_size=2,
        config=pair_config,
        shuffle_train=False,
    )

    model = FNO1D(
        FNO1DConfig(
            in_channels=3,
            out_channels=1,
            modes=8,
            width=8,
            n_layers=2,
            projection_hidden_channels=16,
        )
    )

    optimizer = AdamW(model.parameters(), lr=1e-3)
    device = torch.device("cpu")

    train_metrics = train_one_epoch(
        model=model,
        dataloader=train_loader,
        optimizer=optimizer,
        device=device,
    )
    val_metrics = evaluate_supervised(
        model=model,
        dataloader=val_loader,
        device=device,
    )

    residual_eval_metrics = evaluate_supervised(
        model=model,
        dataloader=val_loader,
        device=device,
        prediction_mode="residual",
    )

    mean_free_eval_metrics = evaluate_supervised(
        model=model,
        dataloader=val_loader,
        device=device,
        prediction_mode="mean_free_residual",
    )

    assert {"loss", "data_loss", "mass_loss", "gradient_loss", "relative_l2"} <= set(
        residual_eval_metrics
    )
    assert {"loss", "data_loss", "mass_loss", "gradient_loss", "relative_l2"} <= set(
        mean_free_eval_metrics
    )
    assert np.isfinite(residual_eval_metrics["loss"])
    assert np.isfinite(residual_eval_metrics["relative_l2"])
    assert np.isfinite(mean_free_eval_metrics["loss"])
    assert np.isfinite(mean_free_eval_metrics["relative_l2"])

    expected_metric_keys = {
        "loss",
        "data_loss",
        "mass_loss",
        "gradient_loss",
        "relative_l2",
    }
    assert expected_metric_keys <= set(train_metrics)
    assert expected_metric_keys <= set(val_metrics)

    assert np.isfinite(train_metrics["loss"])
    assert np.isfinite(train_metrics["relative_l2"])
    assert np.isfinite(val_metrics["loss"])
    assert np.isfinite(val_metrics["relative_l2"])

    assert np.isfinite(train_metrics["data_loss"])
    assert np.isfinite(train_metrics["mass_loss"])
    assert np.isfinite(val_metrics["data_loss"])
    assert np.isfinite(val_metrics["mass_loss"])
    assert np.isfinite(train_metrics["gradient_loss"])
    assert np.isfinite(val_metrics["gradient_loss"])


def test_apply_prediction_mode_direct_residual_and_mean_free_residual() -> None:
    inputs = torch.zeros(2, 4, 3)
    inputs[0, :, 0:1] = 2.0
    inputs[1, :, 0:1] = -3.0

    raw_output = torch.tensor(
        [
            [[0.0], [1.0], [2.0], [3.0]],
            [[1.0], [1.0], [1.0], [1.0]],
        ],
        dtype=torch.float32,
    )

    direct = apply_prediction_mode(
        raw_output=raw_output,
        inputs=inputs,
        prediction_mode="direct",
    )

    residual = apply_prediction_mode(
        raw_output=raw_output,
        inputs=inputs,
        prediction_mode="residual",
    )

    mean_free_residual = apply_prediction_mode(
        raw_output=raw_output,
        inputs=inputs,
        prediction_mode="mean_free_residual",
    )

    expected_mean_free = torch.tensor(
        [
            [[0.5], [1.5], [2.5], [3.5]],
            [[-3.0], [-3.0], [-3.0], [-3.0]],
        ],
        dtype=torch.float32,
    )

    torch.testing.assert_close(direct, raw_output)
    torch.testing.assert_close(residual[0, :, 0], torch.tensor([2.0, 3.0, 4.0, 5.0]))
    torch.testing.assert_close(
        residual[1, :, 0], 
        torch.tensor([-2.0, -2.0, -2.0, -2.0]))
    torch.testing.assert_close(mean_free_residual, expected_mean_free)
    torch.testing.assert_close(
        mean_free_residual.mean(dim=1),
        inputs[..., 0:1].mean(dim=1),
    )


def test_mass_conservation_loss_is_zero_for_equal_means() -> None:
    inputs = torch.zeros(2, 8, 3)
    prediction = torch.zeros(2, 8, 1)

    inputs[..., 0:1] = 0.25
    prediction[...] = 0.25

    loss = mass_conservation_loss(prediction, inputs)

    assert torch.isclose(loss, torch.tensor(0.0))


def test_mass_conservation_loss_detects_mean_shift() -> None:
    inputs = torch.zeros(2, 8, 3)
    prediction = torch.ones(2, 8, 1)

    loss = mass_conservation_loss(prediction, inputs)

    assert torch.isclose(loss, torch.tensor(1.0))

def test_periodic_gradient_loss_is_zero_for_equal_fields() -> None:
    target = torch.randn(2, 8, 1)
    prediction = target.clone()

    loss = periodic_gradient_loss(prediction, target)

    assert torch.isclose(loss, torch.tensor(0.0))


def test_periodic_gradient_loss_detects_spatial_difference_error() -> None:
    target = torch.tensor(
        [[[0.0], [1.0], [0.0], [1.0]]],
        dtype=torch.float32,
    )
    prediction = torch.zeros_like(target)

    loss = periodic_gradient_loss(prediction, target)

    assert loss > 0.0


def test_weighted_supervised_loss_contains_components() -> None:
    inputs = torch.zeros(2, 8, 3)
    target = torch.zeros(2, 8, 1)
    prediction = torch.ones(2, 8, 1)

    losses = weighted_supervised_loss(
        prediction=prediction,
        target=target,
        inputs=inputs,
        data_weight=1.0,
        mass_weight=10.0,
        gradient_weight=5.0,
    )

    assert set(losses) == {"loss", "data_loss", "mass_loss", "gradient_loss"}
    assert torch.isclose(losses["data_loss"], torch.tensor(1.0))
    assert torch.isclose(losses["mass_loss"], torch.tensor(1.0))
    assert torch.isclose(losses["gradient_loss"], torch.tensor(0.0))
    assert torch.isclose(losses["loss"], torch.tensor(11.0))


def test_build_loss_weights_defaults_and_custom_values() -> None:
    defaults = build_loss_weights({})
    custom = build_loss_weights(
        {
            "data_weight": 2.0,
            "mass_weight": 10.0,
            "gradient_weight": 0.5,
        }
    )

    assert defaults == {
        "data_weight": 1.0,
        "mass_weight": 0.0,
        "gradient_weight": 0.0,
    }
    assert custom == {
        "data_weight": 2.0,
        "mass_weight": 10.0,
        "gradient_weight": 0.5,
    }


def test_mean_free_update_has_zero_spatial_mean() -> None:
    raw_output = torch.tensor(
        [
            [[0.0], [1.0], [2.0], [3.0]],
            [[2.0], [4.0], [6.0], [8.0]],
        ],
        dtype=torch.float32,
    )

    update = mean_free_update(raw_output)

    torch.testing.assert_close(
        update.mean(dim=1),
        torch.zeros(2, 1),
        atol=1e-7,
        rtol=1e-7,
    )