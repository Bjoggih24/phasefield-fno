"""Tests for supervised FNO training utilities."""

from __future__ import annotations

import numpy as np
import torch
from torch.optim import AdamW

import phaseops.training.supervised as supervised_training
from phaseops.data.datasets import OneStepDatasetConfig, make_dataloaders
from phaseops.data.generate import DataGenerationConfig, generate_trajectory_dataset
from phaseops.losses.supervised import (
    allen_cahn_pde_residual_loss,
    mass_conservation_loss,
    periodic_gradient_loss,
    periodic_spectral_second_derivative,
    relative_l2_error,
    weighted_supervised_loss,
)
from phaseops.models.fno1d import FNO1D, FNO1DConfig
from phaseops.training.supervised import (
    SupervisedFNOTrainingConfig,
    apply_prediction_mode,
    build_loss_weights,
    evaluate_supervised,
    mean_free_update,
    train_one_epoch,
    train_supervised_fno,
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
        "pde_loss",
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
        residual[1, :, 0], torch.tensor([-2.0, -2.0, -2.0, -2.0])
    )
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

    assert set(losses) == {
        "loss",
        "data_loss",
        "mass_loss",
        "gradient_loss",
        "pde_loss",
    }
    assert torch.isclose(losses["data_loss"], torch.tensor(1.0))
    assert torch.isclose(losses["mass_loss"], torch.tensor(1.0))
    assert torch.isclose(losses["gradient_loss"], torch.tensor(0.0))
    assert torch.isclose(losses["pde_loss"], torch.tensor(0.0))
    assert torch.isclose(losses["loss"], torch.tensor(11.0))


def test_build_loss_weights_defaults_and_custom_values() -> None:
    defaults = build_loss_weights({})
    custom = build_loss_weights(
        {
            "data_weight": 2.0,
            "mass_weight": 10.0,
            "gradient_weight": 0.5,
            "pde_weight": 1.0e-6,
        }
    )

    assert defaults == {
        "data_weight": 1.0,
        "mass_weight": 0.0,
        "gradient_weight": 0.0,
        "pde_weight": 0.0,
    }
    assert custom == {
        "data_weight": 2.0,
        "mass_weight": 10.0,
        "gradient_weight": 0.5,
        "pde_weight": 1.0e-6,
    }


def test_training_orchestration_passes_configured_loss_weights(
    monkeypatch, tmp_path
) -> None:
    """Protect auxiliary-loss propagation without running model batches."""

    class FakeDataset:
        n_channels = 3
        equation = "allen_cahn"

    class FakeLoader:
        dataset = FakeDataset()

        def __len__(self) -> int:
            return 1

    configured_weights = {
        "data_weight": 1.0,
        "mass_weight": 2.5,
        "gradient_weight": 3.5,
        "pde_weight": 0.0,
    }
    received: list[dict[str, float]] = []
    metrics = {
        "loss": 1.0,
        "data_loss": 1.0,
        "mass_loss": 0.0,
        "gradient_loss": 0.0,
        "pde_loss": 0.0,
        "relative_l2": 1.0,
    }

    monkeypatch.setattr(
        supervised_training,
        "load_trajectory_dataset",
        lambda _path: FakeDataset(),
    )
    monkeypatch.setattr(
        supervised_training,
        "make_dataloaders",
        lambda *_args, **_kwargs: (FakeLoader(), FakeLoader(), FakeLoader()),
    )

    def fake_train_one_epoch(*_args, loss_weights, **_kwargs):
        received.append(loss_weights)
        return metrics

    monkeypatch.setattr(supervised_training, "train_one_epoch", fake_train_one_epoch)
    monkeypatch.setattr(
        supervised_training,
        "evaluate_supervised",
        lambda *_args, **_kwargs: metrics,
    )

    config = SupervisedFNOTrainingConfig(
        dataset_path="unused.npz",
        output_dir=str(tmp_path / "model"),
        seed=123,
        device="cpu",
        batch_size=1,
        n_epochs=1,
        learning_rate=1.0e-3,
        weight_decay=0.0,
        shuffle_train=False,
        num_workers=0,
        prediction_mode="residual",
        one_step={"include_x": True, "include_epsilon": True},
        model={
            "out_channels": 1,
            "modes": 2,
            "width": 4,
            "n_layers": 1,
            "projection_hidden_channels": 4,
        },
        loss=configured_weights,
    )

    train_supervised_fno(config, verbose=False)

    assert received == [configured_weights]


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


def test_periodic_spectral_second_derivative_matches_sine() -> None:
    n_grid = 64
    grid_length = 1.0
    mode = 3

    x = torch.linspace(
        0.0,
        grid_length,
        n_grid + 1,
        dtype=torch.float64,
    )[:-1]
    field = torch.sin(2.0 * torch.pi * mode * x / grid_length)
    field = field.view(1, n_grid, 1)

    second = periodic_spectral_second_derivative(
        field,
        grid_length=grid_length,
    )

    expected = -((2.0 * torch.pi * mode / grid_length) ** 2) * field

    torch.testing.assert_close(second, expected, atol=1e-9, rtol=1e-9)


def test_allen_cahn_pde_residual_loss_is_zero_for_constant_equilibrium() -> None:
    batch_size = 2
    n_grid = 16

    inputs = torch.zeros(batch_size, n_grid, 3)
    prediction = torch.ones(batch_size, n_grid, 1)

    inputs[..., 0:1] = 1.0
    inputs[..., 1:2] = torch.linspace(0.0, 1.0, n_grid).view(1, n_grid, 1)
    inputs[..., 2:3] = 0.05

    loss = allen_cahn_pde_residual_loss(
        prediction=prediction,
        inputs=inputs,
        dt=1e-3,
        grid_length=1.0,
        mobility=1.0,
    )

    assert torch.isclose(loss, torch.tensor(0.0), atol=1e-10)


def test_weighted_supervised_loss_with_pde_component_is_finite() -> None:
    batch_size = 2
    n_grid = 16

    inputs = torch.zeros(batch_size, n_grid, 3)
    target = torch.zeros(batch_size, n_grid, 1)
    prediction = 0.1 * torch.ones(batch_size, n_grid, 1)

    inputs[..., 0:1] = 0.0
    inputs[..., 1:2] = torch.linspace(0.0, 1.0, n_grid).view(1, n_grid, 1)
    inputs[..., 2:3] = 0.05

    losses = weighted_supervised_loss(
        prediction=prediction,
        target=target,
        inputs=inputs,
        data_weight=1.0,
        mass_weight=0.0,
        gradient_weight=0.0,
        pde_weight=1.0,
        pde_dt=1e-3,
        grid_length=1.0,
    )

    assert torch.isfinite(losses["pde_loss"])
    assert losses["pde_loss"] > 0.0
    assert torch.isfinite(losses["loss"])


def test_training_config_accepts_pde_weight_with_standard_channels() -> None:
    config = SupervisedFNOTrainingConfig(
        dataset_path="unused.npz",
        output_dir="unused",
        seed=1,
        device="cpu",
        batch_size=2,
        n_epochs=1,
        learning_rate=1e-3,
        weight_decay=0.0,
        shuffle_train=False,
        num_workers=0,
        prediction_mode="residual",
        one_step={
            "include_x": True,
            "include_epsilon": True,
            "include_mobility": False,
        },
        model={
            "out_channels": 1,
            "modes": 4,
            "width": 8,
            "n_layers": 2,
            "projection_hidden_channels": 16,
        },
        loss={
            "data_weight": 1.0,
            "pde_weight": 1e-7,
        },
    )

    assert config.loss["pde_weight"] == 1e-7
