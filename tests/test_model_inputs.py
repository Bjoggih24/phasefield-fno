"""Characterization tests for model-input channel construction."""

from __future__ import annotations

import numpy as np
import torch

from phaseops.data.model_inputs import (
    ModelInputSpec,
    build_numpy_model_inputs,
    build_torch_model_inputs,
)


def test_one_step_input_channels_are_ordered_and_broadcast() -> None:
    current = np.asarray([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    x = np.asarray([-1.0, 0.0, 1.0])
    epsilons = np.asarray([0.1, 0.2])
    mobilities = np.asarray([2.0, 3.0])
    spec = ModelInputSpec(include_mobility=True)

    inputs = build_numpy_model_inputs(
        u=current,
        x=x,
        epsilon=epsilons,
        mobility=mobilities,
        spec=spec,
    )

    assert inputs.shape == (2, 3, 4)
    np.testing.assert_array_equal(inputs[:, :, 0], current)
    np.testing.assert_array_equal(inputs[:, :, 1], np.broadcast_to(x, (2, 3)))
    np.testing.assert_array_equal(inputs[:, :, 2], [[0.1] * 3, [0.2] * 3])
    np.testing.assert_array_equal(inputs[:, :, 3], [[2.0] * 3, [3.0] * 3])


def test_numpy_and_rollout_input_paths_are_equivalent() -> None:
    current = np.asarray([[1.0, 2.0, 3.0]])
    x = np.asarray([-1.0, 0.0, 1.0])
    spec = ModelInputSpec(include_mobility=True)

    numpy_inputs = build_numpy_model_inputs(
        u=current,
        x=x,
        epsilon=np.asarray([0.1]),
        mobility=np.asarray([2.0]),
        spec=spec,
    )
    torch_inputs = build_torch_model_inputs(
        u=torch.as_tensor(current, dtype=torch.float64),
        x=torch.as_tensor(x, dtype=torch.float64),
        epsilon=0.1,
        mobility=2.0,
        spec=spec,
    )

    np.testing.assert_array_equal(torch_inputs.numpy(), numpy_inputs)


def test_model_input_spec_reports_fixed_channel_order() -> None:
    assert ModelInputSpec(include_mobility=True).channel_names == (
        "u",
        "x",
        "epsilon",
        "mobility",
    )
    assert ModelInputSpec(
        include_x=False,
        include_epsilon=False,
    ).channel_names == ("u",)


def test_torch_builder_preserves_dtype_and_device() -> None:
    state = torch.ones((2, 3), dtype=torch.float32)
    coordinate = torch.arange(3, dtype=torch.float32)

    inputs = build_torch_model_inputs(
        u=state,
        x=coordinate,
        epsilon=torch.tensor([0.1, 0.2]),
        mobility=1.0,
        spec=ModelInputSpec(),
    )

    assert inputs.dtype == state.dtype
    assert inputs.device == state.device
