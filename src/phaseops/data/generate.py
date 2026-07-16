"""Dataset generation for phase-field trajectory data."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeAlias

import numpy as np
import yaml
from numpy.typing import NDArray

from phaseops.data.splits import SplitIndices, make_random_splits
from phaseops.equations.energy import mass, max_energy_increase, phase_field_energy
from phaseops.equations.parameters import PhaseFieldParams
from phaseops.grids import PeriodicGrid1D
from phaseops.solvers.allen_cahn import solve_allen_cahn
from phaseops.solvers.cahn_hilliard import solve_cahn_hilliard
from phaseops.solvers.initial_conditions import (
    localized_bump_field,
    multi_tanh_interfaces,
    random_fourier_field,
    small_random_perturbation,
    smooth_random_field,
    tanh_interface_pair,
)
from phaseops.solvers.trajectory import SolverConfig

Array: TypeAlias = NDArray[np.float64]
IntArray: TypeAlias = NDArray[np.int64]


@dataclass(frozen=True)
class DataGenerationConfig:
    """Configuration for generating a trajectory dataset."""

    equation: str
    output_path: str
    seed: int
    n_trajectories: int
    grid_n: int
    grid_length: float
    dt: float
    n_steps: int
    save_every: int
    params: dict[str, Any]
    initial_condition: dict[str, Any]
    splits: dict[str, float]

    def __post_init__(self) -> None:
        if self.equation not in {"allen_cahn", "cahn_hilliard"}:
            raise ValueError("equation must be 'allen_cahn' or 'cahn_hilliard'.")
        if self.n_trajectories <= 0:
            raise ValueError("n_trajectories must be positive.")
        if self.grid_n <= 0:
            raise ValueError("grid_n must be positive.")
        if self.grid_length <= 0:
            raise ValueError("grid_length must be positive.")
        if self.dt <= 0:
            raise ValueError("dt must be positive.")
        if self.n_steps <= 0:
            raise ValueError("n_steps must be positive.")
        if self.save_every <= 0:
            raise ValueError("save_every must be positive.")

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> DataGenerationConfig:
        """Create a config from a YAML-loaded dictionary."""
        grid = raw.get("grid", {})
        solver = raw.get("solver", {})

        return cls(
            equation=str(raw["equation"]),
            output_path=str(raw["output_path"]),
            seed=int(raw.get("seed", 0)),
            n_trajectories=int(raw["n_trajectories"]),
            grid_n=int(grid["n"]),
            grid_length=float(grid.get("length", 1.0)),
            dt=float(solver["dt"]),
            n_steps=int(solver["n_steps"]),
            save_every=int(solver.get("save_every", 1)),
            params=dict(raw.get("params", {})),
            initial_condition=dict(raw.get("initial_condition", {})),
            splits=dict(raw.get("splits", {"train": 0.7, "val": 0.15, "test": 0.15})),
        )

    @property
    def grid(self) -> PeriodicGrid1D:
        """Construct the spatial grid."""
        return PeriodicGrid1D(n=self.grid_n, length=self.grid_length)

    @property
    def solver(self) -> SolverConfig:
        """Construct the solver configuration."""
        return SolverConfig(
            dt=self.dt, n_steps=self.n_steps, save_every=self.save_every
        )


@dataclass(frozen=True)
class TrajectoryDataset:
    """Container for generated trajectory datasets.

    Attributes
    ----------
    trajectories:
        Array with shape ``(n_trajectories, n_saved, n_grid)``.
    x:
        Spatial grid points with shape ``(n_grid,)``.
    t:
        Saved times with shape ``(n_saved,)``.
    epsilons:
        Epsilon value used for each trajectory.
    mobilities:
        Mobility value used for each trajectory.
    seeds:
        Random seed used for each trajectory.
    splits:
        Train/validation/test trajectory indices.
    metadata:
        JSON-serializable metadata dictionary.
    """

    equation: str
    trajectories: Array
    x: Array
    t: Array
    epsilons: Array
    mobilities: Array
    seeds: IntArray
    splits: SplitIndices
    metadata: dict[str, Any]

    def __post_init__(self) -> None:
        if self.trajectories.ndim != 3:
            raise ValueError(
                "trajectories must have shape (n_trajectories, n_saved, n_grid)."
            )

        n_trajectories, n_saved, n_grid = self.trajectories.shape

        if self.x.shape != (n_grid,):
            raise ValueError("x shape must match trajectory grid dimension.")
        if self.t.shape != (n_saved,):
            raise ValueError("t shape must match trajectory time dimension.")
        if self.epsilons.shape != (n_trajectories,):
            raise ValueError("epsilons shape must match number of trajectories.")
        if self.mobilities.shape != (n_trajectories,):
            raise ValueError("mobilities shape must match number of trajectories.")
        if self.seeds.shape != (n_trajectories,):
            raise ValueError("seeds shape must match number of trajectories.")
        if self.splits.n_total != n_trajectories:
            raise ValueError("Split indices must cover all trajectories exactly once.")

    @property
    def n_trajectories(self) -> int:
        """Number of trajectories."""
        return int(self.trajectories.shape[0])

    @property
    def n_saved(self) -> int:
        """Number of saved time snapshots."""
        return int(self.trajectories.shape[1])

    @property
    def n_grid(self) -> int:
        """Number of spatial grid points."""
        return int(self.trajectories.shape[2])


@dataclass(frozen=True)
class InitialConditionSample:
    """One sampled initial condition and its generation metadata."""

    values: Array
    kind: str
    parameters: dict[str, Any]


def load_generation_config(path: str | Path) -> DataGenerationConfig:
    """Load a data generation config from YAML."""
    with Path(path).open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    if not isinstance(raw, dict):
        raise ValueError("Config file must contain a YAML mapping.")

    return DataGenerationConfig.from_dict(raw)


def _sample_scalar_parameter(
    rng: np.random.Generator,
    spec: Any,
    *,
    name: str,
) -> float:
    """
    Sample a scalar parameter from a config specification.

    Supported formats
    -----------------
    Constant:
        epsilon: 0.05

    Uniform:
        epsilon:
          min: 0.03
          max: 0.07
          sampling: uniform

    Log-uniform:
        epsilon:
          min: 0.01
          max: 0.1
          sampling: log_uniform

    Discrete values:
        epsilon:
          values: [0.03, 0.04, 0.05]
    """
    if isinstance(spec, int | float):
        return float(spec)

    if not isinstance(spec, dict):
        raise ValueError(f"Invalid parameter specification for {name!r}.")

    if "values" in spec:
        values = np.asarray(spec["values"], dtype=np.float64)
        if values.size == 0:
            raise ValueError(f"{name}.values must be non-empty.")
        return float(rng.choice(values))

    low = float(spec["min"])
    high = float(spec["max"])
    sampling = str(spec.get("sampling", "uniform"))

    if low <= 0.0 and sampling == "log_uniform":
        raise ValueError(f"{name} must be positive for log_uniform sampling.")
    if high < low:
        raise ValueError(f"{name}.max must be >= {name}.min.")

    if sampling == "uniform":
        return float(rng.uniform(low, high))

    if sampling == "log_uniform":
        return float(np.exp(rng.uniform(np.log(low), np.log(high))))

    raise ValueError(f"Unknown sampling method {sampling!r} for {name!r}.")


def _sample_int_range(
    rng: np.random.Generator,
    config: dict[str, Any],
    *,
    min_key: str,
    max_key: str,
    default: int,
) -> int:
    """Sample an integer from inclusive ``[min_key, max_key]`` config range."""
    low = int(config.get(min_key, default))
    high = int(config.get(max_key, low))

    if low <= 0:
        raise ValueError(f"{min_key} must be positive.")
    if high < low:
        raise ValueError(f"{max_key} must be >= {min_key}.")

    return int(rng.integers(low, high + 1))


def _sample_float_range(
    rng: np.random.Generator,
    config: dict[str, Any],
    *,
    min_key: str,
    max_key: str,
    default: float,
) -> float:
    """Sample a float from ``[min_key, max_key]`` config range."""
    low = float(config.get(min_key, default))
    high = float(config.get(max_key, low))

    if high < low:
        raise ValueError(f"{max_key} must be >= {min_key}.")

    return float(rng.uniform(low, high))


def _sample_float_config_value(
    rng: np.random.Generator,
    config: dict[str, Any],
    *,
    name: str,
    default: float,
) -> float:
    """
    Sample a float value from a config entry.

    Supported formats
    -----------------
    Legacy min/max format:
        amplitude_min: 0.1
        amplitude_max: 0.5

    Constant:
        amplitude: 0.2

    Two-item range:
        amplitude: [0.1, 0.5]

    Dictionary:
        amplitude:
          min: 0.1
          max: 0.5
          sampling: uniform

    Discrete values:
        amplitude:
          values: [0.1, 0.2, 0.3]
    """
    if name not in config:
        return _sample_float_range(
            rng,
            config,
            min_key=f"{name}_min",
            max_key=f"{name}_max",
            default=default,
        )

    spec = config[name]

    if isinstance(spec, int | float):
        return float(spec)

    if isinstance(spec, list | tuple):
        if len(spec) != 2:
            raise ValueError(f"{name} range must contain exactly two values.")
        low = float(spec[0])
        high = float(spec[1])
        if high < low:
            raise ValueError(f"{name} upper bound must be >= lower bound.")
        return float(rng.uniform(low, high))

    return _sample_scalar_parameter(rng, spec, name=name)


def _sample_int_config_value(
    rng: np.random.Generator, config: dict[str, Any], *, name: str, default: int
) -> int:
    """
    Sample an integer value from a flexible config entry.

    Supported formats
    -----------------
    Legacy min/max format:
        modes_min: 2
        modes_max: 8

    Constant:
        modes: 8

    Two-item inclusive range:
        modes: [2, 8]

    Dictionary:
        modes:
          min: 2
          max: 8

    Discrete values:
        modes:
          values: [2, 4, 8]
    """
    if name not in config:
        return _sample_int_range(
            rng,
            config,
            min_key=f"{name}_min",
            max_key=f"{name}_max",
            default=default,
        )

    spec = config[name]

    if isinstance(spec, int):
        value = int(spec)
        if value <= 0:
            raise ValueError(f"{name} must be positive.")
        return value

    if isinstance(spec, float):
        value = int(spec)
        if value <= 0:
            raise ValueError(f"{name} must be positive.")
        if not np.isclose(value, spec):
            raise ValueError(f"{name} must be integer-valued.")
        return value

    if isinstance(spec, list | tuple):
        if len(spec) != 2:
            raise ValueError(f"{name} range must contain exactly two values.")
        low = int(spec[0])
        high = int(spec[1])
        if low <= 0:
            raise ValueError(f"{name} lower bound must be positive.")
        if high < low:
            raise ValueError(f"{name} upper bound must be >= lower bound.")
        return int(rng.integers(low, high + 1))

    if not isinstance(spec, dict):
        raise ValueError(f"Invalid integer specification for {name!r}.")

    if "values" in spec:
        values = np.asarray(spec["values"], dtype=np.int64)
        if values.size == 0:
            raise ValueError(f"{name}.values must be non-empty.")
        if np.any(values <= 0):
            raise ValueError(f"{name}.values must be positive.")
        return int(rng.choice(values))

    low = int(spec["min"])
    high = int(spec["max"])

    if low <= 0:
        raise ValueError(f"{name}.min must be positive.")
    if high < low:
        raise ValueError(f"{name}.max must be >= {name}.min.")

    return int(rng.integers(low, high + 1))


def _sample_int_config_value_at_least(
    rng: np.random.Generator,
    config: dict[str, Any],
    *,
    name: str,
    default: int,
    minimum: int,
) -> int:
    """Sample an integer config value constrained to be at least minimum.

    This supports the same scalar, range, mapping, discrete-value, and
    legacy min/max formats as _sample_int_config_value.
    """
    if minimum <= 0:
        raise ValueError("minimum must be positive.")

    if name not in config:
        low = int(
            config.get(
                f"{name}_min",
                default,
            )
        )

        high = int(
            config.get(
                f"{name}_max",
                low,
            )
        )

        low = max(
            low,
            minimum,
        )

        if high < low:
            raise ValueError(
                f"{name} cannot satisfy the required minimum "
                f"{minimum}; configured maximum is {high}."
            )

        return int(
            rng.integers(
                low,
                high + 1,
            )
        )

    spec = config[name]

    if isinstance(spec, int):
        value = int(spec)

        if value < minimum:
            raise ValueError(
                f"{name}={value} is below the required " f"minimum {minimum}."
            )

        return value

    if isinstance(spec, float):
        value = int(spec)

        if not np.isclose(
            value,
            spec,
        ):
            raise ValueError(f"{name} must be integer-valued.")

        if value < minimum:
            raise ValueError(
                f"{name}={value} is below the required " f"minimum {minimum}."
            )

        return value

    if isinstance(
        spec,
        list | tuple,
    ):
        if len(spec) != 2:
            raise ValueError(f"{name} range must contain exactly two values.")

        low = max(
            int(spec[0]),
            minimum,
        )

        high = int(spec[1])

        if high < low:
            raise ValueError(
                f"{name} cannot satisfy the required minimum "
                f"{minimum}; configured range is {spec!r}."
            )

        return int(
            rng.integers(
                low,
                high + 1,
            )
        )

    if not isinstance(
        spec,
        dict,
    ):
        raise ValueError(f"Invalid integer specification for {name!r}.")

    if "values" in spec:
        values = np.asarray(
            spec["values"],
            dtype=np.int64,
        )

        values = values[values >= minimum]

        if values.size == 0:
            raise ValueError(
                f"{name}.values contains no value greater "
                f"than or equal to {minimum}."
            )

        return int(rng.choice(values))

    low = max(
        int(spec["min"]),
        minimum,
    )

    high = int(spec["max"])

    if high < low:
        raise ValueError(
            f"{name} cannot satisfy the required minimum "
            f"{minimum}; configured maximum is {high}."
        )

    return int(
        rng.integers(
            low,
            high + 1,
        )
    )


def _numeric_value_in_domain(
    value: float | int,
    specification: Any,
    *,
    name: str,
) -> bool:
    """Return whether a numeric value belongs to a config domain."""
    numeric_value = float(value)

    if isinstance(specification, int | float):
        return bool(
            np.isclose(
                numeric_value,
                float(specification),
            )
        )

    if isinstance(
        specification,
        list | tuple,
    ):
        if len(specification) != 2:
            raise ValueError(f"{name} domain must contain exactly two values.")

        lower = float(specification[0])
        upper = float(specification[1])

        if upper < lower:
            raise ValueError(
                f"{name} domain upper bound must be "
                "greater than or equal to its lower bound."
            )

        return lower <= numeric_value <= upper

    if not isinstance(
        specification,
        Mapping,
    ):
        raise ValueError(f"Invalid domain specification for {name!r}.")

    if "values" in specification:
        values = np.asarray(
            specification["values"],
            dtype=np.float64,
        )

        if values.size == 0:
            raise ValueError(f"{name}.values must be non-empty.")

        return bool(
            np.any(
                np.isclose(
                    values,
                    numeric_value,
                )
            )
        )

    lower = float(specification["min"])
    upper = float(specification["max"])

    if upper < lower:
        raise ValueError(f"{name}.max must be greater than or " "equal to {name}.min.")

    return lower <= numeric_value <= upper


def _random_fourier_parameters_in_domain(
    parameters: Mapping[str, Any],
    domain: Mapping[str, Any],
) -> bool:
    """Return whether sampled spectral parameters lie in a domain."""
    required = (
        "min_mode",
        "max_mode",
        "spectral_decay",
    )

    missing_parameters = [name for name in required if name not in parameters]

    missing_domain_entries = [name for name in required if name not in domain]

    if missing_parameters:
        raise ValueError(
            "Random-Fourier parameters are missing: " + ", ".join(missing_parameters)
        )

    if missing_domain_entries:
        raise ValueError(
            "Random-Fourier domain is missing: " + ", ".join(missing_domain_entries)
        )

    inside = all(
        _numeric_value_in_domain(
            parameters[name],
            domain[name],
            name=name,
        )
        for name in required
    )

    return bool(inside and int(parameters["min_mode"]) <= int(parameters["max_mode"]))


def _sample_random_fourier_parameters(
    rng: np.random.Generator,
    config: dict[str, Any],
) -> dict[str, float | int]:
    """Sample one valid random-Fourier parameter tuple."""
    min_mode = _sample_int_config_value(
        rng,
        config,
        name="min_mode",
        default=1,
    )

    if bool(
        config.get(
            "enforce_min_le_max",
            False,
        )
    ):
        max_mode = _sample_int_config_value_at_least(
            rng,
            config,
            name="max_mode",
            default=16,
            minimum=min_mode,
        )

    else:
        max_mode = _sample_int_config_value(
            rng,
            config,
            name="max_mode",
            default=16,
        )

    amplitude = _sample_float_config_value(
        rng,
        config,
        name="amplitude",
        default=0.5,
    )

    mean = _sample_float_config_value(
        rng,
        config,
        name="mean",
        default=0.0,
    )

    spectral_decay = _sample_float_config_value(
        rng,
        config,
        name="spectral_decay",
        default=1.0,
    )

    return {
        "min_mode": min_mode,
        "max_mode": max_mode,
        "amplitude": amplitude,
        "mean": mean,
        "spectral_decay": spectral_decay,
    }


def sample_initial_condition(
    *,
    grid: PeriodicGrid1D,
    equation: str,
    epsilon: float,
    config: dict[str, Any],
    seed: int,
) -> InitialConditionSample:
    """Sample one initial condition and return values plus metadata."""
    rng = np.random.default_rng(seed)
    kind = str(config.get("kind", "smooth_random"))

    if kind == "mixture":
        choices = config.get("choices")
        if not isinstance(choices, list) or len(choices) == 0:
            raise ValueError("mixture initial condition requires non-empty choices.")

        weights = np.asarray(
            [float(choice.get("weight", 1.0)) for choice in choices],
            dtype=np.float64,
        )

        if np.any(weights < 0.0):
            raise ValueError("mixture weights must be non-negative.")
        if float(np.sum(weights)) <= 0.0:
            raise ValueError("At least one mixture weight must be positive.")

        probabilities = weights / np.sum(weights)
        choice_index = int(rng.choice(len(choices), p=probabilities))
        choice_config = dict(choices[choice_index])

        # Remove weight before recursively sampling the chosen IC.
        choice_config.pop("weight", None)

        child_seed = int(rng.integers(0, np.iinfo(np.int32).max))
        child_sample = sample_initial_condition(
            grid=grid,
            equation=equation,
            epsilon=epsilon,
            config=choice_config,
            seed=child_seed,
        )

        parameters = dict(child_sample.parameters)
        parameters["mixture_choice_index"] = choice_index
        parameters["mixture_child_seed"] = child_seed

        return InitialConditionSample(
            values=child_sample.values,
            kind=child_sample.kind,
            parameters=parameters,
        )

    if kind == "smooth_random":
        modes = _sample_int_config_value(rng, config, name="modes", default=8)
        amplitude = _sample_float_config_value(
            rng, config, name="amplitude", default=0.5
        )
        mean = _sample_float_config_value(rng, config, name="mean", default=0.0)

        return InitialConditionSample(
            values=smooth_random_field(
                grid,
                modes=modes,
                amplitude=amplitude,
                mean=mean,
                seed=seed,
            ),
            kind=kind,
            parameters={
                "modes": modes,
                "amplitude": amplitude,
                "mean": mean,
            },
        )

    if kind == "random_fourier":
        excluded_domain_raw = config.get("exclude_domain")

        if excluded_domain_raw is not None and not isinstance(
            excluded_domain_raw,
            Mapping,
        ):
            raise ValueError("random_fourier.exclude_domain " "must be a mapping.")

        excluded_domain = (
            dict(excluded_domain_raw) if excluded_domain_raw is not None else None
        )

        max_sampling_attempts = int(
            config.get(
                "max_sampling_attempts",
                10_000,
            )
        )

        if max_sampling_attempts <= 0:
            raise ValueError("max_sampling_attempts must be positive.")

        parameters: dict[str, float | int] | None = None
        sampling_attempts = 0

        for attempt in range(1, max_sampling_attempts + 1):
            candidate = _sample_random_fourier_parameters(
                rng,
                config,
            )

            if excluded_domain is None or not _random_fourier_parameters_in_domain(
                candidate,
                excluded_domain,
            ):
                parameters = candidate
                sampling_attempts = attempt
                break

        if parameters is None:
            raise ValueError(
                "Unable to sample a random-Fourier "
                "parameter tuple outside exclude_domain "
                f"after {max_sampling_attempts} attempts."
            )

        metadata_parameters: dict[str, Any] = dict(parameters)

        if "shell_name" in config:
            metadata_parameters["shell_name"] = str(config["shell_name"])

        if excluded_domain is not None:
            metadata_parameters["sampling_attempts"] = int(sampling_attempts)

        return InitialConditionSample(
            values=random_fourier_field(
                grid,
                min_mode=int(parameters["min_mode"]),
                max_mode=int(parameters["max_mode"]),
                amplitude=float(parameters["amplitude"]),
                mean=float(parameters["mean"]),
                spectral_decay=float(parameters["spectral_decay"]),
                seed=seed,
            ),
            kind=kind,
            parameters=metadata_parameters,
        )

    if kind == "small_random_perturbation":
        base = _sample_float_config_value(rng, config, name="base", default=0.0)
        amplitude = _sample_float_config_value(
            rng, config, name="amplitude", default=0.01
        )

        return InitialConditionSample(
            values=small_random_perturbation(
                grid,
                base=base,
                amplitude=amplitude,
                seed=seed,
            ),
            kind=kind,
            parameters={
                "base": base,
                "amplitude": amplitude,
            },
        )

    if kind == "tanh_interface_pair":
        left = _sample_float_config_value(
            rng,
            config,
            name="left",
            default=0.25 * grid.length,
        )
        right = _sample_float_config_value(
            rng,
            config,
            name="right",
            default=0.75 * grid.length,
        )

        return InitialConditionSample(
            values=tanh_interface_pair(
                grid,
                epsilon=epsilon,
                left=left,
                right=right,
            ),
            kind=kind,
            parameters={
                "epsilon": epsilon,
                "left": left,
                "right": right,
            },
        )

    if kind == "multi_tanh_interfaces":
        n_pairs = _sample_int_config_value(rng, config, name="n_pairs", default=2)

        shift = None
        if "shift" in config:
            shift = _sample_float_config_value(
                rng,
                config,
                name="shift",
                default=0.0,
            )

        return InitialConditionSample(
            values=multi_tanh_interfaces(
                grid,
                epsilon=epsilon,
                n_pairs=n_pairs,
                shift=shift,
                seed=seed,
            ),
            kind=kind,
            parameters={
                "epsilon": epsilon,
                "n_pairs": n_pairs,
                "shift": shift,
            },
        )

    if kind == "localized_bump":
        n_bumps = _sample_int_config_value(rng, config, name="n_bumps", default=3)
        amplitude = _sample_float_config_value(
            rng,
            config,
            name="amplitude",
            default=0.5,
        )
        mean = _sample_float_config_value(rng, config, name="mean", default=0.0)
        width_min = _sample_float_config_value(
            rng,
            config,
            name="width_min",
            default=0.03,
        )
        width_max = _sample_float_config_value(
            rng,
            config,
            name="width_max",
            default=0.12,
        )
        signed = bool(config.get("signed", True))

        return InitialConditionSample(
            values=localized_bump_field(
                grid,
                n_bumps=n_bumps,
                amplitude=amplitude,
                mean=mean,
                width_min=width_min,
                width_max=width_max,
                signed=signed,
                seed=seed,
            ),
            kind=kind,
            parameters={
                "n_bumps": n_bumps,
                "amplitude": amplitude,
                "mean": mean,
                "width_min": width_min,
                "width_max": width_max,
                "signed": signed,
            },
        )

    raise ValueError(
        f"Unknown initial condition kind {kind!r} for equation {equation!r}."
    )


def make_initial_condition(
    *,
    grid: PeriodicGrid1D,
    equation: str,
    epsilon: float,
    config: dict[str, Any],
    seed: int,
) -> Array:
    """
    Generate one initial condition from config.

    This wrapper preserves the old public behavior. Use
    ``sample_initial_condition`` when metadata is needed.
    """
    return sample_initial_condition(
        grid=grid,
        equation=equation,
        epsilon=epsilon,
        config=config,
        seed=seed,
    ).values


def _solve_one_trajectory(
    *,
    equation: str,
    u0: Array,
    grid: PeriodicGrid1D,
    params: PhaseFieldParams,
    solver: SolverConfig,
) -> Array:
    """Dispatch to the correct reference solver and return saved snapshots."""
    if equation == "allen_cahn":
        return solve_allen_cahn(u0, grid=grid, params=params, solver=solver).u

    if equation == "cahn_hilliard":
        return solve_cahn_hilliard(u0, grid=grid, params=params, solver=solver).u

    raise ValueError(f"Unknown equation {equation!r}.")


def generate_trajectory_dataset(config: DataGenerationConfig) -> TrajectoryDataset:
    """Generate a full trajectory dataset from a config."""
    rng = np.random.default_rng(config.seed)

    grid = config.grid
    solver = config.solver
    saved_times = solver.saved_times

    trajectories = np.empty(
        (config.n_trajectories, saved_times.size, grid.n),
        dtype=np.float64,
    )
    epsilons = np.empty(config.n_trajectories, dtype=np.float64)
    mobilities = np.empty(config.n_trajectories, dtype=np.float64)
    seeds = np.empty(config.n_trajectories, dtype=np.int64)
    trajectory_metadata: list[dict[str, Any]] = []

    epsilon_spec = config.params.get("epsilon", 0.05)
    mobility_spec = config.params.get("mobility", 1.0)

    for i in range(config.n_trajectories):
        trajectory_seed = int(rng.integers(0, np.iinfo(np.int32).max))

        epsilon = _sample_scalar_parameter(rng, epsilon_spec, name="epsilon")
        mobility = _sample_scalar_parameter(rng, mobility_spec, name="mobility")

        params = PhaseFieldParams(epsilon=epsilon, mobility=mobility)
        ic_sample = sample_initial_condition(
            grid=grid,
            equation=config.equation,
            epsilon=epsilon,
            config=config.initial_condition,
            seed=trajectory_seed,
        )
        u0 = ic_sample.values

        trajectories[i] = _solve_one_trajectory(
            equation=config.equation,
            u0=u0,
            grid=grid,
            params=params,
            solver=solver,
        )

        epsilons[i] = epsilon
        mobilities[i] = mobility
        seeds[i] = trajectory_seed

        trajectory_metadata.append(
            {
                "trajectory_index": i,
                "seed": trajectory_seed,
                "epsilon": epsilon,
                "mobility": mobility,
                "initial_condition": {
                    "kind": ic_sample.kind,
                    "parameters": ic_sample.parameters,
                },
            }
        )

    splits = make_random_splits(
        config.n_trajectories,
        train_fraction=float(config.splits.get("train", 0.7)),
        val_fraction=float(config.splits.get("val", 0.15)),
        test_fraction=float(config.splits.get("test", 0.15)),
        seed=config.seed,
    )

    metadata = {
        "equation": config.equation,
        "seed": config.seed,
        "n_trajectories": config.n_trajectories,
        "grid": {
            "n": grid.n,
            "length": grid.length,
            "dx": grid.dx,
        },
        "solver": {
            "dt": solver.dt,
            "n_steps": solver.n_steps,
            "save_every": solver.save_every,
            "final_time": solver.final_time,
            "saved_dt": solver.dt * solver.save_every,
        },
        "params": config.params,
        "initial_condition": config.initial_condition,
        "trajectory_metadata": trajectory_metadata,
        "splits": config.splits,
    }

    return TrajectoryDataset(
        equation=config.equation,
        trajectories=trajectories,
        x=grid.x,
        t=saved_times,
        epsilons=epsilons,
        mobilities=mobilities,
        seeds=seeds,
        splits=splits,
        metadata=metadata,
    )


def summarize_dataset(dataset: TrajectoryDataset) -> dict[str, Any]:
    """Compute simple sanity-check diagnostics for a generated dataset."""
    grid = PeriodicGrid1D(
        n=int(dataset.metadata["grid"]["n"]),
        length=float(dataset.metadata["grid"]["length"]),
    )

    initial_energies = []
    final_energies = []
    max_energy_increases = []
    initial_masses = []
    final_masses = []
    max_abs_mass_drifts = []

    for i in range(dataset.n_trajectories):
        params = PhaseFieldParams(
            epsilon=float(dataset.epsilons[i]),
            mobility=float(dataset.mobilities[i]),
        )
        u = dataset.trajectories[i]

        energy_values = phase_field_energy(u, grid=grid, params=params, axis=-1)
        mass_values = mass(u, grid=grid, axis=-1)

        initial_energies.append(float(energy_values[0]))
        final_energies.append(float(energy_values[-1]))
        max_energy_increases.append(max_energy_increase(energy_values))
        initial_masses.append(float(mass_values[0]))
        final_masses.append(float(mass_values[-1]))
        max_abs_mass_drifts.append(float(np.max(np.abs(mass_values - mass_values[0]))))

    ic_kind_counts: dict[str, int] = {}
    trajectory_metadata = dataset.metadata.get("trajectory_metadata", [])

    if isinstance(trajectory_metadata, list):
        for item in trajectory_metadata:
            if not isinstance(item, dict):
                continue

            ic_info = item.get("initial_condition", {})
            if not isinstance(ic_info, dict):
                continue

            kind = str(ic_info.get("kind", "unknown"))
            ic_kind_counts[kind] = ic_kind_counts.get(kind, 0) + 1

    return {
        "equation": dataset.equation,
        "n_trajectories": dataset.n_trajectories,
        "n_saved": dataset.n_saved,
        "n_grid": dataset.n_grid,
        "t_final": float(dataset.t[-1]),
        "epsilon_min": float(np.min(dataset.epsilons)),
        "epsilon_max": float(np.max(dataset.epsilons)),
        "finite": bool(np.isfinite(dataset.trajectories).all()),
        "max_abs_value": float(np.max(np.abs(dataset.trajectories))),
        "energy_initial_mean": float(np.mean(initial_energies)),
        "energy_final_mean": float(np.mean(final_energies)),
        "max_energy_increase": float(np.max(max_energy_increases)),
        "mass_initial_mean": float(np.mean(initial_masses)),
        "mass_final_mean": float(np.mean(final_masses)),
        "max_abs_mass_drift": float(np.max(max_abs_mass_drifts)),
        "n_train": int(dataset.splits.train.size),
        "n_val": int(dataset.splits.val.size),
        "n_test": int(dataset.splits.test.size),
        "ic_kind_counts": ic_kind_counts,
    }


# def make_initial_condition(
#     *,
#     grid: PeriodicGrid1D,
#     equation: str,
#     epsilon: float,
#     config: dict[str, Any],
#     seed: int,
# ) -> Array:
#     """Generate one initial condition from config."""
#     rng = np.random.default_rng(seed)
#     kind = str(config.get("kind", "smooth_random"))

#     if kind == "smooth_random":
#         modes = _sample_int_range(
#             rng,
#             config,
#             min_key="modes_min",
#             max_key="modes_max",
#             default=8,
#         )
#         amplitude = _sample_float_range(
#             rng,
#             config,
#             min_key="amplitude_min",
#             max_key="amplitude_max",
#             default=0.5,
#         )
#         mean = _sample_float_range(
#             rng,
#             config,
#             min_key="mean_min",
#             max_key="mean_max",
#             default=0.0,
#         )

#         return smooth_random_field(
#             grid,
#             modes=modes,
#             amplitude=amplitude,
#             mean=mean,
#             seed=seed,
#         )

#     if kind == "small_random_perturbation":
#         base = _sample_float_range(
#             rng,
#             config,
#             min_key="base_min",
#             max_key="base_max",
#             default=0.0,
#         )
#         amplitude = _sample_float_range(
#             rng,
#             config,
#             min_key="amplitude_min",
#             max_key="amplitude_max",
#             default=0.01,
#         )

#         return small_random_perturbation(
#             grid,
#             base=base,
#             amplitude=amplitude,
#             seed=seed,
#         )

#     if kind == "tanh_interface_pair":
#         left = float(config.get("left", 0.25 * grid.length))
#         right = float(config.get("right", 0.75 * grid.length))

#         return tanh_interface_pair(grid, epsilon=epsilon, left=left, right=right)

#     raise ValueError(
#         f"Unknown initial condition kind {kind!r} for equation {equation!r}."
#     )
