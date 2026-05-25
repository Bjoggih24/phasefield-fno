"""Dataset generation for phase-field trajectory data."""

from __future__ import annotations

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
    def from_dicts(cls, raw: dict[str, Any]) -> DataGenerationConfig:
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


def load_generation_config(path: str | Path) -> DataGenerationConfig:
    """Load a data generation config from YAML."""
    with Path(path).open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    if not isinstance(raw, dict):
        raise ValueError("Config file must contain a YAML mapping.")

    return DataGenerationConfig.from_dicts(raw)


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


def make_initial_condition(
    *,
    grid: PeriodicGrid1D,
    equation: str,
    epsilon: float,
    config: dict[str, Any],
    seed: int,
) -> Array:
    """Generate one initial condition from config."""
    rng = np.random.default_rng(seed)
    kind = str(config.get("kind", "smooth_random"))

    if kind == "smooth_random":
        modes = _sample_int_range(
            rng,
            config,
            min_key="modes_min",
            max_key="modes_max",
            default=8,
        )
        amplitude = _sample_float_range(
            rng,
            config,
            min_key="amplitude_min",
            max_key="amplitude_max",
            default=0.5,
        )
        mean = _sample_float_range(
            rng,
            config,
            min_key="mean_min",
            max_key="mean_max",
            default=0.0,
        )

        return smooth_random_field(
            grid,
            modes=modes,
            amplitude=amplitude,
            mean=mean,
            seed=seed,
        )

    if kind == "small_random_perturbation":
        base = _sample_float_range(
            rng,
            config,
            min_key="base_min",
            max_key="base_max",
            default=0.0,
        )
        amplitude = _sample_float_range(
            rng,
            config,
            min_key="amplitude_min",
            max_key="amplitude_max",
            default=0.01,
        )

        return small_random_perturbation(
            grid,
            base=base,
            amplitude=amplitude,
            seed=seed,
        )

    if kind == "tanh_interface_pair":
        left = float(config.get("left", 0.25 * grid.length))
        right = float(config.get("right", 0.75 * grid.length))

        return tanh_interface_pair(grid, epsilon=epsilon, left=left, right=right)

    raise ValueError(
        f"Unknown initial condition kind {kind!r} for equation {equation!r}."
    )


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

    epsilon_spec = config.params.get("epsilon", 0.05)
    mobility_spec = config.params.get("mobility", 1.0)

    for i in range(config.n_trajectories):
        trajectory_seed = int(rng.integers(0, np.iinfo(np.int32).max))

        epsilon = _sample_scalar_parameter(rng, epsilon_spec, name="epsilon")
        mobility = _sample_scalar_parameter(rng, mobility_spec, name="mobility")

        params = PhaseFieldParams(epsilon=epsilon, mobility=mobility)
        u0 = make_initial_condition(
            grid=grid,
            equation=config.equation,
            epsilon=epsilon,
            config=config.initial_condition,
            seed=trajectory_seed,
        )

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
    }
