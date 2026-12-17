"""Run a small Allen-Cahn software demonstration on the CPU."""

import argparse
import csv
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    start = time.monotonic()
    parent = ROOT / "quickstart-output"
    parent.mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(dir=parent, prefix="demo-"))
    data, train, rollout = [
        yaml.safe_load((ROOT / "configs" / filename).read_text())
        for filename in (
            "data/allen_cahn/reported/mixture_large.yaml",
            "training/allen_cahn/reported/residual_fno.yaml",
            "evaluation/allen_cahn/reported/residual_id.yaml",
        )
    ]
    data.update(seed=3001, n_trajectories=16, output_path=str(out / "data.npz"))
    data["solver"]["n_steps"] = 50
    train.update(
        seed=5101,
        dataset_path=data["output_path"],
        output_dir=str(out / "model"),
        device="cpu",
    )
    train["training"]["n_epochs"] = 2
    train["model"].update(modes=8, width=8, n_layers=2, projection_hidden_channels=16)
    rollout.update(
        dataset_path=data["output_path"],
        device="cpu",
        max_plots=1,
        checkpoint_path=str(out / "model/best_model.pt"),
        output_dir=str(out / "rollout"),
    )
    for script, config in (
        ("generate_data", data),
        ("train_fno", train),
        ("evaluate_fno_rollout", rollout),
    ):
        path = out / f"{script}.yaml"
        path.write_text(yaml.safe_dump(config))
        subprocess.run(
            [sys.executable, f"scripts/{script}.py", "--config", str(path)],
            cwd=ROOT,
            check=True,
            env=dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"),
        )
    with (out / "rollout/rollout_metrics.csv").open() as handle:
        errors = [
            float(row["model_relative_l2_final"]) for row in csv.DictReader(handle)
        ]
    print(f"CPU demo ({len(errors)} test trajectories, {time.monotonic()-start:.1f} s)")
    print(f"Mean terminal relative L2 error: {statistics.mean(errors):.6f}")
    print(f"Outputs: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
