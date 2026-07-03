"""Analyze OOD-IC subgroup diagnostics for the AC data-support ablation."""

from __future__ import annotations

import argparse
from pathlib import Path

from phaseops.analysis.ic_diagnostics import (
    parse_diagnostic_method_spec,
    save_ic_diagnostic_outputs,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--method",
        action="append",
        required=True,
        help="Method specification of the form name=path. Can be repeated.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Directory where diagnostic outputs are written.",
    )
    parser.add_argument(
        "--reference-method",
        type=str,
        default="baseline_original_512",
        help="Reference method used for delta tables.",
    )
    parser.add_argument(
        "--eval-dataset",
        type=str,
        default="ood_initial_conditions",
        help="Evaluation dataset name to analyze.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    methods = [parse_diagnostic_method_spec(spec) for spec in args.method]

    outputs = save_ic_diagnostic_outputs(
        methods=methods,
        equation="allen_cahn",
        eval_dataset=args.eval_dataset,
        output_dir=Path(args.output_dir),
        reference_method=args.reference_method,
    )

    print("Saved AC OOD-IC diagnostics:")
    for name, path in outputs.items():
        print(f"  {name}: {path}")


if __name__ == "__main__":
    main()
