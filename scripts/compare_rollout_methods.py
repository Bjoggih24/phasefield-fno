"""Compare rollout summaries across methods."""

from __future__ import annotations

import argparse

from phaseops.analysis.rollout_comparison import (
    parse_method_spec,
    save_comparison_outputs,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--method",
        action="append",
        required=True,
        help=(
            "Method specification of the form name=path. "
            "Can be provided multiple times."
        ),
    )
    parser.add_argument(
        "--equation",
        required=True,
        choices=["allen_cahn", "cahn_hilliard"],
        help="Equation name used to label the comparison rows.",
    )
    parser.add_argument(
        "--reference-method",
        default=None,
        help="Optional method name to use as the delta/comparison reference.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory where comparison CSV/Markdown outputs will be written.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    methods = [parse_method_spec(spec) for spec in args.method]

    method_names = [method.name for method in methods]
    if len(method_names) != len(set(method_names)):
        raise ValueError(f"Method names must be unique, got {method_names}.")

    if args.reference_method is not None and args.reference_method not in method_names:
        raise ValueError(
            f"Reference method {args.reference_method!r} is not among "
            f"the provided methods: {method_names}."
        )

    outputs = save_comparison_outputs(
        methods=methods,
        equation=args.equation,
        output_dir=args.output_dir,
        reference_method=args.reference_method,
    )

    print("Saved rollout comparison outputs:")
    for name, path in outputs.items():
        print(f"  {name}: {path}")


if __name__ == "__main__":
    main()
