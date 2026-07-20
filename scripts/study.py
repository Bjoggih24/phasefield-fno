"""Inspect study manifests and plan commands without executing experiments."""

from phaseops.studies import main as studies_main


def main() -> None:
    """Delegate to the manifest-aware, read-only study planner."""
    print(studies_main())


if __name__ == "__main__":
    main()
