"""Solver and spectral utility subpackage.

Import concrete functions from their modules, for example:

    from phaseops.solvers.allen_cahn import solve_allen_cahn
    from phaseops.solvers.cahn_hilliard import solve_cahn_hilliard
    from phaseops.solvers.spectral import spectral_derivative

We intentionally avoid eager imports here to prevent circular imports between
equation utilities and solver modules.
"""

__all__: list[str] = []
