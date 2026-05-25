"""Equation definitions and physical diagnostics.

Import concrete functions from their modules, for example:

    from phaseops.equations.allen_cahn import allen_cahn_rhs
    from phaseops.equations.cahn_hilliard import chemical_potential
    from phaseops.equations.energy import phase_field_energy

We intentionally avoid eager imports here to prevent circular imports between
equation utilities and solver modules.
"""

__all__: list[str] = []
