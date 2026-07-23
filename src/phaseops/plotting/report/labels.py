"""Central publication labels and scientifically fixed ordering."""

from __future__ import annotations

EQUATIONS = ("allen_cahn", "cahn_hilliard")
EQUATION_LABELS = {
    "allen_cahn": "Allen–Cahn",
    "cahn_hilliard": "Cahn–Hilliard",
}
SUPPORT_LEVELS = ("s0", "s1", "s2", "s3")
SHELLS = ("a0", "a1", "a2", "a3", "a4")
EVALUATIONS = (
    "id",
    "ood_epsilon_high",
    "ood_epsilon_low",
    "ood_initial_conditions",
)

SUPPORT_LABELS = {
    "s0": r"$\mathsf{S}_0$",
    "s1": r"$\mathsf{S}_1$",
    "s2": r"$\mathsf{S}_2$",
    "s3": r"$\mathsf{S}_3$",
}
SHELL_LABELS = {
    "a0": r"$\mathsf{A}_0$",
    "a1": r"$\mathsf{A}_1$",
    "a2": r"$\mathsf{A}_2$",
    "a3": r"$\mathsf{A}_3$",
    "a4": r"$\mathsf{A}_4$",
}
BREAKPOINT_EVIDENCE_LABELS = {
    "strong_flattening_knee": "Reportable flattening knee",
    "qualified_flattening_knee": "Qualified flattening knee",
    "unstable_steepening_tail": "No reportable breakpoint",
    "linear_preferred": "Linear relation preferred",
}
EVALUATION_LABELS = {
    "id": "ID",
    "ood_epsilon_high": r"high $\epsilon$",
    "ood_epsilon_low": r"low $\epsilon$",
    "ood_initial_conditions": "OOD IC",
}
AC_SUPPORT_METHODS = (
    "baseline_original_512",
    "same_ic_1024",
    "wide_ic_512",
)
AC_SUPPORT_LABELS = {
    "baseline_original_512": "Original 512",
    "same_ic_1024": "Same support 1024",
    "wide_ic_512": "Widened 512",
}
CH_METHODS = (
    "baseline",
    "mass_penalty_l1",
    "mass_projection",
    "mean_free_residual",
)
CH_METHOD_LABELS = {
    "baseline": "Baseline",
    "mass_penalty_l1": r"Penalty $\lambda=1$",
    "mass_projection": "Projection",
    "mean_free_residual": "Mean-free",
}
TARGET_LABELS = {
    "final_error": r"$e_T$",
    "time_mean_error": r"$e_{\mathrm{mean}}$",
    "max_over_time_error": r"$e_{\max}$",
}
IC_FAMILIES = ("localized_bump", "multi_tanh_interfaces", "random_fourier")
IC_FAMILY_LABELS = {
    "localized_bump": "localized bump",
    "multi_tanh_interfaces": "multi-tanh interfaces",
    "random_fourier": "random Fourier",
}


def ordered(
    values: set[str], expected: tuple[str, ...], *, name: str
) -> tuple[str, ...]:
    """Validate and return a frozen categorical order."""
    unexpected = sorted(values - set(expected))
    missing = sorted(set(expected) - values)
    if missing or unexpected:
        raise ValueError(
            f"Unexpected {name}: missing={missing!r}, unexpected={unexpected!r}."
        )
    return expected
