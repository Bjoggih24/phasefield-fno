"""Deterministic, report-facing figures and tables.

The modules in this package render frozen results.  They never train models,
generate scientific datasets, or refit statistical analyses.
"""

from phaseops.plotting.report.export import save_figure
from phaseops.plotting.report.sources import ReportPaths

__all__ = ["ReportPaths", "save_figure"]
