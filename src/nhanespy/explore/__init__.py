"""Experimental DataFrame-first exploration helpers for NHANES data.

The :mod:`nhanespy.explore` surface contains lightweight summaries for raw
NHANES tables, participant-level datasets, and repeated cross-sectional
outputs. These helpers preserve raw values and return deterministic pandas
DataFrames for notebook review and downstream auditing.

The module is experimental in Phase 7. Import helpers from this submodule
rather than the top-level :mod:`nhanespy` namespace while schemas are being
hardened.
"""

from .plots import plot_cycle_availability, plot_missingness, plot_value_counts
from .readiness import (
    cycle_comparison_summary,
    mapping_gap_summary,
    recipe_readiness_summary,
)
from .summaries import (
    missingness_summary,
    numeric_distribution_summary,
    special_code_summary,
    value_counts_summary,
)

__all__ = [
    "cycle_comparison_summary",
    "mapping_gap_summary",
    "missingness_summary",
    "numeric_distribution_summary",
    "plot_cycle_availability",
    "plot_missingness",
    "plot_value_counts",
    "recipe_readiness_summary",
    "special_code_summary",
    "value_counts_summary",
]
