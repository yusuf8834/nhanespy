"""Tests for lightweight exploration plotting helpers."""

from __future__ import annotations

import matplotlib
import pandas as pd
import pytest

matplotlib.use("Agg")

from matplotlib.axes import Axes  # noqa: E402

from nhanespy.explore import (  # noqa: E402
    cycle_comparison_summary,
    missingness_summary,
    plot_cycle_availability,
    plot_missingness,
    plot_value_counts,
    value_counts_summary,
)


def test_plot_missingness_returns_axes() -> None:
    frame = pd.DataFrame({"RIDAGEYR": [30, None], "BMXBMI": [25.0, None]})
    summary = missingness_summary(frame)

    axes = plot_missingness(summary)

    assert isinstance(axes, Axes)
    assert axes.get_xlabel() == "Missing percent"
    assert len(axes.patches) == 2


def test_plot_value_counts_returns_axes() -> None:
    frame = pd.DataFrame({"RIAGENDR": [1, 1, 2, pd.NA]})
    summary = value_counts_summary(frame, columns="RIAGENDR")

    axes = plot_value_counts(summary, variable="RIAGENDR")

    assert isinstance(axes, Axes)
    assert axes.get_xlabel() == "Count"
    assert len(axes.patches) == 3


def test_plot_value_counts_raises_for_missing_variable() -> None:
    summary = value_counts_summary(pd.DataFrame({"RIAGENDR": [1]}))

    with pytest.raises(ValueError, match="RIDAGEYR"):
        plot_value_counts(summary, variable="RIDAGEYR")


def test_plot_cycle_availability_returns_axes() -> None:
    summary = cycle_comparison_summary(
        pd.DataFrame(
            {
                "nhanes_cycle_id": ["2017-2018", "2021-2023"],
                "RIDAGEYR": [30, None],
                "BMXBMI": [25.0, None],
            }
        )
    )

    axes = plot_cycle_availability(summary)

    assert isinstance(axes, Axes)
    assert axes.get_ylabel() == "Variable count"
    assert len(axes.patches) == 4


def test_plot_helpers_validate_required_columns() -> None:
    with pytest.raises(KeyError, match="missing_percent"):
        plot_missingness(pd.DataFrame({"variable": ["RIDAGEYR"]}))
