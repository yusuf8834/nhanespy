"""Lightweight matplotlib plots for NHANES exploration summaries."""

from __future__ import annotations

from typing import Any

import pandas as pd


def plot_missingness(
    summary: pd.DataFrame,
    *,
    ax: Any | None = None,
    max_rows: int = 20,
) -> Any:
    """Plot missing percentages from :func:`missingness_summary` output.

    Parameters
    ----------
    summary
        Missingness summary DataFrame with ``variable`` and
        ``missing_percent`` columns.
    ax
        Optional matplotlib axes. When omitted, a new axes is created.
    max_rows
        Maximum number of summary rows to plot.

    Returns
    -------
    matplotlib.axes.Axes
        Axes containing a horizontal bar chart.
    """

    _ensure_columns(summary, ("variable", "missing_percent"), parameter="summary")
    axes = _axes(ax)
    plot_frame = summary.head(max_rows).copy()
    labels = _summary_labels(plot_frame, value_column="variable")
    axes.barh(labels, plot_frame["missing_percent"].astype(float))
    axes.set_xlabel("Missing percent")
    axes.set_ylabel("Variable")
    axes.set_title("Missingness")
    axes.invert_yaxis()
    return axes


def plot_value_counts(
    summary: pd.DataFrame,
    *,
    variable: str | None = None,
    ax: Any | None = None,
    max_rows: int = 20,
) -> Any:
    """Plot counts from :func:`value_counts_summary` output.

    Parameters
    ----------
    summary
        Value-count summary DataFrame with ``variable``, ``value``, ``count``,
        and ``is_missing`` columns.
    variable
        Optional variable to filter before plotting.
    ax
        Optional matplotlib axes. When omitted, a new axes is created.
    max_rows
        Maximum number of value-count rows to plot.

    Returns
    -------
    matplotlib.axes.Axes
        Axes containing a horizontal bar chart.
    """

    _ensure_columns(
        summary,
        ("variable", "value", "count", "is_missing"),
        parameter="summary",
    )
    plot_frame = summary
    if variable is not None:
        plot_frame = plot_frame[plot_frame["variable"].astype(str).eq(variable)]
        if plot_frame.empty:
            raise ValueError(f"No value-count rows found for variable {variable!r}")
    plot_frame = plot_frame.head(max_rows).copy()
    axes = _axes(ax)
    labels = [
        _value_count_label(row)
        for row in plot_frame.to_dict(orient="records")
    ]
    axes.barh(labels, plot_frame["count"].astype(float))
    axes.set_xlabel("Count")
    axes.set_ylabel("Value")
    axes.set_title("Value Counts")
    axes.invert_yaxis()
    return axes


def plot_cycle_availability(
    summary: pd.DataFrame,
    *,
    ax: Any | None = None,
) -> Any:
    """Plot available and missing variable counts by cycle.

    Parameters
    ----------
    summary
        Cycle comparison summary with ``cycle_id``,
        ``available_variable_count``, and ``missing_variable_count`` columns.
    ax
        Optional matplotlib axes. When omitted, a new axes is created.

    Returns
    -------
    matplotlib.axes.Axes
        Axes containing grouped cycle availability bars.
    """

    _ensure_columns(
        summary,
        ("cycle_id", "available_variable_count", "missing_variable_count"),
        parameter="summary",
    )
    axes = _axes(ax)
    x_positions = range(len(summary))
    width = 0.4
    available = summary["available_variable_count"].astype(float)
    missing = summary["missing_variable_count"].astype(float)
    axes.bar(
        [position - width / 2 for position in x_positions],
        available,
        width=width,
        label="Available",
    )
    axes.bar(
        [position + width / 2 for position in x_positions],
        missing,
        width=width,
        label="Missing",
    )
    axes.set_xticks(list(x_positions), summary["cycle_id"].astype(str).tolist())
    axes.set_ylabel("Variable count")
    axes.set_title("Cycle Availability")
    axes.legend()
    return axes


def _axes(ax: Any | None) -> Any:
    if ax is not None:
        return ax
    import matplotlib.pyplot as plt

    _, axes = plt.subplots()
    return axes


def _ensure_columns(
    frame: pd.DataFrame,
    columns: tuple[str, ...],
    *,
    parameter: str,
) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        formatted = ", ".join(missing)
        raise KeyError(f"{parameter} missing required columns: {formatted}")


def _summary_labels(frame: pd.DataFrame, *, value_column: str) -> list[str]:
    group_columns = [
        column
        for column in frame.columns
        if column not in {value_column, "missing_percent", "count"}
        and column.startswith("nhanes_cycle")
    ]
    labels: list[str] = []
    for row in frame.to_dict(orient="records"):
        prefix = " / ".join(str(row[column]) for column in group_columns)
        value = str(row[value_column])
        labels.append(f"{prefix}: {value}" if prefix else value)
    return labels


def _value_count_label(row: dict[str, Any]) -> str:
    value = "<missing>" if row.get("is_missing") else str(row.get("value"))
    variable = str(row.get("variable"))
    return f"{variable}: {value}"


__all__ = [
    "plot_cycle_availability",
    "plot_missingness",
    "plot_value_counts",
]
