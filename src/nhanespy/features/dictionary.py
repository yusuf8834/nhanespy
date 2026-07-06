"""Feature dictionary helpers from grouped config and source metadata.

These experimental helpers build reviewable feature, group, and exclusion
tables from a grouped configuration schema. The current schema is close to a
study-level ``variables.yaml`` feature specification and may be generalized in a
later phase.
"""

from __future__ import annotations

from typing import Any

import pandas as pd


def build_feature_dictionary(
    variables_config: dict[str, Any],
    source_variables: pd.DataFrame,
    *,
    available_columns: list[str] | tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """Build a feature dictionary from grouped variable config and metadata.

    Parameters
    ----------
    variables_config
        Mapping with ``feature_groups`` and optional defaults.
    source_variables
        Source-variable manifest table.
    available_columns
        Optional model-matrix columns used to populate
        ``available_in_model_matrix``.

    Returns
    -------
    pandas.DataFrame
        Feature dictionary with source, group, description, transformation, and
        inclusion fields.
    """

    source_lookup = _source_lookup(source_variables)
    available = set(available_columns or ())
    default_transformation = variables_config.get("defaults", {}).get(
        "transformation",
        "raw",
    )
    rows: list[dict[str, Any]] = []
    for group, group_config in variables_config.get("feature_groups", {}).items():
        description = group_config.get("description")
        for spec in group_config.get("variables", []):
            variable = spec["variable"]
            source_variable = spec.get("source_variable", variable)
            metadata = source_lookup.get(str(source_variable), {})
            source_table = spec.get("source_table") or metadata.get("table")
            rows.append(
                {
                    "feature": variable,
                    "source_variable": source_variable,
                    "source_table": source_table,
                    "feature_group": group,
                    "feature_group_description": description,
                    "description": spec.get("description")
                    or metadata.get("description"),
                    "table_description": metadata.get("table_description"),
                    "component": metadata.get("component"),
                    "transformation": spec.get(
                        "transformation",
                        default_transformation,
                    ),
                    "feature_type": spec.get("feature_type"),
                    "inclusion_status": spec.get("inclusion_status", "selected"),
                    "rationale": spec.get("rationale"),
                    "available_in_model_matrix": (
                        variable in available if available_columns is not None else None
                    ),
                }
            )
    return pd.DataFrame(rows)


def build_feature_groups_table(variables_config: dict[str, Any]) -> pd.DataFrame:
    """Build a feature-group summary table from grouped variable config.

    Parameters
    ----------
    variables_config
        Mapping with a ``feature_groups`` section.

    Returns
    -------
    pandas.DataFrame
        One row per feature group with selected-variable counts and names.
    """

    rows = []
    for group, group_config in variables_config.get("feature_groups", {}).items():
        variables = group_config.get("variables", [])
        rows.append(
            {
                "feature_group": group,
                "description": group_config.get("description"),
                "selected_variable_count": len(variables),
                "selected_variables": "; ".join(
                    spec["variable"] for spec in variables
                ),
            }
        )
    return pd.DataFrame(rows)


def build_excluded_variables_table(
    variables_config: dict[str, Any],
    source_variables: pd.DataFrame,
    *,
    leakage_exclusions: pd.DataFrame | None = None,
    available_columns: list[str] | tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """Build an exclusion table from config and recorded leakage records.

    Parameters
    ----------
    variables_config
        Mapping with an optional ``exclusions`` section.
    source_variables
        Source-variable manifest table.
    leakage_exclusions
        Optional leakage records produced by target helpers.
    available_columns
        Optional model-matrix columns used to flag availability.

    Returns
    -------
    pandas.DataFrame
        Reviewable excluded-variable table.
    """

    source_lookup = _source_lookup(source_variables)
    rows: list[dict[str, Any]] = []
    for category, values in variables_config.get("exclusions", {}).items():
        if category == "protocol_pending":
            for item in values:
                rows.append(
                    {
                        "variable": item.get("variable"),
                        "variable_group": item.get("variable_group"),
                        "source_table": item.get("source_table"),
                        "exclusion_category": category,
                        "reason": item.get("reason"),
                        "description": None,
                        "available_in_model_matrix": None,
                    }
                )
            continue
        for item in values:
            variable = item["variable"]
            metadata = source_lookup.get(variable, {})
            rows.append(
                {
                    "variable": variable,
                    "variable_group": None,
                    "source_table": item.get("source_table") or metadata.get("table"),
                    "exclusion_category": category,
                    "reason": item.get("reason"),
                    "description": metadata.get("description"),
                    "available_in_model_matrix": (
                        variable in set(available_columns or ())
                        if available_columns is not None
                        else None
                    ),
                }
            )

    if leakage_exclusions is not None and not leakage_exclusions.empty:
        known = {
            row["variable"]
            for row in rows
            if row.get("variable") is not None
        }
        for _, exclusion in leakage_exclusions.iterrows():
            variable = exclusion["variable"]
            if variable in known:
                continue
            metadata = source_lookup.get(variable, {})
            rows.append(
                {
                    "variable": variable,
                    "variable_group": None,
                    "source_table": exclusion.get("source_table")
                    or metadata.get("table"),
                    "exclusion_category": exclusion.get("reason")
                    or "target_leakage",
                    "reason": exclusion.get("relationship"),
                    "description": metadata.get("description"),
                    "available_in_model_matrix": (
                        variable in set(available_columns or ())
                        if available_columns is not None
                        else None
                    ),
                }
            )
    return pd.DataFrame(rows)


def _source_lookup(source_variables: pd.DataFrame) -> dict[str, dict[str, Any]]:
    return {
        str(row["variable"]): row.to_dict()
        for _, row in source_variables.iterrows()
    }


__all__ = [
    "build_excluded_variables_table",
    "build_feature_dictionary",
    "build_feature_groups_table",
]
