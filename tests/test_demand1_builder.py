"""Tests for the demand1 repeated cross-sectional NHANES builder."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "examples" / (
    "build_nhanes_repeated_cross_sectional.py"
)
SPEC = importlib.util.spec_from_file_location("demand1_builder", SCRIPT)
assert SPEC is not None
builder = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = builder
SPEC.loader.exec_module(builder)


def test_cycle_midpoint_and_table_name_helpers() -> None:
    assert builder.cycle_midpoint("2017-2018") == "2018-01-01"
    assert builder.table_name("DEMO", "J") == "DEMO_J"
    assert builder.table_name("DEMO", "P") == "P_DEMO"


def test_transform_for_sociln_maps_core_and_optional_columns() -> None:
    raw = pd.DataFrame(
        {
            "SEQN": [1001.0, 1002.0],
            "cycle": ["2017-2018", "2017-2018"],
            "date": ["2018-01-01", "2018-01-01"],
            "RIDAGEYR": [42, 65],
            "RIAGENDR": [1, 2],
            "RIDRETH3": [3, 4],
            "BMXBMI": [24.2, 31.5],
            "BMXWAIST": [84.0, 101.5],
            "BPXSY1": [120.0, 140.0],
            "BPXSY2": [118.0, 136.0],
            "BPXDI1": [80.0, 84.0],
            "BPXDI2": [78.0, 82.0],
            "LBXTC": [180.0, 220.0],
            "LBXGH": [5.4, 6.8],
            "SMQ020": [2, 1],
            "SMQ040": [pd.NA, 1],
            "PAQ605": [1, 1],
            "PAQ610": [1.0, 2.0],
            "PAD615": [30.0, 10.0],
            "PAQ620": [1, 1],
            "PAQ625": [3.0, 1.0],
            "PAD630": [20.0, 5.0],
            "SLD012": [7.0, 6.0],
            "DPQ010": [0, 2],
            "DPQ020": [1, 3],
            "WTMEC2YR": [0.5, 1.5],
        }
    )

    result = builder.transform_for_sociln(raw)

    assert list(result.columns) == list(builder.OUTPUT_COLUMNS)
    assert result["patient_id"].tolist() == [
        "NHANES_2017-2018_1001",
        "NHANES_2017-2018_1002",
    ]
    assert result["systolic_bp"].tolist() == [119.0, 138.0]
    assert result["diastolic_bp"].tolist() == [79.0, 83.0]
    assert result["smoking"].tolist() == [0.0, 1.0]
    assert result["exercise_minutes"].tolist() == [90.0, 25.0]
    assert result["stress_score"].tolist() == [1, 5]


def test_build_pseudo_longitudinal_cohorts_reuses_stratum_ids_across_cycles() -> None:
    table = pd.DataFrame(
        {
            "patient_id": ["a", "b", "c", "d"],
            "date": ["2016-01-01", "2016-01-01", "2018-01-01", "2018-01-01"],
            "cycle": ["2015-2016", "2015-2016", "2017-2018", "2017-2018"],
            "seqn": [1, 2, 3, 4],
            "age": [45, 46, 47, 48],
            "sex": [1, 1, 1, 1],
            "race_ethnicity": [3, 3, 3, 3],
            "bmi": [28.0, 29.0, 27.0, 28.0],
            "waist_circumference": [90.0, 92.0, 89.0, 91.0],
            "systolic_bp": [120.0, 122.0, 118.0, 119.0],
            "diastolic_bp": [80.0, 82.0, 79.0, 80.0],
            "total_cholesterol": [180.0, 182.0, 176.0, 178.0],
            "hba1c": [5.5, 5.6, 5.4, 5.5],
            "smoking": [0.0, 0.0, 0.0, 0.0],
            "exercise_minutes": [100.0, 110.0, 120.0, 130.0],
            "diet_score": [pd.NA, pd.NA, pd.NA, pd.NA],
            "sleep_hours": [7.0, 7.2, 7.4, 7.6],
            "stress_score": [2.0, 3.0, 1.0, 2.0],
            "site_weight": [0.5, 0.6, 0.7, 0.8],
            "intervention_nhanes_cycle": [0, 0, 0, 0],
        }
    )

    result = builder.build_pseudo_longitudinal_cohorts(
        table,
        min_rows_per_stratum=1,
    )

    assert len(result) == 2
    assert result["patient_id"].nunique() == 1
    assert result["date"].tolist() == ["2016-01-01", "2018-01-01"]
    assert result["bmi"].tolist() == [28.5, 27.5]


def test_transform_for_sociln_uses_cycle_fallback_columns() -> None:
    raw = pd.DataFrame(
        {
            "SEQN": [1001.0],
            "cycle": ["2009-2010"],
            "date": ["2010-01-01"],
            "RIDAGEYR": [42],
            "RIAGENDR": [1],
            "RIDRETH1": [4],
            "BMXBMI": [24.2],
            "LBXTC": [180.0],
            "SLD010H": [8.0],
            "WTINT2YR": [1.2],
        }
    )

    result = builder.transform_for_sociln(raw)

    assert result.loc[0, "race_ethnicity"] == 4
    assert result.loc[0, "sleep_hours"] == 8.0
    assert result.loc[0, "site_weight"] == 1.2


def test_transform_for_sociln_rejects_missing_required_columns() -> None:
    raw = pd.DataFrame(
        {
            "SEQN": [1001.0],
            "cycle": ["2017-2018"],
            "date": ["2018-01-01"],
            "RIDAGEYR": [42],
            "RIAGENDR": [1],
            "BMXBMI": [24.2],
        }
    )

    with pytest.raises(ValueError, match="missing required columns"):
        builder.transform_for_sociln(raw)


def test_load_cycle_tables_skips_optional_failures_and_validates_required() -> None:
    frames = {
        "DEMO_J": pd.DataFrame({"SEQN": [1.0], "RIDAGEYR": [40], "RIAGENDR": [1]}),
        "BMX_J": pd.DataFrame({"SEQN": [1.0], "BMXBMI": [25.0]}),
        "TCHOL_J": pd.DataFrame({"SEQN": [1.0], "LBXTC": [180.0]}),
        "BPX_J": pd.DataFrame({"SEQN": [1.0], "BPXSY1": [120.0]}),
    }

    def loader(name: str, **_: object) -> pd.DataFrame:
        if name not in frames:
            raise builder.NHANESDownloadError("missing optional table")
        return frames[name]

    result = builder.load_cycle_tables(
        builder.CycleSpec("2017-2018", "J"),
        table_loader=loader,
    )

    assert list(result["SEQN"]) == [1.0]
    assert "BPXSY1" in result.columns
    assert "cycle" in result.columns
    assert "date" in result.columns


def test_load_cycle_tables_rejects_duplicate_seqn_rows() -> None:
    frames = {
        "DEMO_J": pd.DataFrame(
            {"SEQN": [1.0, 1.0], "RIDAGEYR": [40, 41], "RIAGENDR": [1, 1]}
        ),
        "BMX_J": pd.DataFrame({"SEQN": [1.0], "BMXBMI": [25.0]}),
        "TCHOL_J": pd.DataFrame({"SEQN": [1.0], "LBXTC": [180.0]}),
    }

    def loader(name: str, **_: object) -> pd.DataFrame:
        return frames[name]

    with pytest.raises(ValueError, match="duplicate SEQN"):
        builder.load_cycle_tables(
            builder.CycleSpec("2017-2018", "J"),
            table_loader=loader,
            include_optional=False,
        )


def test_build_pseudo_longitudinal_cohorts_requires_multiple_cycles() -> None:
    table = pd.DataFrame(
        {
            "patient_id": ["a", "b", "c", "d"],
            "date": ["2016-01-01", "2016-01-01", "2018-01-01", "2018-01-01"],
            "cycle": ["2015-2016", "2015-2016", "2017-2018", "2017-2018"],
            "seqn": [1, 2, 3, 4],
            "age": [45, 46, 45, 46],
            "sex": [1, 1, 2, 2],
            "race_ethnicity": [3, 3, 4, 4],
            "bmi": [28.0, 29.0, 27.0, 28.0],
            "waist_circumference": [90.0, 92.0, 89.0, 91.0],
            "systolic_bp": [120.0, 122.0, 118.0, 119.0],
            "diastolic_bp": [80.0, 82.0, 79.0, 80.0],
            "total_cholesterol": [180.0, 182.0, 176.0, 178.0],
            "hba1c": [5.5, 5.6, 5.4, 5.5],
            "smoking": [0.0, 0.0, 0.0, 0.0],
            "exercise_minutes": [100.0, 110.0, 120.0, 130.0],
            "diet_score": [pd.NA, pd.NA, pd.NA, pd.NA],
            "sleep_hours": [7.0, 7.2, 7.4, 7.6],
            "stress_score": [2.0, 3.0, 1.0, 2.0],
            "site_weight": [0.5, 0.6, 0.7, 0.8],
            "intervention_nhanes_cycle": [0, 0, 0, 0],
        }
    )

    result = builder.build_pseudo_longitudinal_cohorts(
        table,
        min_rows_per_stratum=1,
    )

    assert result.empty
