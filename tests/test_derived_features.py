"""Tests for derived feature helpers."""

from __future__ import annotations

import pandas as pd
import pytest

from nhanespy.features import (
    DerivedFeatureResult,
    DerivedFeatureSpec,
    add_dentition_count_features,
    add_oscillometric_blood_pressure_averages,
    add_pure_tone_average_features,
    derive_dentition_count_features,
    derive_oscillometric_blood_pressure_averages,
    derive_pure_tone_average_features,
    derive_row_mean_feature,
    mean_measurement,
)
from nhanespy.mapping import MappingKind, MappingStatus, SourceVariableMapping


def _mapping(
    harmonized_variable: str,
    variables: tuple[str, ...],
    *,
    fallback_variables: tuple[str, ...] = (),
) -> SourceVariableMapping:
    return SourceVariableMapping(
        harmonized_variable,
        2017,
        source_family="BPX",
        source_variables=variables,
        fallback_variables=fallback_variables,
        status=MappingStatus.AVAILABLE_REQUIRES_DERIVATION_REBUILD,
        kind=MappingKind.DERIVED,
        reason="Fixture mapping for source-aware derived feature tests.",
    )


def test_mean_measurement_uses_available_numeric_values() -> None:
    frame = pd.DataFrame(
        {
            "A": [1, 2, None],
            "B": [3, None, None],
            "C": [5, 8, None],
        }
    )

    result = mean_measurement(frame, ["A", "B", "C"])

    assert result.tolist()[:2] == [3.0, 5.0]
    assert pd.isna(result.iloc[2])


def test_mean_measurement_respects_min_count() -> None:
    frame = pd.DataFrame({"A": [1, 2], "B": [3, None], "C": [5, None]})

    result = mean_measurement(frame, ["A", "B", "C"], min_count=2)

    assert result.iloc[0] == 3.0
    assert pd.isna(result.iloc[1])


def test_mean_measurement_requires_columns() -> None:
    with pytest.raises(KeyError, match="Missing measurement columns: B"):
        mean_measurement(pd.DataFrame({"A": [1]}), ["A", "B"])


def test_add_oscillometric_blood_pressure_averages_appends_means() -> None:
    frame = pd.DataFrame(
        {
            "SEQN": [1, 2],
            "BPXOSY1": [120, 130],
            "BPXOSY2": [122, None],
            "BPXOSY3": [124, 136],
            "BPXODI1": [80, 90],
            "BPXODI2": [82, None],
            "BPXODI3": [84, 96],
            "BPXOPLS1": [70, 75],
            "BPXOPLS2": [72, None],
            "BPXOPLS3": [74, 81],
        }
    )

    result = add_oscillometric_blood_pressure_averages(frame)

    assert result["BPXOSY_AVG"].tolist() == [122.0, 133.0]
    assert result["BPXODI_AVG"].tolist() == [82.0, 93.0]
    assert result["BPXOPLS_AVG"].tolist() == [72.0, 78.0]
    assert "BPXOSY_AVG" not in frame.columns


def test_add_pure_tone_average_features_handles_invalid_threshold_codes() -> None:
    frame = pd.DataFrame(
        {
            "AUXU500R": [10, 666],
            "AUXU1K1R": [20, 20],
            "AUXU2KR": [30, 888],
            "AUXU4KR": [40, 40],
            "AUXU500L": [15, 20],
            "AUXU1K1L": [25, 30],
            "AUXU2KL": [35, 40],
            "AUXU4KL": [45, 50],
        }
    )

    result = add_pure_tone_average_features(frame)

    assert result["HEARING_PTA_RIGHT"].tolist()[0] == 25.0
    assert pd.isna(result["HEARING_PTA_RIGHT"].iloc[1])
    assert result["HEARING_PTA_LEFT"].tolist() == [30.0, 35.0]
    assert result["HEARING_PTA_BETTER_EAR"].tolist() == [25.0, 35.0]
    assert result["HEARING_PTA_WORSE_EAR"].tolist() == [30.0, 35.0]
    assert "HEARING_PTA_RIGHT" not in frame.columns


def test_add_dentition_count_features_counts_interpretable_tooth_codes() -> None:
    frame = pd.DataFrame(
        {
            "OHX01TC": [2, 4, 9],
            "OHX02TC": [1, 3, None],
            "OHX03TC": [4, 5, None],
        }
    )

    result = add_dentition_count_features(
        frame,
        tooth_count_columns=("OHX01TC", "OHX02TC", "OHX03TC"),
    )

    assert result["DENTITION_NATURAL_TEETH_COUNT"].tolist()[:2] == [2, 0]
    assert result["DENTITION_MISSING_TEETH_COUNT"].tolist()[:2] == [1, 1]
    assert result["DENTITION_IMPLANT_COUNT"].tolist()[:2] == [0, 1]
    assert result["DENTITION_ROOT_FRAGMENT_COUNT"].tolist()[:2] == [0, 1]
    assert pd.isna(result["DENTITION_NATURAL_TEETH_COUNT"].iloc[2])


def test_add_dentition_count_features_requires_tooth_columns() -> None:
    with pytest.raises(KeyError, match="Missing tooth count columns"):
        add_dentition_count_features(
            pd.DataFrame({"OHX01TC": [1]}),
            tooth_count_columns=("OHX01TC", "OHX02TC"),
        )


def test_derived_feature_spec_requires_source_mappings() -> None:
    with pytest.raises(ValueError, match="source variable mapping"):
        DerivedFeatureSpec(
            name="test_feature",
            output_columns=("TEST_OUT",),
            required_variables=("TEST1",),
            source_mappings=(),
        )


def test_derive_row_mean_feature_uses_fallback_and_reports() -> None:
    frame = pd.DataFrame(
        {
            "SEQN": [1.0, 2.0],
            "BPXSY1": [120, 130],
            "BPXSY2": [122, 132],
            "BPXSY3": [124, None],
        }
    )
    mapping = _mapping(
        "BPXOSY_AVG",
        ("BPXOSY1", "BPXOSY2", "BPXOSY3"),
        fallback_variables=("BPXSY1", "BPXSY2", "BPXSY3"),
    )

    result = derive_row_mean_feature(
        frame,
        output_name="BPXOSY_AVG",
        columns=("BPXOSY1", "BPXOSY2", "BPXOSY3"),
        fallback_columns=("BPXSY1", "BPXSY2", "BPXSY3"),
        mappings=(mapping,),
    )

    assert isinstance(result, DerivedFeatureResult)
    assert result.data["BPXOSY_AVG"].tolist() == [122.0, 131.0]
    assert "BPXSY1" in result.data.columns
    report = result.report.iloc[0]
    assert report["status"] == "derived_with_fallback"
    assert report["used_fallback_variables"] == "BPXSY1; BPXSY2; BPXSY3"
    assert report["preserves_sources"]


def test_derive_row_mean_feature_reports_missing_sources_without_output() -> None:
    frame = pd.DataFrame({"SEQN": [1.0], "BPXOSY1": [120]})
    mapping = _mapping("BPXOSY_AVG", ("BPXOSY1", "BPXOSY2", "BPXOSY3"))

    result = derive_row_mean_feature(
        frame,
        output_name="BPXOSY_AVG",
        columns=("BPXOSY1", "BPXOSY2", "BPXOSY3"),
        mappings=(mapping,),
    )

    assert "BPXOSY_AVG" not in result.data.columns
    report = result.report.iloc[0]
    assert report["status"] == "skipped_missing_sources"
    assert report["missing_variables"] == "BPXOSY2; BPXOSY3"


def test_derive_row_mean_feature_can_raise_on_missing_sources() -> None:
    mapping = _mapping("BPXOSY_AVG", ("BPXOSY1", "BPXOSY2"))

    with pytest.raises(KeyError, match="Missing source variables"):
        derive_row_mean_feature(
            pd.DataFrame({"BPXOSY1": [120]}),
            output_name="BPXOSY_AVG",
            columns=("BPXOSY1", "BPXOSY2"),
            mappings=(mapping,),
            errors="raise",
        )


def test_derive_oscillometric_blood_pressure_averages_reports_each_output() -> None:
    frame = pd.DataFrame(
        {
            "BPXOSY1": [120],
            "BPXOSY2": [122],
            "BPXOSY3": [124],
            "BPXODI1": [80],
            "BPXODI2": [82],
            "BPXODI3": [84],
            "BPXOPLS1": [70],
            "BPXOPLS2": [72],
            "BPXOPLS3": [74],
        }
    )
    mapping = _mapping(
        "blood_pressure_averages",
        (
            "BPXOSY1",
            "BPXOSY2",
            "BPXOSY3",
            "BPXODI1",
            "BPXODI2",
            "BPXODI3",
            "BPXOPLS1",
            "BPXOPLS2",
            "BPXOPLS3",
        ),
    )

    result = derive_oscillometric_blood_pressure_averages(
        frame,
        mappings=(mapping,),
    )

    assert result.data["BPXOSY_AVG"].iloc[0] == 122.0
    assert result.data["BPXODI_AVG"].iloc[0] == 82.0
    assert result.data["BPXOPLS_AVG"].iloc[0] == 72.0
    assert result.report["feature"].tolist() == [
        "BPXOSY_AVG",
        "BPXODI_AVG",
        "BPXOPLS_AVG",
    ]
    assert result.report["status"].tolist() == ["derived", "derived", "derived"]


def test_derive_pure_tone_average_features_reports_all_missing_output() -> None:
    frame = pd.DataFrame(
        {
            "AUXU500R": [666],
            "AUXU1K1R": [888],
            "AUXU2KR": [666],
            "AUXU4KR": [888],
            "AUXU500L": [666],
            "AUXU1K1L": [888],
            "AUXU2KL": [666],
            "AUXU4KL": [888],
        }
    )
    mapping = SourceVariableMapping(
        "pure_tone_average_features",
        2017,
        source_family="AUX",
        source_variables=tuple(frame.columns),
        status=MappingStatus.AVAILABLE_REQUIRES_DERIVATION_REBUILD,
        kind=MappingKind.DERIVED,
    )

    result = derive_pure_tone_average_features(frame, mappings=(mapping,))

    assert pd.isna(result.data["HEARING_PTA_RIGHT"].iloc[0])
    assert result.report.loc[0, "status"] == "derived_all_missing_output"
    assert "AUXU500R" in result.report.loc[0, "used_variables"]


def test_derive_dentition_count_features_reports_missing_components() -> None:
    mapping = SourceVariableMapping(
        "dentition_count_features",
        2017,
        source_family="OHXDEN",
        source_variables=("OHX01TC", "OHX02TC"),
        status=MappingStatus.AVAILABLE_REQUIRES_DERIVATION_REBUILD,
        kind=MappingKind.DERIVED,
    )

    result = derive_dentition_count_features(
        pd.DataFrame({"OHX01TC": [2]}),
        mappings=(mapping,),
        tooth_count_columns=("OHX01TC", "OHX02TC"),
    )

    assert "DENTITION_NATURAL_TEETH_COUNT" not in result.data.columns
    assert result.report.loc[0, "status"] == "skipped_missing_sources"
    assert result.report.loc[0, "missing_variables"] == "OHX02TC"
