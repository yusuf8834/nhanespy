"""Tests for derived feature helpers."""

from __future__ import annotations

import pandas as pd
import pytest

from nhanespy.features import (
    DerivedFeatureResult,
    DerivedFeatureSpec,
    add_blood_pressure_averages,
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


# Smallest positive IBM float: what some XPT readers (and frames loaded
# outside NHANESPy) hold for a recorded 0.
XPT_ZERO = 5.397605346934028e-79


def _cross_device_frame() -> pd.DataFrame:
    """Rows as a 2015-2016 + 2017-2018 + 2017-2020 cross-cycle build has them."""

    nan = float("nan")
    return pd.DataFrame(
        {
            "SEQN": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            # auscultatory (BPX): rows 1-4
            "BPXSY1": [120.0, 130.0, 140.0, 110.0, nan, nan],
            "BPXSY2": [124.0, 134.0, nan, nan, nan, nan],
            "BPXSY3": [nan, 138.0, nan, nan, nan, nan],
            "BPXSY4": [128.0, nan, nan, nan, nan, nan],
            "BPXDI1": [0.0, 80.0, 90.0, 0.0, nan, nan],
            "BPXDI2": [70.0, XPT_ZERO, nan, XPT_ZERO, nan, nan],
            "BPXDI3": [nan, 84.0, nan, nan, nan, nan],
            "BPXDI4": [74.0, nan, nan, nan, nan, nan],
            "BPXPLS": [60.0, 70.0, 80.0, 90.0, nan, nan],
            "BPXPULS": [1.0, 1.0, 2.0, 1.0, nan, nan],
            # oscillometric (BPXO): row 3 has both devices (2017-2018), row 5 only
            "BPXOSY1": [nan, nan, 150.0, nan, 118.0, nan],
            "BPXOSY2": [nan, nan, 152.0, nan, 122.0, nan],
            "BPXOSY3": [nan, nan, nan, nan, nan, nan],
            "BPXODI1": [nan, nan, 95.0, nan, 76.0, nan],
            "BPXODI2": [nan, nan, 97.0, nan, 78.0, nan],
            "BPXODI3": [nan, nan, nan, nan, nan, nan],
            "BPXOPLS1": [nan, nan, 81.0, nan, 64.0, nan],
            "BPXOPLS2": [nan, nan, 83.0, nan, 66.0, nan],
            "BPXOPLS3": [nan, nan, nan, nan, nan, nan],
        }
    )


@pytest.mark.parametrize("zero", [0.0, XPT_ZERO])
def test_add_blood_pressure_averages_treats_zero_readings_as_missing(
    zero: float,
) -> None:
    frame = pd.DataFrame(
        {
            "BPXSY1": [120.0, 130.0],
            "BPXSY2": [124.0, 134.0],
            "BPXDI1": [zero, zero],
            "BPXDI2": [80.0, zero],
            "BPXPLS": [70.0, 72.0],
        }
    )

    result = add_blood_pressure_averages(frame)

    assert result["BP_DIASTOLIC_AVG"].iloc[0] == 80.0
    # All diastolic readings zero: missing, not 0.
    assert pd.isna(result["BP_DIASTOLIC_AVG"].iloc[1])
    assert result["BP_SYSTOLIC_AVG"].tolist() == [122.0, 132.0]
    assert result["BP_METHOD"].tolist() == ["auscultatory", "auscultatory"]


def test_add_blood_pressure_averages_combines_devices_into_one_column_set() -> None:
    frame = _cross_device_frame()

    result = add_blood_pressure_averages(frame)

    systolic = result["BP_SYSTOLIC_AVG"].tolist()
    diastolic = result["BP_DIASTOLIC_AVG"].tolist()
    pulse = result["BP_PULSE_AVG"].tolist()
    # Row 1: four auscultatory readings, diastolic 0 dropped.
    assert systolic[0] == pytest.approx((120 + 124 + 128) / 3)
    assert diastolic[0] == 72.0
    assert pulse[0] == 60.0  # BPXPLS rate, never the BPXPULS code
    # Row 2: near-zero XPT diastolic dropped.
    assert systolic[1] == 134.0
    assert diastolic[1] == 82.0
    # Row 3: both devices (2017-2018); oscillometric wins by default.
    assert (systolic[2], diastolic[2], pulse[2]) == (151.0, 96.0, 82.0)
    # Row 4: only zero diastolic readings.
    assert systolic[3] == 110.0
    assert pd.isna(diastolic[3])
    # Row 5: oscillometric only.
    assert (systolic[4], diastolic[4], pulse[4]) == (120.0, 77.0, 65.0)
    # Row 6: no readings.
    assert pd.isna(systolic[5]) and pd.isna(diastolic[5]) and pd.isna(pulse[5])
    assert result["BP_METHOD"].tolist()[:5] == [
        "auscultatory",
        "auscultatory",
        "oscillometric",
        "auscultatory",
        "oscillometric",
    ]
    assert pd.isna(result["BP_METHOD"].iloc[5])
    assert result.loc[:, frame.columns].equals(frame)
    assert "BP_SYSTOLIC_AVG" not in frame.columns


def test_add_blood_pressure_averages_can_prefer_auscultatory() -> None:
    result = add_blood_pressure_averages(_cross_device_frame(), prefer="auscultatory")

    row = result.iloc[2]
    assert (row["BP_SYSTOLIC_AVG"], row["BP_DIASTOLIC_AVG"], row["BP_PULSE_AVG"]) == (
        140.0,
        90.0,
        80.0,
    )
    assert row["BP_METHOD"] == "auscultatory"
    assert result["BP_METHOD"].iloc[4] == "oscillometric"


def test_add_blood_pressure_averages_does_not_mix_devices_within_a_row() -> None:
    frame = pd.DataFrame(
        {"BPXOSY1": [118.0], "BPXSY1": [120.0], "BPXDI1": [80.0], "BPXPLS": [70.0]}
    )

    result = add_blood_pressure_averages(frame)

    assert result["BP_METHOD"].iloc[0] == "oscillometric"
    assert result["BP_SYSTOLIC_AVG"].iloc[0] == 118.0
    assert pd.isna(result["BP_DIASTOLIC_AVG"].iloc[0])
    assert pd.isna(result["BP_PULSE_AVG"].iloc[0])


def test_add_blood_pressure_averages_keeps_rows_without_systolic() -> None:
    nan = float("nan")
    frame = pd.DataFrame(
        {
            # 1: auscultatory pulse only; 2: auscultatory diastolic only;
            # 3: oscillometric pulse only; 4: pulse from both devices;
            # 5: oscillometric pulse, but auscultatory systolic; 6: nothing
            # valid (zero diastolic).
            "BPXSY1": [nan, nan, nan, nan, 120.0, nan],
            "BPXDI1": [nan, 70.0, nan, nan, 80.0, 0.0],
            "BPXPLS": [60.0, nan, nan, 64.0, 66.0, nan],
            "BPXOSY1": [nan] * 6,
            "BPXOPLS1": [nan, nan, 72.0, 74.0, 76.0, nan],
        }
    )

    default = add_blood_pressure_averages(frame)
    auscultatory = add_blood_pressure_averages(frame, prefer="auscultatory")

    assert default["BP_PULSE_AVG"].fillna(-1).tolist() == [60, -1, 72, 74, 66, -1]
    assert default["BP_DIASTOLIC_AVG"].fillna(-1).tolist() == [-1, 70, -1, -1, 80, -1]
    assert default["BP_SYSTOLIC_AVG"].fillna(-1).tolist() == [-1, -1, -1, -1, 120, -1]
    assert default["BP_METHOD"].fillna("none").tolist() == [
        "auscultatory",
        "auscultatory",
        "oscillometric",
        "oscillometric",
        "auscultatory",
        "none",
    ]
    # ``prefer`` decides only row 4, which has a pulse from both devices.
    assert auscultatory["BP_PULSE_AVG"].fillna(-1).tolist() == [60, -1, 72, 64, 66, -1]
    assert auscultatory["BP_METHOD"].iloc[3] == "auscultatory"
    assert auscultatory["BP_METHOD"].iloc[2] == "oscillometric"


def test_add_blood_pressure_averages_min_count_and_single_device_frames() -> None:
    frame = pd.DataFrame(
        {"BPXOSY1": [118.0, 120.0], "BPXOSY2": [122.0, None], "BPXODI1": [70, 72]}
    )

    result = add_blood_pressure_averages(frame, min_count=2, method_name="device")

    assert result["BP_SYSTOLIC_AVG"].iloc[0] == 120.0
    assert pd.isna(result["BP_SYSTOLIC_AVG"].iloc[1])
    assert pd.isna(result["BP_DIASTOLIC_AVG"].iloc[0])  # one reading < min_count
    assert result["device"].iloc[0] == "oscillometric"
    assert pd.isna(result["device"].iloc[1])


def test_add_blood_pressure_averages_validates_inputs() -> None:
    with pytest.raises(KeyError, match="No blood pressure systolic columns"):
        add_blood_pressure_averages(pd.DataFrame({"BPXPLS": [70.0]}))
    with pytest.raises(ValueError, match="prefer must be"):
        add_blood_pressure_averages(
            pd.DataFrame({"BPXSY1": [120.0]}),
            prefer="mercury",  # type: ignore[arg-type]
        )


def test_derive_oscillometric_blood_pressure_pulse_fallback_uses_bpxpls() -> None:
    frame = pd.DataFrame(
        {
            "SEQN": [1.0, 2.0],
            "BPXSY1": [120.0, 130.0],
            "BPXSY2": [122.0, 132.0],
            "BPXSY3": [124.0, 134.0],
            "BPXDI1": [80.0, 82.0],
            "BPXDI2": [80.0, 82.0],
            "BPXDI3": [80.0, 82.0],
            "BPXPLS": [64.0, 88.0],
            "BPXPULS": [1.0, 2.0],
        }
    )
    mapping = _mapping("BPXOPLS_AVG", ("BPXOPLS1",), fallback_variables=("BPXPLS",))

    result = derive_oscillometric_blood_pressure_averages(frame, mappings=(mapping,))

    assert result.data["BPXOPLS_AVG"].tolist() == [64.0, 88.0]
    pulse_report = result.report.set_index("feature").loc["BPXOPLS_AVG"]
    assert pulse_report["used_fallback_variables"] == "BPXPLS"


def _derive_bp(frame: pd.DataFrame, **kwargs: object) -> DerivedFeatureResult:
    mapping = _mapping("blood_pressure", ("BPXOSY1",), fallback_variables=("BPXSY1",))
    return derive_oscillometric_blood_pressure_averages(
        frame, mappings=(mapping,), **kwargs
    )


def test_derive_oscillometric_blood_pressure_falls_back_per_row() -> None:
    frame = _cross_device_frame()

    result = _derive_bp(frame)

    # Same values as the per-row helper, under this helper's column names.
    expected = add_blood_pressure_averages(frame)
    for name, expected_name in (
        ("BPXOSY_AVG", "BP_SYSTOLIC_AVG"),
        ("BPXODI_AVG", "BP_DIASTOLIC_AVG"),
        ("BPXOPLS_AVG", "BP_PULSE_AVG"),
    ):
        pd.testing.assert_series_equal(
            result.data[name], expected[expected_name], check_names=False
        )
    # Row 1: reading 4 averaged, zero diastolic reading dropped.
    assert result.data["BPXOSY_AVG"].iloc[0] == pytest.approx((120 + 124 + 128) / 3)
    assert result.data["BPXODI_AVG"].iloc[0] == 72.0
    assert result.data.loc[:, frame.columns].equals(frame)

    report = result.report.set_index("feature")
    assert report["status"].tolist() == ["derived_with_fallback"] * 3
    systolic = report.loc["BPXOSY_AVG"]
    assert systolic["used_fallback_variables"] == "BPXSY1; BPXSY2; BPXSY3; BPXSY4"
    assert systolic["used_variables"] == (
        "BPXOSY1; BPXOSY2; BPXOSY3; BPXSY1; BPXSY2; BPXSY3; BPXSY4"
    )
    assert systolic["message"].startswith("Fallback variables used for 3 of 6 rows")


def test_derive_oscillometric_blood_pressure_keeps_rows_without_systolic() -> None:
    """Diastolic and pulse means stay when only the systolic readings are missing."""

    nan = float("nan")
    frame = pd.DataFrame(
        {
            **{f"BPXOSY{n}": [nan, nan] for n in (1, 2, 3)},
            **{f"BPXODI{n}": [80.0, 82.0] for n in (1, 2, 3)},
            **{f"BPXOPLS{n}": [70.0, 72.0] for n in (1, 2, 3)},
        }
    )
    auscultatory = {
        **{f"BPXSY{n}": [nan, 120.0] for n in (1, 2, 3)},
        **{f"BPXDI{n}": [nan, 76.0] for n in (1, 2, 3)},
        "BPXPLS": [64.0, 66.0],
    }

    single = _derive_bp(frame)
    both = _derive_bp(frame.assign(**auscultatory))

    assert single.data["BPXODI_AVG"].tolist() == [80.0, 82.0]
    assert single.data["BPXOPLS_AVG"].tolist() == [70.0, 72.0]
    # Row 2 has a usable auscultatory systolic mean, so all three outputs
    # come from that device.
    assert both.data["BPXODI_AVG"].tolist() == [80.0, 76.0]
    assert both.data["BPXOPLS_AVG"].tolist() == [70.0, 66.0]


def test_derive_oscillometric_blood_pressure_fourth_reading_is_optional() -> None:
    frame = _cross_device_frame().loc[[0, 1]]
    auscultatory = [column for column in frame if not column.startswith("BPXO")]
    frame = frame[auscultatory].drop(columns=["BPXSY4", "BPXDI4"])

    result = _derive_bp(frame)

    assert result.data["BPXOSY_AVG"].tolist() == [122.0, 134.0]
    assert result.data["BPXODI_AVG"].tolist() == [70.0, 82.0]
    report = result.report.set_index("feature")
    assert report.loc["BPXOSY_AVG", "used_variables"] == "BPXSY1; BPXSY2; BPXSY3"

    # Any other absent fallback reading still skips the output.
    skipped = _derive_bp(frame.drop(columns="BPXSY3"))
    assert "BPXOSY_AVG" not in skipped.data.columns
    assert skipped.report["status"].tolist()[0] == "skipped_missing_sources"
    assert skipped.report["message"].iloc[0].endswith("fallback variables: BPXSY3")
    with pytest.raises(KeyError, match="BPXSY3"):
        _derive_bp(frame.drop(columns="BPXSY3"), errors="raise")
