"""Tests for pooled NHANES survey weights across cycles."""

from __future__ import annotations

import warnings

import pandas as pd
import pytest

import nhanespy
from nhanespy.weights import add_pooled_weight

PRE = "prepandemic-2017-2020"


def _frame(rows: list[tuple[str, dict[str, float | None]]]) -> pd.DataFrame:
    """Build a small frame from (cycle_id, {weight_column: value}) rows."""

    return pd.DataFrame(
        [{"nhanes_cycle_id": cycle, **weights} for cycle, weights in rows]
    )


def test_four_cycle_pool_matches_cdc_year_fractions() -> None:
    frame = _frame(
        [
            ("2011-2012", {"WTMEC2YR": 46000.0}),
            ("2011-2012", {"WTMEC2YR": 0.0}),
            ("2013-2014", {"WTMEC2YR": 92000.0}),
            ("2015-2016", {"WTMEC2YR": 23000.0}),
            (PRE, {"WTMECPRP": 115000.0}),
            (PRE, {"WTMECPRP": 0.0}),
        ]
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result, report = add_pooled_weight(frame, "mec", return_report=True)

    assert result["WTMEC_POOLED"].tolist() == pytest.approx(
        [10000.0, 0.0, 20000.0, 5000.0, 40000.0, 0.0]
    )
    assert report["cycle_id"].tolist() == [
        "2011-2012",
        "2013-2014",
        "2015-2016",
        PRE,
    ]
    assert report["source_weight"].tolist() == ["WTMEC2YR"] * 3 + ["WTMECPRP"]
    assert report["factor"].tolist() == pytest.approx(
        [2 / 9.2, 2 / 9.2, 2 / 9.2, 3.2 / 9.2]
    )
    assert report["total_years"].tolist() == pytest.approx([9.2] * 4)
    assert report["zero"].tolist() == [1, 0, 0, 1]
    assert report["positive"].tolist() == [1, 1, 1, 1]
    assert report["missing"].tolist() == [0, 0, 0, 0]
    assert "WTMEC_POOLED" not in frame.columns


def test_interview_kind_uses_interview_weights() -> None:
    frame = _frame(
        [
            ("2015-2016", {"WTINT2YR": 5200.0, "WTMEC2YR": 1.0}),
            (PRE, {"WTINTPRP": 5200.0, "WTMECPRP": 1.0}),
        ]
    )

    result, report = add_pooled_weight(frame, "interview", return_report=True)

    assert result["WTINT_POOLED"].tolist() == pytest.approx([2000.0, 3200.0])
    assert report["source_weight"].tolist() == ["WTINT2YR", "WTINTPRP"]


def test_exam_is_an_alias_of_mec() -> None:
    frame = _frame(
        [
            ("2015-2016", {"WTINT2YR": 1.0, "WTMEC2YR": 5200.0}),
            (PRE, {"WTINTPRP": 1.0, "WTMECPRP": 5200.0}),
        ]
    )

    result, report = add_pooled_weight(frame, "exam", return_report=True)
    expected = add_pooled_weight(frame, "mec")

    pd.testing.assert_frame_equal(result, expected)
    assert result["WTMEC_POOLED"].tolist() == pytest.approx([2000.0, 3200.0])
    assert report["source_weight"].tolist() == ["WTMEC2YR", "WTMECPRP"]


def test_single_cycle_keeps_weights_unchanged() -> None:
    frame = _frame([(PRE, {"WTMECPRP": 1234.5}), (PRE, {"WTMECPRP": 0.0})])

    result = add_pooled_weight(frame, "mec")

    assert result["WTMEC_POOLED"].tolist() == pytest.approx([1234.5, 0.0])


def test_2001_onward_two_year_cycles_divide_by_cycle_count() -> None:
    frame = _frame(
        [
            ("2001-2002", {"WTMEC2YR": 100.0}),
            ("2003-2004", {"WTMEC2YR": 300.0}),
        ]
    )

    result, report = add_pooled_weight(frame, "mec", return_report=True)

    assert result["WTMEC_POOLED"].tolist() == pytest.approx([50.0, 150.0])
    assert report["source_weight"].tolist() == ["WTMEC2YR", "WTMEC2YR"]


def test_1999_2002_uses_four_year_weights_unscaled() -> None:
    frame = _frame(
        [
            ("1999-2000", {"WTMEC2YR": 999.0, "WTMEC4YR": 400.0}),
            ("2001-2002", {"WTMEC2YR": 999.0, "WTMEC4YR": 600.0}),
        ]
    )

    result, report = add_pooled_weight(frame, "mec", return_report=True)

    assert result["WTMEC_POOLED"].tolist() == pytest.approx([400.0, 600.0])
    assert report["source_weight"].tolist() == ["WTMEC4YR", "WTMEC4YR"]
    assert report["factor"].tolist() == pytest.approx([1.0, 1.0])


def test_1999_2004_combines_four_year_and_two_year_weights() -> None:
    # CDC: MEC6YR = 2/3 * WTMEC4YR for 1999-2002, 1/3 * WTMEC2YR for 2003-2004.
    frame = _frame(
        [
            ("1999-2000", {"WTINT2YR": 1.0, "WTINT4YR": 300.0}),
            ("2001-2002", {"WTINT2YR": 1.0, "WTINT4YR": 600.0}),
            ("2003-2004", {"WTINT2YR": 900.0}),
        ]
    )

    result = add_pooled_weight(frame, "interview")

    assert result["WTINT_POOLED"].tolist() == pytest.approx([200.0, 400.0, 300.0])


def test_1999_2000_alone_uses_two_year_weight() -> None:
    frame = _frame([("1999-2000", {"WTMEC2YR": 10.0})])

    result = add_pooled_weight(frame, "mec")

    assert result["WTMEC_POOLED"].tolist() == [10.0]


def test_four_year_weight_column_missing_raises() -> None:
    frame = _frame(
        [
            ("1999-2000", {"WTMEC2YR": 10.0}),
            ("2001-2002", {"WTMEC2YR": 10.0}),
        ]
    )

    with pytest.raises(ValueError, match="WTMEC4YR"):
        add_pooled_weight(frame, "mec")


def test_1999_2000_with_later_cycle_but_without_2001_2002_raises() -> None:
    frame = _frame(
        [
            ("1999-2000", {"WTMEC2YR": 10.0, "WTMEC4YR": 5.0}),
            ("2003-2004", {"WTMEC2YR": 10.0}),
        ]
    )

    with pytest.raises(ValueError, match="2001-2002"):
        add_pooled_weight(frame, "mec")


def test_2017_2018_with_prepandemic_raises() -> None:
    frame = _frame(
        [
            ("2017-2018", {"WTMEC2YR": 10.0}),
            (PRE, {"WTMECPRP": 10.0}),
        ]
    )

    with pytest.raises(ValueError, match="already contain the 2017-2018"):
        add_pooled_weight(frame, "mec")


@pytest.mark.parametrize(
    ("cycle", "message"),
    [
        ("2019-2020", "2017-March 2020 pre-pandemic"),
        ("2023-2024", "August 2021-August 2023"),
        ("nnyfs-2012", "National Youth Fitness Survey"),
    ],
)
def test_unsupported_cycles_raise(cycle: str, message: str) -> None:
    frame = _frame(
        [("2015-2016", {"WTMEC2YR": 10.0}), (cycle, {"WTMEC2YR": 10.0})]
    )

    with pytest.raises(ValueError, match=message):
        add_pooled_weight(frame, "mec")


def test_unknown_cycle_value_raises() -> None:
    frame = _frame([("1988-1994", {"WTMEC2YR": 10.0})])

    with pytest.raises(ValueError, match="Unknown NHANES cycle '1988-1994'"):
        add_pooled_weight(frame, "mec")


def test_2021_2023_alone_is_silent_and_pooled_warns() -> None:
    alone = _frame([("2021-2022", {"WTMEC2YR": 10.0})])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert add_pooled_weight(alone, "mec")["WTMEC_POOLED"].tolist() == [10.0]

    pooled = _frame(
        [
            (PRE, {"WTMECPRP": 52.0}),
            ("2021-2022", {"WTMEC2YR": 52.0}),
        ]
    )
    with pytest.warns(UserWarning, match="does not recommend"):
        result = add_pooled_weight(pooled, "mec")

    assert result["WTMEC_POOLED"].tolist() == pytest.approx([32.0, 20.0])


def test_missing_weight_column_for_present_cycle_raises() -> None:
    frame = _frame(
        [
            ("2015-2016", {"WTMEC2YR": 10.0}),
            (PRE, {"WTMEC2YR": 10.0}),
        ]
    )

    with pytest.raises(ValueError, match="needs weight column 'WTMECPRP'"):
        add_pooled_weight(frame, "mec")


def test_entirely_missing_weight_for_a_cycle_raises() -> None:
    frame = _frame(
        [
            ("2015-2016", {"WTMEC2YR": 10.0, "WTMECPRP": None}),
            (PRE, {"WTMEC2YR": 10.0, "WTMECPRP": None}),
        ]
    )

    with pytest.raises(ValueError, match="entirely missing for cycle"):
        add_pooled_weight(frame, "mec")


def test_partially_missing_weights_warn_and_are_reported() -> None:
    frame = _frame(
        [
            ("2013-2014", {"WTMEC2YR": 10.0}),
            ("2013-2014", {"WTMEC2YR": None}),
            ("2015-2016", {"WTMEC2YR": 30.0}),
        ]
    )

    with pytest.warns(UserWarning, match=r"1 row\(s\) have a missing source"):
        result, report = add_pooled_weight(frame, "mec", return_report=True)

    assert result["WTMEC_POOLED"].iloc[0] == pytest.approx(5.0)
    assert pd.isna(result["WTMEC_POOLED"].iloc[1])
    assert report["missing"].tolist() == [1, 0]


def test_zero_and_tiny_xpt_zero_weights_are_counted_as_zero() -> None:
    frame = _frame(
        [
            ("2015-2016", {"WTMEC2YR": 40.0}),
            ("2015-2016", {"WTMEC2YR": 0.0}),
            ("2015-2016", {"WTMEC2YR": 5.397605346934028e-79}),
        ]
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result, report = add_pooled_weight(frame, "mec", return_report=True)

    assert result["WTMEC_POOLED"].tolist() == [40.0, 0.0, 0.0]
    assert report.loc[0, ["positive", "zero", "missing"]].tolist() == [1, 2, 0]


def test_negative_weight_raises() -> None:
    frame = _frame([("2015-2016", {"WTMEC2YR": -1.0})])

    with pytest.raises(ValueError, match="negative"):
        add_pooled_weight(frame, "mec")


def test_missing_cycle_id_raises() -> None:
    frame = pd.DataFrame(
        {"nhanes_cycle_id": ["2015-2016", None], "WTMEC2YR": [1.0, 2.0]}
    )

    with pytest.raises(ValueError, match="1 row\\(s\\) have no value"):
        add_pooled_weight(frame, "mec")


def test_argument_validation() -> None:
    frame = _frame([("2015-2016", {"WTMEC2YR": 1.0})])

    with pytest.raises(ValueError, match="kind must be"):
        add_pooled_weight(frame, "examination")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Cycle column 'cycle'"):
        add_pooled_weight(frame, "mec", cycle_column="cycle")
    with pytest.raises(ValueError, match="source weight"):
        add_pooled_weight(frame, "mec", name="WTMEC2YR")


def test_custom_name_and_cycle_column() -> None:
    frame = pd.DataFrame(
        {
            "cycle": pd.Categorical(["2013-2014", "2015-2016"]),
            "WTINT2YR": [10.0, 20.0],
        }
    )

    result = add_pooled_weight(
        frame,
        "interview",
        name="wt_pooled",
        cycle_column="cycle",
    )

    assert result["wt_pooled"].tolist() == pytest.approx([5.0, 10.0])


def test_add_pooled_weight_is_exported_at_top_level() -> None:
    assert nhanespy.add_pooled_weight is add_pooled_weight
    assert "add_pooled_weight" in nhanespy.__all__
