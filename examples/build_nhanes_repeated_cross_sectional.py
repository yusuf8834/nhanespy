"""Build a socilN-compatible repeated cross-sectional NHANES CSV.

This script intentionally treats NHANES as repeated cross-sectional data, not
as true person-level longitudinal follow-up. The direct export has one row per
respondent per cycle. The optional pseudo-longitudinal export aggregates
matched demographic/risk strata across cycles so socilN's longitudinal fitter
can model population-stratum shifts over time.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import nhanespy as nh  # noqa: E402
from nhanespy.download import NHANESDownloadError, NHANESParseError  # noqa: E402


@dataclass(frozen=True, slots=True)
class CycleSpec:
    """Describe one NHANES cycle to export."""

    cycle: str
    suffix: str


DEFAULT_CYCLES: tuple[CycleSpec, ...] = (
    CycleSpec("2007-2008", "E"),
    CycleSpec("2009-2010", "F"),
    CycleSpec("2011-2012", "G"),
    CycleSpec("2013-2014", "H"),
    CycleSpec("2015-2016", "I"),
    CycleSpec("2017-2018", "J"),
)

REQUIRED_PREFIXES = ("DEMO", "BMX", "TCHOL")
OPTIONAL_PREFIXES = ("BPX", "GHB", "SMQ", "PAQ", "SLQ", "DPQ")
ACTIVITY_WEEKLY_MINUTE_SPECS = (
    ("PAQ605", "PAQ610", "PAD615"),
    ("PAQ620", "PAQ625", "PAD630"),
    ("PAQ635", "PAQ640", "PAD645"),
    ("PAQ650", "PAQ655", "PAD660"),
    ("PAQ665", "PAQ670", "PAD675"),
)
OUTPUT_COLUMNS = (
    "patient_id",
    "date",
    "cycle",
    "seqn",
    "age",
    "sex",
    "race_ethnicity",
    "bmi",
    "waist_circumference",
    "systolic_bp",
    "diastolic_bp",
    "total_cholesterol",
    "hba1c",
    "smoking",
    "exercise_minutes",
    "diet_score",
    "sleep_hours",
    "stress_score",
    "site_weight",
    "intervention_nhanes_cycle",
)

TableLoader = Callable[..., pd.DataFrame]


def cycle_midpoint(cycle: str) -> str:
    """Return a stable date label for a survey cycle."""

    try:
        _, end_year = cycle.split("-", maxsplit=1)
        int(end_year)
    except ValueError as exc:
        raise ValueError(f"Cycle must look like '2017-2018': {cycle}") from exc
    return f"{end_year}-01-01"


def table_name(prefix: str, suffix: str) -> str:
    """Return the public NHANES table name for a prefix and cycle suffix."""

    prefix = prefix.strip().upper()
    suffix = suffix.strip().upper()
    if suffix == "P":
        return f"P_{prefix}"
    if suffix:
        return f"{prefix}_{suffix}"
    return prefix


def load_cycle_tables(
    spec: CycleSpec,
    *,
    table_loader: TableLoader = nh.table,
    cache_dir: str | Path | None = None,
    include_optional: bool = True,
    timeout: float = 60,
    retries: int = 2,
) -> pd.DataFrame:
    """Load and merge raw NHANES tables for one cycle."""

    frames: dict[str, pd.DataFrame] = {}
    for prefix in REQUIRED_PREFIXES:
        frames[prefix] = table_loader(
            table_name(prefix, spec.suffix),
            cache_dir=cache_dir,
            timeout=timeout,
            retries=retries,
        )
        _validate_unique_seqn(
            frames[prefix],
            table_name=table_name(prefix, spec.suffix),
        )

    if include_optional:
        for prefix in OPTIONAL_PREFIXES:
            try:
                frames[prefix] = table_loader(
                    table_name(prefix, spec.suffix),
                    cache_dir=cache_dir,
                    timeout=timeout,
                    retries=retries,
                )
                _validate_unique_seqn(
                    frames[prefix],
                    table_name=table_name(prefix, spec.suffix),
                )
            except (NHANESDownloadError, NHANESParseError, ValueError):
                continue

    merged = frames["DEMO"].copy()
    for prefix, frame in frames.items():
        if prefix == "DEMO" or "SEQN" not in frame.columns:
            continue
        merged = merged.merge(
            frame,
            on="SEQN",
            how="left",
            suffixes=("", f"_{prefix}"),
            validate="one_to_one",
        )

    merged["cycle"] = spec.cycle
    merged["date"] = cycle_midpoint(spec.cycle)
    return merged


def transform_for_sociln(raw: pd.DataFrame) -> pd.DataFrame:
    """Map merged NHANES columns into the socilN patient-table shape."""

    required = {"SEQN", "cycle", "date", "RIDAGEYR", "RIAGENDR", "BMXBMI", "LBXTC"}
    missing = sorted(required.difference(raw.columns))
    if missing:
        raise ValueError(f"Merged NHANES data is missing required columns: {missing}")

    output = pd.DataFrame(index=raw.index)
    output["patient_id"] = raw.apply(_respondent_id, axis=1)
    output["date"] = raw["date"]
    output["cycle"] = raw["cycle"]
    output["seqn"] = raw["SEQN"]
    output["age"] = raw["RIDAGEYR"]
    output["sex"] = raw["RIAGENDR"]
    output["race_ethnicity"] = _first_available(raw, ("RIDRETH3", "RIDRETH1"))
    output["bmi"] = raw["BMXBMI"]
    output["waist_circumference"] = _first_available(raw, ("BMXWAIST",))
    output["systolic_bp"] = _mean_available(
        raw,
        ("BPXSY1", "BPXSY2", "BPXSY3", "BPXSY4"),
    )
    output["diastolic_bp"] = _mean_available(
        raw,
        ("BPXDI1", "BPXDI2", "BPXDI3", "BPXDI4"),
    )
    output["total_cholesterol"] = raw["LBXTC"]
    output["hba1c"] = _first_available(raw, ("LBXGH",))
    output["smoking"] = _derive_current_smoking(raw)
    output["exercise_minutes"] = _derive_exercise_minutes(raw)
    output["diet_score"] = pd.NA
    output["sleep_hours"] = _first_available(raw, ("SLD012", "SLD010H"))
    output["stress_score"] = _derive_stress_score(raw)
    output["site_weight"] = _first_available(raw, ("WTMEC2YR", "WTINT2YR"))
    output["intervention_nhanes_cycle"] = 0
    return output.loc[:, OUTPUT_COLUMNS]


def build_repeated_cross_sectional(
    cycles: Sequence[CycleSpec] = DEFAULT_CYCLES,
    *,
    table_loader: TableLoader = nh.table,
    cache_dir: str | Path | None = None,
    include_optional: bool = True,
    timeout: float = 60,
    retries: int = 2,
) -> pd.DataFrame:
    """Build the direct one-row-per-respondent repeated cross-sectional export."""

    pieces = [
        transform_for_sociln(
            load_cycle_tables(
                spec,
                table_loader=table_loader,
                cache_dir=cache_dir,
                include_optional=include_optional,
                timeout=timeout,
                retries=retries,
            )
        )
        for spec in cycles
    ]
    return pd.concat(pieces, ignore_index=True)


def build_pseudo_longitudinal_cohorts(
    table: pd.DataFrame,
    *,
    min_rows_per_stratum: int = 20,
    min_cycles_per_stratum: int = 2,
) -> pd.DataFrame:
    """Aggregate comparable population strata into pseudo-longitudinal tracks."""

    prepared = table.copy()
    prepared["age_group"] = pd.cut(
        prepared["age"],
        bins=[0, 20, 40, 60, 80, 200],
        labels=["00-19", "20-39", "40-59", "60-79", "80+"],
        right=False,
    ).astype("string")
    prepared["bmi_group"] = pd.cut(
        prepared["bmi"],
        bins=[0, 18.5, 25, 30, 200],
        labels=["underweight", "normal", "overweight", "obese"],
        right=False,
    ).astype("string")

    group_columns = ["age_group", "sex", "race_ethnicity", "bmi_group"]
    numeric_columns = [
        column
        for column in OUTPUT_COLUMNS
        if column not in {"patient_id", "date", "cycle", *group_columns}
        and pd.api.types.is_numeric_dtype(prepared[column])
    ]
    filtered = (
        prepared.dropna(subset=group_columns)
        .groupby(["cycle", "date", *group_columns], dropna=False, observed=True)
        .filter(lambda frame: len(frame) >= min_rows_per_stratum)
    )
    filtered = filtered.groupby(group_columns, dropna=False, observed=True).filter(
        lambda frame: frame["cycle"].nunique() >= min_cycles_per_stratum
    )
    groupby_columns = ["cycle", "date", *group_columns]
    cohort = (
        filtered.groupby(groupby_columns, dropna=False, observed=True)[numeric_columns]
        .mean()
        .reset_index()
    )
    if cohort.empty:
        empty = pd.DataFrame(columns=[*OUTPUT_COLUMNS, "age_group", "bmi_group"])
        return empty.astype({"age_group": "string", "bmi_group": "string"})
    cohort["patient_id"] = cohort.apply(_stratum_id, axis=1)
    cohort["seqn"] = pd.NA
    cohort["intervention_nhanes_cycle"] = 0
    for column in OUTPUT_COLUMNS:
        if column not in cohort.columns:
            cohort[column] = pd.NA
    return cohort.loc[:, [*OUTPUT_COLUMNS, "age_group", "bmi_group"]]


def parse_cycle_specs(values: Iterable[str]) -> tuple[CycleSpec, ...]:
    """Parse CLI cycle specs formatted as ``cycle:suffix``."""

    specs: list[CycleSpec] = []
    for value in values:
        if ":" not in value:
            raise ValueError(f"Cycle spec must look like '2017-2018:J': {value}")
        cycle, suffix = value.split(":", maxsplit=1)
        specs.append(CycleSpec(cycle.strip(), suffix.strip().upper()))
    return tuple(specs)


def _respondent_id(row: pd.Series) -> str:
    return f"NHANES_{row['cycle']}_{int(row['SEQN'])}"


def _stratum_id(row: pd.Series) -> str:
    parts = [
        str(row["age_group"]),
        str(int(row["sex"])),
        str(int(row["race_ethnicity"])),
        str(row["bmi_group"]),
    ]
    return "NHANES_STRATUM_" + "_".join(parts)


def _first_available(frame: pd.DataFrame, columns: Sequence[str]) -> pd.Series:
    for column in columns:
        if column in frame.columns:
            return frame[column]
    return pd.Series(pd.NA, index=frame.index, dtype="Float64")


def _mean_available(frame: pd.DataFrame, columns: Sequence[str]) -> pd.Series:
    available = [column for column in columns if column in frame.columns]
    if not available:
        return pd.Series(pd.NA, index=frame.index, dtype="Float64")
    return frame.loc[:, available].mean(axis=1, skipna=True)


def _validate_unique_seqn(frame: pd.DataFrame, *, table_name: str) -> None:
    if "SEQN" not in frame.columns:
        raise ValueError(f"Table {table_name} is missing required SEQN column")
    duplicate_rows = frame["SEQN"].dropna().duplicated(keep=False)
    if duplicate_rows.any():
        duplicates = sorted(
            {
                int(value)
                for value in frame.loc[duplicate_rows, "SEQN"].tolist()
                if pd.notna(value)
            }
        )
        raise ValueError(
            f"Table {table_name} contains duplicate SEQN rows and cannot be merged "
            f"safely: {duplicates[:5]}"
        )


def _derive_current_smoking(frame: pd.DataFrame) -> pd.Series:
    if "SMQ020" not in frame.columns:
        return pd.Series(pd.NA, index=frame.index, dtype="Float64")

    smoking = pd.Series(pd.NA, index=frame.index, dtype="Float64")
    smoking = smoking.mask(frame["SMQ020"] == 2, 0)
    if "SMQ040" in frame.columns:
        smoking = smoking.mask(frame["SMQ040"].isin([1, 2]), 1)
        smoking = smoking.mask(frame["SMQ040"] == 3, 0)
    return smoking


def _derive_exercise_minutes(frame: pd.DataFrame) -> pd.Series:
    weekly_minutes = pd.Series(0.0, index=frame.index, dtype="Float64")
    any_contribution = pd.Series(False, index=frame.index, dtype="boolean")

    for gate_column, day_column, minute_column in ACTIVITY_WEEKLY_MINUTE_SPECS:
        if day_column not in frame.columns or minute_column not in frame.columns:
            continue

        days = pd.to_numeric(frame[day_column], errors="coerce")
        minutes = pd.to_numeric(frame[minute_column], errors="coerce")
        contribution = days * minutes

        if gate_column in frame.columns:
            gate = frame[gate_column]
            contribution = contribution.where(gate == 1, 0.0)

        valid = contribution.notna()
        weekly_minutes = weekly_minutes.add(contribution.fillna(0.0), fill_value=0.0)
        any_contribution = any_contribution | valid.astype("boolean")

    if any_contribution.any():
        return weekly_minutes.where(any_contribution, pd.NA).astype("Float64")

    minute_columns = [
        column
        for column in ("PAD615", "PAD630", "PAD645", "PAD660", "PAD675")
        if column in frame.columns
    ]
    if not minute_columns:
        return pd.Series(pd.NA, index=frame.index, dtype="Float64")
    return frame.loc[:, minute_columns].sum(axis=1, min_count=1).astype("Float64")


def _derive_stress_score(frame: pd.DataFrame) -> pd.Series:
    dpq_columns = [column for column in frame.columns if column.startswith("DPQ0")]
    if not dpq_columns:
        return pd.Series(pd.NA, index=frame.index, dtype="Float64")
    values = frame.loc[:, dpq_columns].where(lambda data: data <= 3)
    return values.sum(axis=1, min_count=1)


def _default_output_path() -> Path:
    sociln = ROOT.parent / "socilN" / "data"
    if sociln.exists():
        return sociln / "nhanes_repeated_cross_sectional.csv"
    return (
        ROOT
        / ".cache"
        / "nhanespy"
        / "examples"
        / "nhanes_repeated_cross_sectional.csv"
    )


def main() -> None:
    """Run the repeated cross-sectional export from the command line."""

    parser = argparse.ArgumentParser(
        description=(
            "Build a socilN-compatible repeated cross-sectional NHANES CSV."
        )
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=_default_output_path(),
        help="CSV path for the direct repeated cross-sectional export.",
    )
    parser.add_argument(
        "--pseudo-output",
        type=Path,
        default=None,
        help="Optional CSV path for matched-stratum pseudo-longitudinal tracks.",
    )
    parser.add_argument(
        "--cycle",
        action="append",
        default=None,
        help=(
            "Cycle spec formatted as cycle:suffix, e.g. 2017-2018:J. "
            "May be provided multiple times."
        ),
    )
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--timeout", type=float, default=60)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument(
        "--required-only",
        action="store_true",
        help="Skip optional BPX/GHB/SMQ/PAQ/SLQ/DPQ tables.",
    )
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--min-rows-per-stratum", type=int, default=20)
    parser.add_argument("--min-cycles-per-stratum", type=int, default=2)
    args = parser.parse_args()

    cycles = parse_cycle_specs(args.cycle) if args.cycle else DEFAULT_CYCLES
    output = build_repeated_cross_sectional(
        cycles=cycles,
        cache_dir=args.cache_dir,
        include_optional=not args.required_only,
        timeout=args.timeout,
        retries=args.retries,
    )
    if args.max_rows is not None:
        output = output.head(args.max_rows)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)
    print(f"Wrote {len(output):,} rows to {args.output}")
    print("Reminder: this is repeated cross-sectional, not true longitudinal.")

    if args.pseudo_output is not None:
        pseudo = build_pseudo_longitudinal_cohorts(
            output,
            min_rows_per_stratum=args.min_rows_per_stratum,
            min_cycles_per_stratum=args.min_cycles_per_stratum,
        )
        args.pseudo_output.parent.mkdir(parents=True, exist_ok=True)
        pseudo.to_csv(args.pseudo_output, index=False)
        print(f"Wrote {len(pseudo):,} pseudo-longitudinal rows to {args.pseudo_output}")


if __name__ == "__main__":
    main()
