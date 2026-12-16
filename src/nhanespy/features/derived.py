"""Derived feature recipes for common NHANES measurements.

The helpers in this module append interpretable participant-level summaries
from repeated NHANES measurements. Existing ``add_*`` helpers return DataFrame
copies with raw source columns preserved. Phase 6 adds experimental
source-aware ``derive_*`` wrappers that require explicit source-variable
mappings and return an audit report alongside the derived DataFrame.

R ``nhanesA`` does not provide a direct derived-feature engine. Its
``nhanesTableVars``, ``nhanesCodebook``, and ``nhanesTranslate`` workflows are
the reference for finding and documenting source variables. NHANESPy adapts
that evidence into explicit mapping records and derivation reports instead of
silently harmonizing source variables across cycles.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import pandas as pd

from nhanespy.mapping import SourceVariableMapping

DERIVED_FEATURE_REPORT_COLUMNS = [
    "feature",
    "helper",
    "status",
    "output_columns",
    "required_variables",
    "available_variables",
    "missing_variables",
    "fallback_variables",
    "used_variables",
    "used_fallback_variables",
    "mapping_statuses",
    "mapping_kinds",
    "source_tables",
    "caveats",
    "preserves_sources",
    "message",
]


@dataclass(frozen=True, slots=True)
class DerivedFeatureSpec:
    """Describe one source-aware derived-feature rule.

    Parameters
    ----------
    name
        Stable feature or feature-family name.
    output_columns
        Derived columns produced by this rule.
    required_variables
        Preferred raw source variables required to compute the feature.
    source_mappings
        Explicit :class:`nhanespy.mapping.SourceVariableMapping` records that
        justify the source variables. At least one mapping is required so
        cross-cycle derivation is auditable.
    fallback_variables
        Alternative raw variables that may be used when preferred variables are
        unavailable.
    helper
        Helper function name used in reports.
    caveats
        NHANES-specific caveats, such as special missing codes or unit
        conversion requirements.
    preserve_sources
        Whether the helper preserves raw component variables. Current helpers
        return DataFrame copies and keep source columns by default.

    Notes
    -----
    These records are experimental in Phase 6. They do not promise universal
    NHANES harmonization; they make one derivation decision explicit.
    """

    name: str
    output_columns: tuple[str, ...]
    required_variables: tuple[str, ...]
    source_mappings: tuple[SourceVariableMapping, ...]
    fallback_variables: tuple[str, ...] = field(default_factory=tuple)
    helper: str | None = None
    caveats: tuple[str, ...] = field(default_factory=tuple)
    preserve_sources: bool = True

    def __post_init__(self) -> None:
        """Normalize feature names, source variables, and mapping records."""

        name = str(self.name).strip()
        if not name:
            raise ValueError("Derived feature name is required")
        output_columns = _normalize_text_tuple(self.output_columns, uppercase=False)
        if not output_columns:
            raise ValueError("At least one output column is required")
        required_variables = _normalize_text_tuple(
            self.required_variables,
            uppercase=True,
        )
        if not required_variables:
            raise ValueError("At least one required source variable is required")
        source_mappings = tuple(self.source_mappings)
        if not source_mappings:
            raise ValueError("At least one source variable mapping is required")
        for mapping in source_mappings:
            if not isinstance(mapping, SourceVariableMapping):
                raise TypeError(
                    "source_mappings must contain SourceVariableMapping records"
                )

        object.__setattr__(self, "name", name)
        object.__setattr__(self, "output_columns", output_columns)
        object.__setattr__(self, "required_variables", required_variables)
        object.__setattr__(self, "source_mappings", source_mappings)
        object.__setattr__(
            self,
            "fallback_variables",
            _normalize_text_tuple(self.fallback_variables, uppercase=True),
        )
        object.__setattr__(
            self,
            "caveats",
            _normalize_text_tuple(self.caveats, uppercase=False),
        )


@dataclass(frozen=True, slots=True)
class DerivedFeatureResult:
    """Return data and an audit report from a source-aware derivation.

    Parameters
    ----------
    data
        DataFrame copy containing raw source variables and any derived output
        columns that could be computed.
    report
        One or more audit rows with feature status, missing/fallback source
        variables, mapping evidence summaries, and caveats.
    """

    data: pd.DataFrame
    report: pd.DataFrame


def mean_measurement(
    frame: pd.DataFrame,
    columns: Sequence[str],
    *,
    min_count: int = 1,
) -> pd.Series:
    """Return a row-wise mean across repeated numeric measurement columns.

    Parameters
    ----------
    frame
        Source DataFrame.
    columns
        Measurement columns to average.
    min_count
        Minimum nonmissing measurements required to return a mean.

    Returns
    -------
    pandas.Series
        Row-wise numeric mean, with missing values when ``min_count`` is not
        met.
    """

    missing = [column for column in columns if column not in frame.columns]
    if missing:
        joined = ", ".join(missing)
        raise KeyError(f"Missing measurement columns: {joined}")
    values = frame.loc[:, list(columns)].apply(pd.to_numeric, errors="coerce")
    return values.mean(axis=1, skipna=True).where(values.count(axis=1).ge(min_count))


def derive_row_mean_feature(
    frame: pd.DataFrame,
    *,
    output_name: str,
    columns: Sequence[str],
    mappings: Sequence[SourceVariableMapping],
    fallback_columns: Sequence[str] = (),
    min_count: int = 1,
    helper_name: str = "derive_row_mean_feature",
    caveats: Sequence[str] = (),
    errors: Literal["ignore", "raise"] = "ignore",
) -> DerivedFeatureResult:
    """Derive one row-wise mean feature with mapping-aware diagnostics.

    Parameters
    ----------
    frame
        Source DataFrame.
    output_name
        Derived output column name.
    columns
        Preferred measurement columns to average.
    mappings
        Source-variable mapping records supporting the derivation.
    fallback_columns
        Alternative measurement columns to use when all preferred columns are
        missing from ``frame``.
    min_count
        Minimum nonmissing measurements required to return a mean.
    helper_name
        Helper name recorded in the audit report.
    caveats
        Caveats recorded with the derivation report.
    errors
        ``"ignore"`` returns unchanged data plus a skipped report row when
        sources are missing. ``"raise"`` raises ``KeyError`` for missing
        preferred and fallback sources.

    Returns
    -------
    DerivedFeatureResult
        DataFrame copy and one-row derivation report.

    Notes
    -----
    The raw component variables are preserved. Fallback columns are used only
    when every preferred source is unavailable and all fallback sources are
    present.
    """

    if errors not in {"ignore", "raise"}:
        raise ValueError("errors must be 'ignore' or 'raise'")

    preferred = _normalize_text_tuple(columns, uppercase=True)
    fallback = _normalize_text_tuple(fallback_columns, uppercase=True)
    spec = DerivedFeatureSpec(
        name=output_name,
        output_columns=(output_name,),
        required_variables=preferred,
        source_mappings=tuple(mappings),
        fallback_variables=fallback,
        helper=helper_name,
        caveats=tuple(caveats),
    )
    result = frame.copy()
    available, missing = _available_missing(result, preferred)
    used_variables = preferred
    used_fallbacks: tuple[str, ...] = ()
    status = "derived"
    message: str | None = None

    if missing:
        fallback_available, fallback_missing = _available_missing(result, fallback)
        if fallback and not fallback_missing:
            used_variables = fallback_available
            used_fallbacks = fallback_available
            status = "derived_with_fallback"
            message = "Preferred source variables missing; fallback variables used."
        else:
            message = "Missing source variables: " + ", ".join(missing)
            if fallback:
                message += "; missing fallback variables: " + ", ".join(
                    fallback_missing
                )
            if errors == "raise":
                raise KeyError(message)
            report = _derived_feature_report(
                spec,
                status="skipped_missing_sources",
                available_variables=available,
                missing_variables=missing,
                used_variables=(),
                used_fallback_variables=(),
                message=message,
            )
            return DerivedFeatureResult(result, report)

    result[output_name] = mean_measurement(result, used_variables, min_count=min_count)
    if result[output_name].isna().all():
        status = "derived_all_missing_output"
        message = "Derived output is entirely missing after applying min_count."

    return DerivedFeatureResult(
        result,
        _derived_feature_report(
            spec,
            status=status,
            available_variables=tuple(
                column for column in spec.required_variables if column in frame.columns
            ),
            missing_variables=missing,
            used_variables=used_variables,
            used_fallback_variables=used_fallbacks,
            message=message,
        ),
    )


def add_oscillometric_blood_pressure_averages(
    frame: pd.DataFrame,
    *,
    systolic_name: str = "BPXOSY_AVG",
    diastolic_name: str = "BPXODI_AVG",
    pulse_name: str = "BPXOPLS_AVG",
    min_count: int = 1,
) -> pd.DataFrame:
    """Add mean oscillometric blood-pressure and pulse features.

    NHANES pre-pandemic ``P_BPXO`` stores up to three oscillometric systolic,
    diastolic, and pulse readings per participant. This helper keeps the source
    readings unchanged and appends row-wise means for participant-level modeling.
    It reads only the oscillometric columns, so rows measured by auscultation
    get missing values; use :func:`add_blood_pressure_averages` for those.

    Returns
    -------
    pandas.DataFrame
        Copy of ``frame`` with appended average columns.
    """

    result = frame.copy()
    result[systolic_name] = mean_measurement(
        result,
        ("BPXOSY1", "BPXOSY2", "BPXOSY3"),
        min_count=min_count,
    )
    result[diastolic_name] = mean_measurement(
        result,
        ("BPXODI1", "BPXODI2", "BPXODI3"),
        min_count=min_count,
    )
    result[pulse_name] = mean_measurement(
        result,
        ("BPXOPLS1", "BPXOPLS2", "BPXOPLS3"),
        min_count=min_count,
    )
    return result


def derive_oscillometric_blood_pressure_averages(
    frame: pd.DataFrame,
    *,
    mappings: Sequence[SourceVariableMapping],
    systolic_name: str = "BPXOSY_AVG",
    diastolic_name: str = "BPXODI_AVG",
    pulse_name: str = "BPXOPLS_AVG",
    systolic_columns: Sequence[str] = ("BPXOSY1", "BPXOSY2", "BPXOSY3"),
    diastolic_columns: Sequence[str] = ("BPXODI1", "BPXODI2", "BPXODI3"),
    pulse_columns: Sequence[str] = ("BPXOPLS1", "BPXOPLS2", "BPXOPLS3"),
    systolic_fallback_columns: Sequence[str] = (
        "BPXSY1",
        "BPXSY2",
        "BPXSY3",
        "BPXSY4",
    ),
    diastolic_fallback_columns: Sequence[str] = (
        "BPXDI1",
        "BPXDI2",
        "BPXDI3",
        "BPXDI4",
    ),
    pulse_fallback_columns: Sequence[str] = ("BPXPLS",),
    min_count: int = 1,
    errors: Literal["ignore", "raise"] = "ignore",
) -> DerivedFeatureResult:
    """Derive blood-pressure averages with source mapping diagnostics.

    Parameters
    ----------
    frame
        Source participant DataFrame.
    mappings
        Source-variable mapping records supporting the blood-pressure
        derivation.
    systolic_name, diastolic_name, pulse_name
        Output column names.
    systolic_columns, diastolic_columns, pulse_columns
        Preferred oscillometric measurement columns.
    systolic_fallback_columns, diastolic_fallback_columns, pulse_fallback_columns
        Alternative auscultatory or pulse columns used for rows without
        usable preferred readings. The fourth readings (``BPXSY4``,
        ``BPXDI4``) may be absent from ``frame``; the others are needed for
        the fallback. The pulse fallback is ``BPXPLS`` (60-second pulse
        rate); ``BPXPULS`` is a regular/irregular code and is not a pulse
        rate.
    min_count
        Minimum number of valid readings required per output.
    errors
        ``"ignore"`` reports an output whose preferred and fallback columns
        are both missing as skipped and does not add it. ``"raise"`` raises
        ``KeyError`` instead.

    Returns
    -------
    DerivedFeatureResult
        DataFrame copy with derived columns when possible and a report row per
        output. ``used_fallback_variables`` is set when at least one row of
        that output came from the fallback columns, and ``message`` counts
        those rows.

    Notes
    -----
    The helper preserves raw readings. The column set is chosen per row, and
    all three outputs of a row come from that one set: the preferred columns,
    unless the row has no valid preferred systolic mean and either has a
    valid fallback one or has no preferred readings at all. Readings below 1
    (auscultatory diastolic readings can be recorded as 0) are treated as
    missing.

    The output columns do not say which device a row came from, and the two
    devices do not measure identically. Use
    :func:`add_blood_pressure_averages` to get a method column, or for a
    cross-cycle frame without mapping records.
    """

    if errors not in {"ignore", "raise"}:
        raise ValueError("errors must be 'ignore' or 'raise'")

    caveats = (
        "Blood-pressure protocols and source names can differ across cycles.",
        "Fallback columns require protocol review before pooling cycles.",
    )
    specs = [
        DerivedFeatureSpec(
            name=output_name,
            output_columns=(output_name,),
            required_variables=_normalize_text_tuple(columns, uppercase=True),
            source_mappings=tuple(mappings),
            fallback_variables=_normalize_text_tuple(fallback_columns, uppercase=True),
            helper="derive_oscillometric_blood_pressure_averages",
            caveats=caveats,
        )
        for output_name, columns, fallback_columns in (
            (systolic_name, systolic_columns, systolic_fallback_columns),
            (diastolic_name, diastolic_columns, diastolic_fallback_columns),
            (pulse_name, pulse_columns, pulse_fallback_columns),
        )
    ]

    preferred_means: list[pd.Series] = []
    fallback_means: list[pd.Series] = []
    for spec in specs:
        _, missing = _available_missing(frame, spec.required_variables)
        preferred_means.append(
            _valid_reading_mean(
                frame,
                () if missing else spec.required_variables,
                min_count=min_count,
            )
        )
        fallback_means.append(
            _valid_reading_mean(
                frame,
                () if _missing_fallback(frame, spec) else spec.fallback_variables,
                min_count=min_count,
            )
        )
    use_fallback = ~_use_preferred_device(preferred_means, fallback_means)

    result = frame.copy()
    reports: list[pd.DataFrame] = []
    for spec, preferred_mean, fallback_mean in zip(
        specs, preferred_means, fallback_means, strict=True
    ):
        available, missing = _available_missing(frame, spec.required_variables)
        missing_fallback = _missing_fallback(frame, spec)
        has_fallback = bool(spec.fallback_variables) and not missing_fallback
        used: tuple[str, ...] = ()
        used_fallbacks: tuple[str, ...] = ()
        status = "derived"
        message: str | None = None

        if missing and not has_fallback:
            status = "skipped_missing_sources"
            message = "Missing source variables: " + ", ".join(missing)
            if spec.fallback_variables:
                message += "; missing fallback variables: " + ", ".join(
                    missing_fallback
                )
            if errors == "raise":
                raise KeyError(message)
        else:
            output = preferred_mean.where(~use_fallback, fallback_mean)
            result[spec.name] = output
            fallback_rows = int((use_fallback & fallback_mean.notna()).sum())
            if not missing:
                used = spec.required_variables
            if missing or fallback_rows:
                used_fallbacks, _ = _available_missing(frame, spec.fallback_variables)
                used += used_fallbacks
                status = "derived_with_fallback"
                message = (
                    "Preferred source variables missing; fallback variables used."
                    if missing
                    else f"Fallback variables used for {fallback_rows} of "
                    f"{len(frame)} rows without usable preferred readings."
                )
            if output.isna().all():
                status = "derived_all_missing_output"
                message = "Derived output is entirely missing after applying min_count."

        reports.append(
            _derived_feature_report(
                spec,
                status=status,
                available_variables=available,
                missing_variables=missing,
                used_variables=used,
                used_fallback_variables=used_fallbacks,
                message=message,
            )
        )
    return DerivedFeatureResult(result, _concat_reports(reports))


# The fourth auscultatory reading is only taken when an earlier one was
# interrupted, so a frame without these columns can still use the fallback.
_OPTIONAL_FALLBACK_COLUMNS = frozenset({"BPXSY4", "BPXDI4"})


def _missing_fallback(
    frame: pd.DataFrame,
    spec: DerivedFeatureSpec,
) -> tuple[str, ...]:
    """Return the fallback columns whose absence rules out the fallback."""

    available, missing = _available_missing(frame, spec.fallback_variables)
    if not available:
        return missing
    return tuple(
        column for column in missing if column not in _OPTIONAL_FALLBACK_COLUMNS
    )


_AUSCULTATORY_BLOOD_PRESSURE_COLUMNS: dict[str, tuple[str, ...]] = {
    "systolic": ("BPXSY1", "BPXSY2", "BPXSY3", "BPXSY4"),
    "diastolic": ("BPXDI1", "BPXDI2", "BPXDI3", "BPXDI4"),
    "pulse": ("BPXPLS",),
}
_OSCILLOMETRIC_BLOOD_PRESSURE_COLUMNS: dict[str, tuple[str, ...]] = {
    "systolic": ("BPXOSY1", "BPXOSY2", "BPXOSY3"),
    "diastolic": ("BPXODI1", "BPXODI2", "BPXODI3"),
    "pulse": ("BPXOPLS1", "BPXOPLS2", "BPXOPLS3"),
}
# Readings below this value are not measurements: auscultatory diastolic
# readings can be recorded as 0. NHANESPy's reader returns 0.0, but frames
# loaded elsewhere (or with ``normalize_tiny_zeroes=False``) can hold about
# 5.4e-79 for that 0.
_MIN_VALID_BLOOD_PRESSURE_READING = 1.0


def add_blood_pressure_averages(
    frame: pd.DataFrame,
    *,
    prefer: Literal["oscillometric", "auscultatory"] = "oscillometric",
    systolic_name: str = "BP_SYSTOLIC_AVG",
    diastolic_name: str = "BP_DIASTOLIC_AVG",
    pulse_name: str = "BP_PULSE_AVG",
    method_name: str = "BP_METHOD",
    min_count: int = 1,
) -> pd.DataFrame:
    """Add one systolic, diastolic, and pulse average across BP devices.

    NHANES measured blood pressure by auscultation (mercury sphygmomanometer,
    ``BPX`` tables) through 2017-2018 and with an oscillometric device
    (Omron HEM-907XL, ``BPXO`` tables) from 2017-2018 on. After a
    cross-cycle build the same measurement is spread across two column sets.
    This helper averages whichever set each row has into one set of output
    columns and records the device used, so it needs no mapping records.

    Parameters
    ----------
    frame
        Participant DataFrame, for example ``result.data`` from
        :func:`nhanespy.dataset.build_cross_cycle_participant_table`. It must
        contain at least one systolic reading column of either device. Other
        reading columns may be absent and are treated as missing.
    prefer
        Device used when a row has valid systolic readings from both devices
        (or from neither, but other valid readings from both), which happens
        in 2017-2018 when ``BPX_J`` and ``BPXO_J`` are both loaded.
        ``"oscillometric"`` (default) matches 2017-March 2020 and later
        cycles; use ``"auscultatory"`` to match 1999-2016 instead.
    systolic_name, diastolic_name, pulse_name
        Output columns for the mean systolic BP (mm Hg), mean diastolic BP
        (mm Hg), and mean pulse (beats per minute).
    method_name
        Output column naming the device each row's averages came from:
        ``"oscillometric"``, ``"auscultatory"``, or missing when the row has
        no usable readings.
    min_count
        Minimum number of valid readings for each mean. A mean with fewer is
        missing and does not count when the device is chosen.

    Returns
    -------
    pandas.DataFrame
        Copy of ``frame`` with the four output columns appended. Raw
        readings are not changed.

    Raises
    ------
    KeyError
        If ``frame`` has no systolic reading column from either device.
    ValueError
        If ``prefer`` is not ``"oscillometric"`` or ``"auscultatory"``.

    Notes
    -----
    Source columns:

    * auscultatory: ``BPXSY1``-``BPXSY4``, ``BPXDI1``-``BPXDI4``, and
      ``BPXPLS`` (60-second palpated pulse). The fourth reading is only taken
      when an earlier one was interrupted or incomplete, and it is averaged
      like the others. ``BPXPULS`` is a regular/irregular code, not a rate,
      and is not used.
    * oscillometric: ``BPXOSY1``-``BPXOSY3``, ``BPXODI1``-``BPXODI3``, and
      ``BPXOPLS1``-``BPXOPLS3`` (device pulse).

    Each output is the mean of the valid readings of the chosen device. The
    device is chosen per row from its systolic readings, or from its
    diastolic and pulse readings when neither device has a usable systolic
    mean, so a row with only a pulse keeps it. All three outputs come from
    that one device; devices are never mixed within a row.
    CDC documents that auscultatory diastolic BP "can be zero". Readings
    below 1 (zero, or the ~5.4e-79 value that some readers and frames loaded
    elsewhere hold for zero) are treated as missing, following Health,
    United States ("Blood pressure readings of 0 mm Hg are not included in
    the estimates"). If every
    diastolic reading of a row is zero the diastolic average is missing,
    not 0. Oscillometric tables contain no zero readings.

    The two devices do not measure identically, and pooling them mixes
    protocols. In the NCHS 2017-2018 comparison study (Ostchega et al.,
    *Vital Health Stat* 2(187), 2021, https://doi.org/10.15620/cdc:104185)
    the auscultatory minus oscillometric mean difference in adults was
    1.5 mm Hg systolic and -1.3 mm Hg diastolic (Abstract, p. 1). The
    differences varied by subgroup and were largest for the extra-large
    adult cuff, and the Bland-Altman plots suggest proportional bias for
    diastolic BP (Discussion, p. 11). The report does not give a conversion
    between devices. This helper applies no correction; keep ``method_name``
    in models or stratify by it.

    Examples
    --------
    >>> frame = pd.DataFrame(
    ...     {
    ...         "BPXSY1": [120.0, None],
    ...         "BPXDI1": [0.0, None],
    ...         "BPXDI2": [80.0, None],
    ...         "BPXOSY1": [None, 130.0],
    ...         "BPXODI1": [None, 85.0],
    ...     }
    ... )
    >>> add_blood_pressure_averages(frame)[
    ...     ["BP_SYSTOLIC_AVG", "BP_DIASTOLIC_AVG", "BP_METHOD"]
    ... ]
       BP_SYSTOLIC_AVG  BP_DIASTOLIC_AVG      BP_METHOD
    0            120.0              80.0   auscultatory
    1            130.0              85.0  oscillometric
    """

    if prefer not in {"oscillometric", "auscultatory"}:
        raise ValueError("prefer must be 'oscillometric' or 'auscultatory'")
    devices = {
        "auscultatory": _AUSCULTATORY_BLOOD_PRESSURE_COLUMNS,
        "oscillometric": _OSCILLOMETRIC_BLOOD_PRESSURE_COLUMNS,
    }
    if not any(
        column in frame.columns
        for columns in devices.values()
        for column in columns["systolic"]
    ):
        raise KeyError(
            "No blood pressure systolic columns found; expected BPXSY1-4 "
            "(auscultatory) or BPXOSY1-3 (oscillometric)"
        )

    averages = {
        device: {
            measure: _valid_reading_mean(frame, columns, min_count=min_count)
            for measure, columns in measures.items()
        }
        for device, measures in devices.items()
    }
    other = "auscultatory" if prefer == "oscillometric" else "oscillometric"
    use_preferred = _use_preferred_device(
        list(averages[prefer].values()), list(averages[other].values())
    )
    has_average = {
        device: pd.concat(means, axis=1).notna().any(axis=1)
        for device, means in averages.items()
    }

    result = frame.copy()
    for measure, name in (
        ("systolic", systolic_name),
        ("diastolic", diastolic_name),
        ("pulse", pulse_name),
    ):
        result[name] = averages[prefer][measure].where(
            use_preferred, averages[other][measure]
        )
    method = pd.Series(pd.NA, index=frame.index, dtype="string")
    method[use_preferred & has_average[prefer]] = prefer
    method[~use_preferred & has_average[other]] = other
    result[method_name] = method
    return result


def _use_preferred_device(
    preferred: Sequence[pd.Series],
    other: Sequence[pd.Series],
) -> pd.Series:
    """Return which rows take their averages from the preferred device.

    Both arguments hold a device's systolic, diastolic, and pulse means, in
    that order. Systolic means decide first; rows without one from either
    device use the preferred device if it has a diastolic or pulse mean.
    """

    preferred_systolic, preferred_diastolic, preferred_pulse = (
        means.notna() for means in preferred
    )
    return preferred_systolic | (
        other[0].isna() & (preferred_diastolic | preferred_pulse)
    )


def _valid_reading_mean(
    frame: pd.DataFrame,
    columns: Sequence[str],
    *,
    min_count: int,
) -> pd.Series:
    present = [column for column in columns if column in frame.columns]
    values = frame.loc[:, present].apply(pd.to_numeric, errors="coerce")
    values = values.where(values >= _MIN_VALID_BLOOD_PRESSURE_READING)
    return values.mean(axis=1, skipna=True).where(values.count(axis=1).ge(min_count))


def add_pure_tone_average_features(
    frame: pd.DataFrame,
    *,
    right_columns: Sequence[str] = ("AUXU500R", "AUXU1K1R", "AUXU2KR", "AUXU4KR"),
    left_columns: Sequence[str] = ("AUXU500L", "AUXU1K1L", "AUXU2KL", "AUXU4KL"),
    right_name: str = "HEARING_PTA_RIGHT",
    left_name: str = "HEARING_PTA_LEFT",
    better_ear_name: str = "HEARING_PTA_BETTER_EAR",
    worse_ear_name: str = "HEARING_PTA_WORSE_EAR",
    missing_codes: Sequence[float] = (666, 888),
    min_count: int = 3,
) -> pd.DataFrame:
    """Add pure-tone average hearing threshold features.

    Higher values indicate higher hearing thresholds. NHANES audiometry uses
    ``666`` for no response and ``888`` for could-not-obtain threshold values;
    those codes are treated as missing before averaging.

    Returns
    -------
    pandas.DataFrame
        Copy of ``frame`` with right, left, better-ear, and worse-ear PTA
        summary columns.
    """

    result = frame.copy()
    right_values = _numeric_measurements_without_codes(
        result, right_columns, missing_codes=missing_codes
    )
    left_values = _numeric_measurements_without_codes(
        result, left_columns, missing_codes=missing_codes
    )
    result[right_name] = right_values.mean(axis=1, skipna=True).where(
        right_values.count(axis=1).ge(min_count)
    )
    result[left_name] = left_values.mean(axis=1, skipna=True).where(
        left_values.count(axis=1).ge(min_count)
    )
    ear_values = result.loc[:, [right_name, left_name]]
    result[better_ear_name] = ear_values.min(axis=1, skipna=True).where(
        ear_values.count(axis=1).ge(1)
    )
    result[worse_ear_name] = ear_values.max(axis=1, skipna=True).where(
        ear_values.count(axis=1).ge(1)
    )
    return result


def derive_pure_tone_average_features(
    frame: pd.DataFrame,
    *,
    mappings: Sequence[SourceVariableMapping],
    right_columns: Sequence[str] = ("AUXU500R", "AUXU1K1R", "AUXU2KR", "AUXU4KR"),
    left_columns: Sequence[str] = ("AUXU500L", "AUXU1K1L", "AUXU2KL", "AUXU4KL"),
    right_name: str = "HEARING_PTA_RIGHT",
    left_name: str = "HEARING_PTA_LEFT",
    better_ear_name: str = "HEARING_PTA_BETTER_EAR",
    worse_ear_name: str = "HEARING_PTA_WORSE_EAR",
    missing_codes: Sequence[float] = (666, 888),
    min_count: int = 3,
    errors: Literal["ignore", "raise"] = "ignore",
) -> DerivedFeatureResult:
    """Derive pure-tone average hearing features with an audit report.

    Parameters mirror :func:`add_pure_tone_average_features`, with required
    ``mappings`` added for cross-cycle source evidence.

    Returns
    -------
    DerivedFeatureResult
        DataFrame copy and one-row derivation report.
    """

    required = (
        *_normalize_text_tuple(right_columns, uppercase=True),
        *_normalize_text_tuple(left_columns, uppercase=True),
    )
    spec = DerivedFeatureSpec(
        name="pure_tone_average_features",
        output_columns=(right_name, left_name, better_ear_name, worse_ear_name),
        required_variables=required,
        source_mappings=tuple(mappings),
        helper="derive_pure_tone_average_features",
        caveats=(
            "NHANES audiometry no-response and could-not-obtain codes are "
            "treated as missing before averaging.",
        ),
    )
    available, missing = _available_missing(frame, spec.required_variables)
    result = frame.copy()
    if missing:
        message = "Missing source variables: " + ", ".join(missing)
        if errors == "raise":
            raise KeyError(message)
        return DerivedFeatureResult(
            result,
            _derived_feature_report(
                spec,
                status="skipped_missing_sources",
                available_variables=available,
                missing_variables=missing,
                used_variables=(),
                used_fallback_variables=(),
                message=message,
            ),
        )

    result = add_pure_tone_average_features(
        result,
        right_columns=right_columns,
        left_columns=left_columns,
        right_name=right_name,
        left_name=left_name,
        better_ear_name=better_ear_name,
        worse_ear_name=worse_ear_name,
        missing_codes=missing_codes,
        min_count=min_count,
    )
    status = _status_for_outputs(result, spec.output_columns)
    message = (
        "Derived outputs are entirely missing after applying min_count."
        if status == "derived_all_missing_output"
        else None
    )
    return DerivedFeatureResult(
        result,
        _derived_feature_report(
            spec,
            status=status,
            available_variables=available,
            missing_variables=missing,
            used_variables=spec.required_variables,
            used_fallback_variables=(),
            message=message,
        ),
    )


def add_dentition_count_features(
    frame: pd.DataFrame,
    *,
    tooth_count_columns: Sequence[str] | None = None,
    natural_teeth_name: str = "DENTITION_NATURAL_TEETH_COUNT",
    missing_teeth_name: str = "DENTITION_MISSING_TEETH_COUNT",
    implant_name: str = "DENTITION_IMPLANT_COUNT",
    root_fragment_name: str = "DENTITION_ROOT_FRAGMENT_COUNT",
    natural_tooth_codes: Sequence[float] = (1, 2),
    missing_tooth_codes: Sequence[float] = (4,),
    implant_codes: Sequence[float] = (3,),
    root_fragment_codes: Sequence[float] = (5,),
    cannot_assess_codes: Sequence[float] = (9,),
    min_assessed_teeth: int = 1,
) -> pd.DataFrame:
    """Add dentition count features from NHANES tooth-count variables.

    Tooth-count code ``1`` indicates a primary tooth and ``2`` indicates a
    permanent tooth. Code ``4`` indicates tooth not present, ``3`` indicates an
    implant, ``5`` indicates a permanent root fragment, and ``9`` indicates
    could not assess.

    Returns
    -------
    pandas.DataFrame
        Copy of ``frame`` with natural-tooth, missing-tooth, implant, and root
        fragment count columns.
    """

    result = frame.copy()
    columns = tuple(tooth_count_columns or _default_tooth_count_columns())
    missing = [column for column in columns if column not in result.columns]
    if missing:
        joined = ", ".join(missing)
        raise KeyError(f"Missing tooth count columns: {joined}")
    values = result.loc[:, list(columns)].apply(pd.to_numeric, errors="coerce")
    assessed = values.notna() & ~values.isin(cannot_assess_codes)
    has_minimum = assessed.sum(axis=1).ge(min_assessed_teeth)
    result[natural_teeth_name] = values.isin(natural_tooth_codes).sum(axis=1).where(
        has_minimum
    )
    result[missing_teeth_name] = values.isin(missing_tooth_codes).sum(axis=1).where(
        has_minimum
    )
    result[implant_name] = values.isin(implant_codes).sum(axis=1).where(has_minimum)
    result[root_fragment_name] = values.isin(root_fragment_codes).sum(axis=1).where(
        has_minimum
    )
    return result


def derive_dentition_count_features(
    frame: pd.DataFrame,
    *,
    mappings: Sequence[SourceVariableMapping],
    tooth_count_columns: Sequence[str] | None = None,
    natural_teeth_name: str = "DENTITION_NATURAL_TEETH_COUNT",
    missing_teeth_name: str = "DENTITION_MISSING_TEETH_COUNT",
    implant_name: str = "DENTITION_IMPLANT_COUNT",
    root_fragment_name: str = "DENTITION_ROOT_FRAGMENT_COUNT",
    natural_tooth_codes: Sequence[float] = (1, 2),
    missing_tooth_codes: Sequence[float] = (4,),
    implant_codes: Sequence[float] = (3,),
    root_fragment_codes: Sequence[float] = (5,),
    cannot_assess_codes: Sequence[float] = (9,),
    min_assessed_teeth: int = 1,
    errors: Literal["ignore", "raise"] = "ignore",
) -> DerivedFeatureResult:
    """Derive dentition count features with source mapping diagnostics.

    Parameters mirror :func:`add_dentition_count_features`, with required
    ``mappings`` added for cross-cycle source evidence.

    Returns
    -------
    DerivedFeatureResult
        DataFrame copy and one-row derivation report.
    """

    columns = tuple(tooth_count_columns or _default_tooth_count_columns())
    spec = DerivedFeatureSpec(
        name="dentition_count_features",
        output_columns=(
            natural_teeth_name,
            missing_teeth_name,
            implant_name,
            root_fragment_name,
        ),
        required_variables=columns,
        source_mappings=tuple(mappings),
        helper="derive_dentition_count_features",
        caveats=(
            "Dentition count codes summarize tooth status and preserve raw "
            "tooth-count variables.",
        ),
    )
    available, missing = _available_missing(frame, spec.required_variables)
    result = frame.copy()
    if missing:
        message = "Missing source variables: " + ", ".join(missing)
        if errors == "raise":
            raise KeyError(message)
        return DerivedFeatureResult(
            result,
            _derived_feature_report(
                spec,
                status="skipped_missing_sources",
                available_variables=available,
                missing_variables=missing,
                used_variables=(),
                used_fallback_variables=(),
                message=message,
            ),
        )

    result = add_dentition_count_features(
        result,
        tooth_count_columns=columns,
        natural_teeth_name=natural_teeth_name,
        missing_teeth_name=missing_teeth_name,
        implant_name=implant_name,
        root_fragment_name=root_fragment_name,
        natural_tooth_codes=natural_tooth_codes,
        missing_tooth_codes=missing_tooth_codes,
        implant_codes=implant_codes,
        root_fragment_codes=root_fragment_codes,
        cannot_assess_codes=cannot_assess_codes,
        min_assessed_teeth=min_assessed_teeth,
    )
    status = _status_for_outputs(result, spec.output_columns)
    message = (
        "Derived outputs are entirely missing after applying source rules."
        if status == "derived_all_missing_output"
        else None
    )
    return DerivedFeatureResult(
        result,
        _derived_feature_report(
            spec,
            status=status,
            available_variables=available,
            missing_variables=missing,
            used_variables=spec.required_variables,
            used_fallback_variables=(),
            message=message,
        ),
    )


def _numeric_measurements_without_codes(
    frame: pd.DataFrame,
    columns: Sequence[str],
    *,
    missing_codes: Sequence[float],
) -> pd.DataFrame:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        joined = ", ".join(missing)
        raise KeyError(f"Missing measurement columns: {joined}")
    values = frame.loc[:, list(columns)].apply(pd.to_numeric, errors="coerce")
    return values.mask(values.isin(missing_codes))


def _default_tooth_count_columns() -> tuple[str, ...]:
    return tuple(f"OHX{tooth:02d}TC" for tooth in range(1, 33))


def _derived_feature_report(
    spec: DerivedFeatureSpec,
    *,
    status: str,
    available_variables: tuple[str, ...],
    missing_variables: tuple[str, ...],
    used_variables: tuple[str, ...],
    used_fallback_variables: tuple[str, ...],
    message: str | None,
) -> pd.DataFrame:
    row = {
        "feature": spec.name,
        "helper": spec.helper,
        "status": status,
        "output_columns": _join_values(spec.output_columns),
        "required_variables": _join_values(spec.required_variables),
        "available_variables": _join_values(available_variables),
        "missing_variables": _join_values(missing_variables),
        "fallback_variables": _join_values(spec.fallback_variables),
        "used_variables": _join_values(used_variables),
        "used_fallback_variables": _join_values(used_fallback_variables),
        "mapping_statuses": _join_values(
            tuple(mapping.status.value for mapping in spec.source_mappings)
        ),
        "mapping_kinds": _join_values(
            tuple(mapping.kind.value for mapping in spec.source_mappings)
        ),
        "source_tables": _join_values(
            tuple(
                mapping.source_table
                for mapping in spec.source_mappings
                if mapping.source_table
            )
        ),
        "caveats": _join_values(spec.caveats),
        "preserves_sources": spec.preserve_sources,
        "message": message,
    }
    return pd.DataFrame([row], columns=DERIVED_FEATURE_REPORT_COLUMNS)


def _concat_reports(reports: Sequence[pd.DataFrame]) -> pd.DataFrame:
    if not reports:
        return pd.DataFrame(columns=DERIVED_FEATURE_REPORT_COLUMNS)
    return pd.concat(reports, ignore_index=True)


def _available_missing(
    frame: pd.DataFrame,
    columns: Sequence[str],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    available = tuple(column for column in columns if column in frame.columns)
    missing = tuple(column for column in columns if column not in frame.columns)
    return available, missing


def _status_for_outputs(frame: pd.DataFrame, output_columns: Sequence[str]) -> str:
    if all(frame[column].isna().all() for column in output_columns):
        return "derived_all_missing_output"
    return "derived"


def _normalize_text_tuple(
    values: Sequence[str],
    *,
    uppercase: bool,
) -> tuple[str, ...]:
    output: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = str(value).strip()
        if not text:
            continue
        if uppercase:
            text = text.upper()
        key = text.casefold()
        if key in seen:
            continue
        seen.add(key)
        output.append(text)
    return tuple(output)


def _join_values(values: Sequence[str]) -> str | None:
    if not values:
        return None
    return "; ".join(values)


__all__ = [
    "DerivedFeatureResult",
    "DerivedFeatureSpec",
    "add_blood_pressure_averages",
    "add_dentition_count_features",
    "add_oscillometric_blood_pressure_averages",
    "add_pure_tone_average_features",
    "derive_dentition_count_features",
    "derive_oscillometric_blood_pressure_averages",
    "derive_pure_tone_average_features",
    "derive_row_mean_feature",
    "mean_measurement",
]
