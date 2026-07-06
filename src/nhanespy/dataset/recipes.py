"""Recipe-driven repeated cross-sectional dataset exports.

This experimental Phase 6 module composes cycle helpers, explicit source
mappings, the safe cross-cycle participant builder, and source-aware derived
feature helpers. Recipes are intended to make repeated cross-sectional builds
auditable: users can inspect which cycles, source families, variables, derived
features, caveats, and output columns define a dataset before loading data.

R ``nhanesA`` workflows often move from ``nhanesTables``/``nhanesSearch`` to
``nhanes`` calls and manual merges. NHANESPy keeps that discovery evidence
visible through mapping records and recipe inspection tables while adding
Python diagnostics, provenance, and workflow fingerprints.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import pandas as pd

from nhanespy.cycles import NHANESCycle, normalize_cycle
from nhanespy.features import (
    DerivedFeatureResult,
    derive_dentition_count_features,
    derive_oscillometric_blood_pressure_averages,
    derive_pure_tone_average_features,
    derive_row_mean_feature,
)
from nhanespy.mapping import (
    MappingEvidence,
    MappingKind,
    MappingRecord,
    MappingStatus,
    SourceTableMapping,
    SourceVariableMapping,
    mapping_records_to_dataframe,
    validate_mapping_records,
)
from nhanespy.workflow import build_run_manifest, stable_fingerprint

from .cross_cycle import TableLoader, build_cross_cycle_participant_table
from .participant import JOIN_KEY

RecipeDerivedKind = Literal[
    "row_mean",
    "oscillometric_blood_pressure",
    "pure_tone_average",
    "dentition_count",
]
RECIPE_SERIALIZATION_SCHEMA_VERSION = "nhanespy.recipe.v0"
RECIPE_EXPORT_SCHEMA_VERSION = "nhanespy.recipe_export.v0"


@dataclass(frozen=True, slots=True)
class RecipeSource:
    """Declare one source table family used by a cross-sectional recipe.

    Parameters
    ----------
    source_family
        Cycle-neutral NHANES table family, such as ``"DEMO"`` or ``"BMX"``.
    status, kind
        Mapping status and kind used when expanding this source over recipe
        cycles.
    evidence
        Optional R-like discovery evidence from manifest/search/table-variable
        or summary APIs.
    reason, caveats
        Human-readable source decision notes.
    required
        Whether the source should be treated as required by downstream review.
    """

    source_family: str
    status: MappingStatus | str = MappingStatus.AVAILABLE
    kind: MappingKind | str = MappingKind.DIRECT
    evidence: MappingEvidence = field(default_factory=MappingEvidence)
    reason: str | None = None
    caveats: tuple[str, ...] = field(default_factory=tuple)
    required: bool = True

    def __post_init__(self) -> None:
        """Normalize source family, status, kind, and caveats."""

        family = str(self.source_family).strip()
        if not family:
            raise ValueError("RecipeSource.source_family is required")
        object.__setattr__(self, "source_family", family)
        object.__setattr__(self, "status", _coerce_status(self.status))
        object.__setattr__(self, "kind", _coerce_kind(self.kind))
        object.__setattr__(
            self,
            "caveats",
            _normalize_text_tuple(self.caveats, uppercase=False),
        )

    def to_mappings(
        self,
        cycles: Sequence[NHANESCycle],
    ) -> tuple[SourceTableMapping, ...]:
        """Expand this source family to table mappings over ``cycles``."""

        return tuple(
            SourceTableMapping(
                source_family=self.source_family,
                cycle=cycle,
                status=self.status,
                kind=self.kind,
                evidence=self.evidence,
                reason=self.reason,
                caveats=self.caveats,
                required=self.required,
            )
            for cycle in cycles
        )


@dataclass(frozen=True, slots=True)
class RecipeVariable:
    """Declare one harmonized variable used by a recipe.

    Parameters
    ----------
    harmonized_variable
        Output field or conceptual variable name.
    source_family
        Cycle-neutral source table family that contains the source variable.
    source_variable, source_variables
        Primary source variable or full source-variable set. Use
        ``source_variables`` for derived features that need multiple raw
        columns.
    fallback_variables
        Alternative variables that require explicit review before pooling.
    status, kind, evidence, reason, caveats, required
        Mapping fields used when this variable is expanded over recipe cycles.
    """

    harmonized_variable: str
    source_family: str
    source_variable: str | None = None
    source_variables: tuple[str, ...] = field(default_factory=tuple)
    fallback_variables: tuple[str, ...] = field(default_factory=tuple)
    status: MappingStatus | str = MappingStatus.AVAILABLE
    kind: MappingKind | str = MappingKind.DIRECT
    evidence: MappingEvidence = field(default_factory=MappingEvidence)
    reason: str | None = None
    caveats: tuple[str, ...] = field(default_factory=tuple)
    required: bool = True

    def __post_init__(self) -> None:
        """Normalize variable recipe fields."""

        harmonized = str(self.harmonized_variable).strip()
        family = str(self.source_family).strip()
        if not harmonized:
            raise ValueError("RecipeVariable.harmonized_variable is required")
        if not family:
            raise ValueError("RecipeVariable.source_family is required")
        object.__setattr__(self, "harmonized_variable", harmonized)
        object.__setattr__(self, "source_family", family)
        if self.source_variable is not None:
            variable = str(self.source_variable).strip().upper()
            if not variable:
                raise ValueError("RecipeVariable.source_variable cannot be empty")
            object.__setattr__(self, "source_variable", variable)
        object.__setattr__(
            self,
            "source_variables",
            _normalize_text_tuple(self.source_variables, uppercase=True),
        )
        object.__setattr__(
            self,
            "fallback_variables",
            _normalize_text_tuple(self.fallback_variables, uppercase=True),
        )
        object.__setattr__(self, "status", _coerce_status(self.status))
        object.__setattr__(self, "kind", _coerce_kind(self.kind))
        object.__setattr__(
            self,
            "caveats",
            _normalize_text_tuple(self.caveats, uppercase=False),
        )

    def to_mappings(
        self,
        cycles: Sequence[NHANESCycle],
    ) -> tuple[SourceVariableMapping, ...]:
        """Expand this variable to source-variable mappings over ``cycles``."""

        return tuple(
            SourceVariableMapping(
                harmonized_variable=self.harmonized_variable,
                cycle=cycle,
                source_family=self.source_family,
                source_variable=self.source_variable,
                source_variables=self.source_variables,
                fallback_variables=self.fallback_variables,
                status=self.status,
                kind=self.kind,
                evidence=self.evidence,
                reason=self.reason,
                caveats=self.caveats,
                required=self.required,
            )
            for cycle in cycles
        )


@dataclass(frozen=True, slots=True)
class RecipeDerivedFeature:
    """Declare one derived feature to apply after participant-table building.

    Parameters
    ----------
    name
        Stable recipe feature name.
    kind
        Supported derived-feature kind: ``"row_mean"``,
        ``"oscillometric_blood_pressure"``, ``"pure_tone_average"``, or
        ``"dentition_count"``.
    source_mappings
        Explicit source-variable mappings required by the derived helper.
    parameters
        Helper-specific keyword arguments. For ``"row_mean"``, provide
        ``output_name`` and ``columns``; ``fallback_columns`` and ``min_count``
        are optional.
    output_columns
        Optional expected output columns for recipe inspection. When omitted,
        they are inferred for common helper kinds where possible.
    caveats
        Recipe-level caveats that complement mapping caveats.
    """

    name: str
    kind: RecipeDerivedKind
    source_mappings: tuple[SourceVariableMapping, ...]
    parameters: Mapping[str, Any] = field(default_factory=dict)
    output_columns: tuple[str, ...] = field(default_factory=tuple)
    caveats: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        """Normalize and validate derived-feature recipe fields."""

        name = str(self.name).strip()
        kind = str(self.kind).strip()
        if not name:
            raise ValueError("RecipeDerivedFeature.name is required")
        if kind not in {
            "row_mean",
            "oscillometric_blood_pressure",
            "pure_tone_average",
            "dentition_count",
        }:
            raise ValueError(f"Unsupported derived feature kind: {kind!r}")
        mappings = tuple(self.source_mappings)
        if not mappings:
            raise ValueError("RecipeDerivedFeature.source_mappings is required")
        for mapping in mappings:
            if not isinstance(mapping, SourceVariableMapping):
                raise TypeError(
                    "RecipeDerivedFeature.source_mappings must contain "
                    "SourceVariableMapping records"
                )
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "source_mappings", mappings)
        object.__setattr__(self, "parameters", dict(self.parameters))
        object.__setattr__(
            self,
            "output_columns",
            _normalize_text_tuple(self.output_columns, uppercase=False),
        )
        object.__setattr__(
            self,
            "caveats",
            _normalize_text_tuple(self.caveats, uppercase=False),
        )


@dataclass(frozen=True, slots=True)
class CrossSectionalRecipe:
    """Describe an auditable repeated cross-sectional dataset export.

    Parameters
    ----------
    name
        Stable recipe name used in run manifests and fingerprints.
    cycles
        NHANES cycles to include. Values are normalized with
        :func:`nhanespy.cycles.normalize_cycle`.
    sources, variables
        Compact source and harmonized-variable recipe records expanded over all
        recipe cycles.
    source_mappings, variable_mappings
        Explicit Step 2 mapping records. These can be mixed with compact
        ``sources`` and ``variables``.
    derived_features
        Derived-feature recipe records applied after the cross-cycle
        participant table is built.
    output_columns
        Optional final export columns. When omitted, all built columns are
        returned.
    survey_design_columns
        Optional survey design metadata columns to record for inspection. This
        phase records them but does not perform survey-statistics estimation.
    key, join, errors
        Participant key, within-cycle merge strategy, and error behavior passed
        to the underlying builders.
    caveats
        Recipe-level caveats, including repeated cross-sectional interpretation
        and unsupported source-family notes.
    """

    name: str
    cycles: tuple[str | int | NHANESCycle, ...]
    sources: tuple[RecipeSource, ...] = field(default_factory=tuple)
    variables: tuple[RecipeVariable, ...] = field(default_factory=tuple)
    source_mappings: tuple[SourceTableMapping, ...] = field(default_factory=tuple)
    variable_mappings: tuple[SourceVariableMapping, ...] = field(default_factory=tuple)
    derived_features: tuple[RecipeDerivedFeature, ...] = field(default_factory=tuple)
    output_columns: tuple[str, ...] = field(default_factory=tuple)
    survey_design_columns: tuple[str, ...] = field(default_factory=tuple)
    key: str = JOIN_KEY
    join: str = "outer"
    errors: Literal["raise", "ignore"] = "raise"
    caveats: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        """Normalize cycles and tuple-like fields."""

        name = str(self.name).strip()
        if not name:
            raise ValueError("CrossSectionalRecipe.name is required")
        cycles = tuple(normalize_cycle(cycle) for cycle in self.cycles)
        if not cycles:
            raise ValueError("At least one recipe cycle is required")
        if self.errors not in {"raise", "ignore"}:
            raise ValueError("errors must be 'raise' or 'ignore'")

        object.__setattr__(self, "name", name)
        object.__setattr__(self, "cycles", cycles)
        object.__setattr__(self, "sources", tuple(self.sources))
        object.__setattr__(self, "variables", tuple(self.variables))
        object.__setattr__(self, "source_mappings", tuple(self.source_mappings))
        object.__setattr__(self, "variable_mappings", tuple(self.variable_mappings))
        object.__setattr__(self, "derived_features", tuple(self.derived_features))
        object.__setattr__(
            self,
            "output_columns",
            _normalize_text_tuple(self.output_columns, uppercase=False),
        )
        object.__setattr__(
            self,
            "survey_design_columns",
            _normalize_text_tuple(self.survey_design_columns, uppercase=True),
        )
        object.__setattr__(
            self,
            "caveats",
            _normalize_text_tuple(self.caveats, uppercase=False),
        )


@dataclass(frozen=True, slots=True)
class RecipeBuildResult:
    """Result returned by :func:`build_cross_sectional_dataset`.

    Parameters
    ----------
    data
        Final recipe export DataFrame.
    diagnostics
        Source loading, participant-key, and merge diagnostics from the
        cross-cycle builder.
    sources
        Source-table provenance rows.
    mappings
        Mapping audit rows used by the build.
    derived
        Derived-feature audit rows.
    recipe
        Recipe inspection table from :func:`recipe_to_dataframe`.
    fingerprint
        Deterministic recipe/build fingerprint.
    manifest
        Run-manifest dictionary suitable for JSON persistence by callers.
    """

    data: pd.DataFrame
    diagnostics: pd.DataFrame
    sources: pd.DataFrame
    mappings: pd.DataFrame
    derived: pd.DataFrame
    recipe: pd.DataFrame
    fingerprint: str
    manifest: dict[str, Any]


def build_cross_sectional_dataset(
    recipe: CrossSectionalRecipe,
    *,
    table_loader: TableLoader | None = None,
) -> RecipeBuildResult:
    """Execute a repeated cross-sectional recipe.

    Parameters
    ----------
    recipe
        Cross-sectional recipe to execute.
    table_loader
        Optional in-memory or callable source table loader. The default loader
        used by the cross-cycle builder may access CDC/cache. Tests and
        notebooks should pass a fixture mapping for deterministic no-network
        builds.

    Returns
    -------
    RecipeBuildResult
        Final data export, diagnostics, provenance, mapping evidence,
        derived-feature reports, recipe inspection rows, deterministic
        fingerprint, and run manifest.

    Raises
    ------
    ValueError
        If the recipe has no source or variable mappings, references cycles
        outside its cycle list, or requests missing output columns.

    Notes
    -----
    The output is a repeated cross-sectional dataset. The helper records survey
    design columns as metadata but does not perform survey-weighted estimation.
    File-backed checkpoints are deliberately left to callers until recipe
    persistence and output-writing behavior are stable.
    """

    validate_recipe(recipe)
    mapping_records = _recipe_mapping_records(recipe)
    participant = build_cross_cycle_participant_table(
        mapping_records,
        table_loader=table_loader,
        key=recipe.key,
        join=recipe.join,
        errors=recipe.errors,
    )

    data = participant.data.copy()
    derived_reports: list[pd.DataFrame] = []
    for derived_feature in recipe.derived_features:
        derived = _apply_derived_feature(
            data,
            derived_feature,
            errors=recipe.errors,
        )
        data = derived.data
        derived_reports.append(derived.report)

    data = _select_output_columns(data, recipe.output_columns)
    derived_frame = (
        pd.concat(derived_reports, ignore_index=True)
        if derived_reports
        else pd.DataFrame()
    )
    recipe_frame = recipe_to_dataframe(recipe)
    fingerprint = recipe_fingerprint(recipe)
    manifest = build_run_manifest(
        name=f"cross-sectional-recipe:{recipe.name}",
        status="completed",
        fingerprint=fingerprint,
        sources=participant.sources.to_dict(orient="records"),
        parameters={
            "cycles": [cycle.label for cycle in recipe.cycles],
            "join": recipe.join,
            "key": recipe.key,
            "errors": recipe.errors,
            "output_columns": list(recipe.output_columns),
            "survey_design_columns": list(recipe.survey_design_columns),
        },
        metrics={
            "row_count": int(data.shape[0]),
            "column_count": int(data.shape[1]),
            "diagnostic_rows": int(participant.diagnostics.shape[0]),
            "mapping_rows": int(participant.mappings.shape[0]),
            "derived_rows": int(derived_frame.shape[0]),
        },
        metadata={
            "recipe_caveats": list(recipe.caveats),
            "checkpoint_behavior": "not_used",
            "interpretation": "repeated_cross_sectional",
        },
    )
    return RecipeBuildResult(
        data=data,
        diagnostics=participant.diagnostics,
        sources=participant.sources,
        mappings=participant.mappings,
        derived=derived_frame,
        recipe=recipe_frame,
        fingerprint=fingerprint,
        manifest=manifest,
    )


def validate_recipe(recipe: CrossSectionalRecipe) -> None:
    """Validate a recipe before execution.

    Parameters
    ----------
    recipe
        Recipe to validate.

    Raises
    ------
    TypeError
        If ``recipe`` is not a :class:`CrossSectionalRecipe`.
    ValueError
        If no mappings can be produced, mapping records are invalid, or mapping
        cycles fall outside the recipe cycle list.
    """

    if not isinstance(recipe, CrossSectionalRecipe):
        raise TypeError("recipe must be a CrossSectionalRecipe")

    records = _recipe_mapping_records(recipe)
    if not records:
        raise ValueError("Recipe must declare at least one source or variable")
    validate_mapping_records(records)

    allowed_cycles = {cycle.cycle_id for cycle in recipe.cycles}
    unexpected = sorted(
        {
            record.cycle.cycle_id
            for record in records
            if record.cycle.cycle_id not in allowed_cycles
        }
    )
    if unexpected:
        joined = ", ".join(unexpected)
        raise ValueError(f"Recipe mappings reference cycles outside recipe: {joined}")


def recipe_to_dataframe(
    recipe: CrossSectionalRecipe,
    *,
    names_only: bool = False,
) -> pd.DataFrame:
    """Return an inspection table for a recipe.

    Parameters
    ----------
    recipe
        Recipe to inspect.
    names_only
        Return compact ``section``/``name`` rows, mirroring the useful
        names-only inspection style in R ``nhanesA`` table/search helpers.

    Returns
    -------
    pandas.DataFrame
        Recipe inspection rows. Detailed mode includes cycles, mappings,
        derived features, output columns, survey-design metadata, and caveats.
    """

    rows: list[dict[str, Any]] = []
    for cycle in recipe.cycles:
        rows.append(
            {
                "section": "cycle",
                "name": cycle.cycle_id,
                "detail": cycle.label,
                "status": "included",
                "kind": cycle.kind,
                "source_table": None,
                "source_variable": None,
                "output_columns": None,
                "caveats": cycle.notes,
            }
        )

    for mapping in _recipe_mapping_records(recipe):
        rows.append(_mapping_inspection_row(mapping))

    for feature in recipe.derived_features:
        rows.append(
            {
                "section": "derived_feature",
                "name": feature.name,
                "detail": feature.kind,
                "status": "declared",
                "kind": feature.kind,
                "source_table": _join_values(
                    tuple(
                        mapping.source_table
                        for mapping in feature.source_mappings
                        if mapping.source_table
                    )
                ),
                "source_variable": _join_values(
                    tuple(
                        variable
                        for mapping in feature.source_mappings
                        for variable in mapping.source_variables
                    )
                ),
                "output_columns": _join_values(
                    feature.output_columns or _derived_output_columns(feature)
                ),
                "caveats": _join_values(feature.caveats),
            }
        )

    for column in recipe.output_columns:
        rows.append(
            {
                "section": "output_column",
                "name": column,
                "detail": "requested output column",
                "status": "declared",
                "kind": "output",
                "source_table": None,
                "source_variable": None,
                "output_columns": column,
                "caveats": None,
            }
        )

    for column in recipe.survey_design_columns:
        rows.append(
            {
                "section": "survey_design",
                "name": column,
                "detail": "survey design metadata",
                "status": "declared",
                "kind": "metadata",
                "source_table": None,
                "source_variable": column,
                "output_columns": None,
                "caveats": "Recorded for metadata; no survey estimation is applied.",
            }
        )

    for caveat in recipe.caveats:
        rows.append(
            {
                "section": "caveat",
                "name": caveat,
                "detail": caveat,
                "status": "declared",
                "kind": "caveat",
                "source_table": None,
                "source_variable": None,
                "output_columns": None,
                "caveats": caveat,
            }
        )

    frame = pd.DataFrame(rows, columns=_recipe_inspection_columns())
    if names_only:
        return frame.loc[:, ["section", "name"]]
    return frame


def recipe_export_frames(
    recipe_or_result: CrossSectionalRecipe | RecipeBuildResult,
    *,
    include_data: bool = False,
) -> dict[str, pd.DataFrame]:
    """Return recipe inspection/export artifacts as DataFrames.

    Parameters
    ----------
    recipe_or_result
        Recipe definition or executed recipe build result to export.
    include_data
        Include the final data export when ``recipe_or_result`` is a
        :class:`RecipeBuildResult`. The default keeps potentially large data
        out of lightweight inspection exports.

    Returns
    -------
    dict[str, pandas.DataFrame]
        DataFrames keyed by artifact name. Recipe definitions include
        ``summary``, ``recipe``, and ``mappings``. Build results also include
        ``diagnostics``, ``sources``, ``derived``, and optionally ``data``.

    Notes
    -----
    This experimental Phase 7 helper makes recipe outputs easier to save or
    review without committing to a long-term file persistence format.
    """

    if isinstance(recipe_or_result, RecipeBuildResult):
        frames = {
            "summary": _recipe_result_summary_frame(recipe_or_result),
            "recipe": recipe_or_result.recipe.copy(),
            "mappings": recipe_or_result.mappings.copy(),
            "diagnostics": recipe_or_result.diagnostics.copy(),
            "sources": recipe_or_result.sources.copy(),
            "derived": recipe_or_result.derived.copy(),
        }
        if include_data:
            frames["data"] = recipe_or_result.data.copy()
        return frames
    if isinstance(recipe_or_result, CrossSectionalRecipe):
        return {
            "summary": _recipe_definition_summary_frame(recipe_or_result),
            "recipe": recipe_to_dataframe(recipe_or_result),
            "mappings": mapping_records_to_dataframe(
                _recipe_mapping_records(recipe_or_result)
            ),
        }
    raise TypeError(
        "recipe_or_result must be a CrossSectionalRecipe or RecipeBuildResult"
    )


def recipe_export_records(
    recipe_or_result: CrossSectionalRecipe | RecipeBuildResult,
    *,
    include_data: bool = False,
) -> dict[str, Any]:
    """Return JSON-ready recipe inspection/export records.

    Parameters
    ----------
    recipe_or_result
        Recipe definition or executed recipe build result to export.
    include_data
        Include final data records when exporting a :class:`RecipeBuildResult`.

    Returns
    -------
    dict
        JSON-ready payload with ``schema_version``, ``kind``, summary metadata,
        and DataFrame records under ``frames``.
    """

    frames = recipe_export_frames(recipe_or_result, include_data=include_data)
    summary_records = frames["summary"].to_dict(orient="records")
    summary = summary_records[0] if summary_records else {}
    return {
        "schema_version": RECIPE_EXPORT_SCHEMA_VERSION,
        "kind": "recipe_export",
        "recipe_name": summary.get("recipe_name"),
        "fingerprint": summary.get("fingerprint"),
        "metadata": summary,
        "frames": {
            name: frame.to_dict(orient="records")
            for name, frame in frames.items()
        },
    }


def recipe_to_dict(recipe: CrossSectionalRecipe) -> dict[str, Any]:
    """Serialize a recipe definition to a JSON-ready dictionary.

    Parameters
    ----------
    recipe
        Recipe definition to serialize.

    Returns
    -------
    dict
        JSON-ready experimental recipe payload with ``schema_version`` and
        ``kind`` fields.

    Notes
    -----
    This is a narrow Phase 7 serialization prototype for simple recipe
    definitions. It does not define file-backed checkpoints or a stable
    long-term recipe persistence contract.
    """

    if not isinstance(recipe, CrossSectionalRecipe):
        raise TypeError("recipe must be a CrossSectionalRecipe")
    return {
        "schema_version": RECIPE_SERIALIZATION_SCHEMA_VERSION,
        "kind": "cross_sectional_recipe",
        "recipe": {
            "name": recipe.name,
            "cycles": [cycle.cycle_id for cycle in recipe.cycles],
            "sources": [_recipe_source_to_dict(source) for source in recipe.sources],
            "variables": [
                _recipe_variable_to_dict(variable)
                for variable in recipe.variables
            ],
            "source_mappings": [
                _source_table_mapping_to_dict(mapping)
                for mapping in recipe.source_mappings
            ],
            "variable_mappings": [
                _source_variable_mapping_to_dict(mapping)
                for mapping in recipe.variable_mappings
            ],
            "derived_features": [
                _recipe_derived_feature_to_dict(feature)
                for feature in recipe.derived_features
            ],
            "output_columns": list(recipe.output_columns),
            "survey_design_columns": list(recipe.survey_design_columns),
            "key": recipe.key,
            "join": recipe.join,
            "errors": recipe.errors,
            "caveats": list(recipe.caveats),
        },
    }


def recipe_from_dict(payload: Mapping[str, Any]) -> CrossSectionalRecipe:
    """Deserialize a recipe definition from :func:`recipe_to_dict` output.

    Parameters
    ----------
    payload
        JSON-ready recipe payload.

    Returns
    -------
    CrossSectionalRecipe
        Reconstructed experimental recipe definition.
    """

    schema_version = payload.get("schema_version")
    if schema_version != RECIPE_SERIALIZATION_SCHEMA_VERSION:
        raise ValueError(
            "Unsupported recipe schema_version: "
            f"{schema_version!r}"
        )
    if payload.get("kind") != "cross_sectional_recipe":
        raise ValueError("Recipe payload kind must be 'cross_sectional_recipe'")
    raw = payload.get("recipe")
    if not isinstance(raw, Mapping):
        raise ValueError("Recipe payload must include a 'recipe' mapping")
    return CrossSectionalRecipe(
        name=str(raw["name"]),
        cycles=tuple(raw.get("cycles", ())),
        sources=tuple(
            _recipe_source_from_dict(source)
            for source in raw.get("sources", ())
        ),
        variables=tuple(
            _recipe_variable_from_dict(variable)
            for variable in raw.get("variables", ())
        ),
        source_mappings=tuple(
            _source_table_mapping_from_dict(mapping)
            for mapping in raw.get("source_mappings", ())
        ),
        variable_mappings=tuple(
            _source_variable_mapping_from_dict(mapping)
            for mapping in raw.get("variable_mappings", ())
        ),
        derived_features=tuple(
            _recipe_derived_feature_from_dict(feature)
            for feature in raw.get("derived_features", ())
        ),
        output_columns=tuple(raw.get("output_columns", ())),
        survey_design_columns=tuple(raw.get("survey_design_columns", ())),
        key=str(raw.get("key", JOIN_KEY)),
        join=str(raw.get("join", "outer")),
        errors=raw.get("errors", "raise"),
        caveats=tuple(raw.get("caveats", ())),
    )


def recipe_fingerprint(recipe: CrossSectionalRecipe) -> str:
    """Return a deterministic fingerprint for a recipe configuration."""

    return stable_fingerprint(_recipe_fingerprint_payload(recipe))


def _recipe_definition_summary_frame(recipe: CrossSectionalRecipe) -> pd.DataFrame:
    records = _recipe_mapping_records(recipe)
    return pd.DataFrame(
        [
            {
                "schema_version": RECIPE_EXPORT_SCHEMA_VERSION,
                "kind": "recipe_definition",
                "recipe_name": recipe.name,
                "fingerprint": recipe_fingerprint(recipe),
                "cycle_count": len(recipe.cycles),
                "mapping_count": len(records),
                "output_column_count": len(recipe.output_columns),
                "diagnostic_count": 0,
                "data_row_count": None,
                "data_column_count": None,
            }
        ]
    )


def _recipe_result_summary_frame(result: RecipeBuildResult) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "schema_version": RECIPE_EXPORT_SCHEMA_VERSION,
                "kind": "recipe_build_result",
                "recipe_name": _recipe_name_from_result(result),
                "fingerprint": result.fingerprint,
                "cycle_count": _result_cycle_count(result),
                "mapping_count": int(len(result.mappings)),
                "output_column_count": int(result.data.shape[1]),
                "diagnostic_count": int(len(result.diagnostics)),
                "data_row_count": int(result.data.shape[0]),
                "data_column_count": int(result.data.shape[1]),
            }
        ]
    )


def _recipe_name_from_result(result: RecipeBuildResult) -> str | None:
    metadata = result.manifest.get("metadata")
    if isinstance(metadata, Mapping) and "recipe_name" in metadata:
        return str(metadata["recipe_name"])
    if not result.recipe.empty and "name" in result.recipe.columns:
        names = result.recipe["name"].dropna()
        if not names.empty:
            return str(names.iloc[0])
    return None


def _result_cycle_count(result: RecipeBuildResult) -> int:
    if "nhanes_cycle_id" in result.data.columns:
        return int(result.data["nhanes_cycle_id"].nunique(dropna=True))
    if "cycle_id" in result.diagnostics.columns:
        return int(result.diagnostics["cycle_id"].nunique(dropna=True))
    return 0


def _recipe_source_to_dict(source: RecipeSource) -> dict[str, Any]:
    return {
        "source_family": source.source_family,
        "status": _value(source.status),
        "kind": _value(source.kind),
        "evidence": _evidence_to_dict(source.evidence),
        "reason": source.reason,
        "caveats": list(source.caveats),
        "required": source.required,
    }


def _recipe_source_from_dict(payload: Mapping[str, Any]) -> RecipeSource:
    return RecipeSource(
        source_family=str(payload["source_family"]),
        status=payload.get("status", MappingStatus.AVAILABLE.value),
        kind=payload.get("kind", MappingKind.DIRECT.value),
        evidence=_evidence_from_dict(payload.get("evidence")),
        reason=payload.get("reason"),
        caveats=tuple(payload.get("caveats", ())),
        required=bool(payload.get("required", True)),
    )


def _recipe_variable_to_dict(variable: RecipeVariable) -> dict[str, Any]:
    return {
        "harmonized_variable": variable.harmonized_variable,
        "source_family": variable.source_family,
        "source_variable": variable.source_variable,
        "source_variables": list(variable.source_variables),
        "fallback_variables": list(variable.fallback_variables),
        "status": _value(variable.status),
        "kind": _value(variable.kind),
        "evidence": _evidence_to_dict(variable.evidence),
        "reason": variable.reason,
        "caveats": list(variable.caveats),
        "required": variable.required,
    }


def _recipe_variable_from_dict(payload: Mapping[str, Any]) -> RecipeVariable:
    return RecipeVariable(
        harmonized_variable=str(payload["harmonized_variable"]),
        source_family=str(payload["source_family"]),
        source_variable=payload.get("source_variable"),
        source_variables=tuple(payload.get("source_variables", ())),
        fallback_variables=tuple(payload.get("fallback_variables", ())),
        status=payload.get("status", MappingStatus.AVAILABLE.value),
        kind=payload.get("kind", MappingKind.DIRECT.value),
        evidence=_evidence_from_dict(payload.get("evidence")),
        reason=payload.get("reason"),
        caveats=tuple(payload.get("caveats", ())),
        required=bool(payload.get("required", True)),
    )


def _source_table_mapping_to_dict(mapping: SourceTableMapping) -> dict[str, Any]:
    return {
        "source_family": mapping.source_family,
        "cycle": mapping.cycle.cycle_id,
        "source_table": mapping.source_table,
        "status": _value(mapping.status),
        "kind": _value(mapping.kind),
        "evidence": _evidence_to_dict(mapping.evidence),
        "reason": mapping.reason,
        "caveats": list(mapping.caveats),
        "required": mapping.required,
    }


def _source_table_mapping_from_dict(payload: Mapping[str, Any]) -> SourceTableMapping:
    return SourceTableMapping(
        source_family=str(payload["source_family"]),
        cycle=str(payload["cycle"]),
        source_table=payload.get("source_table"),
        status=payload.get("status", MappingStatus.AVAILABLE.value),
        kind=payload.get("kind", MappingKind.DIRECT.value),
        evidence=_evidence_from_dict(payload.get("evidence")),
        reason=payload.get("reason"),
        caveats=tuple(payload.get("caveats", ())),
        required=bool(payload.get("required", True)),
    )


def _source_variable_mapping_to_dict(mapping: SourceVariableMapping) -> dict[str, Any]:
    return {
        "harmonized_variable": mapping.harmonized_variable,
        "cycle": mapping.cycle.cycle_id,
        "source_table": mapping.source_table,
        "source_variable": mapping.source_variable,
        "source_family": mapping.source_family,
        "source_variables": list(mapping.source_variables),
        "fallback_variables": list(mapping.fallback_variables),
        "status": _value(mapping.status),
        "kind": _value(mapping.kind),
        "evidence": _evidence_to_dict(mapping.evidence),
        "reason": mapping.reason,
        "caveats": list(mapping.caveats),
        "required": mapping.required,
    }


def _source_variable_mapping_from_dict(
    payload: Mapping[str, Any],
) -> SourceVariableMapping:
    return SourceVariableMapping(
        harmonized_variable=str(payload["harmonized_variable"]),
        cycle=str(payload["cycle"]),
        source_table=payload.get("source_table"),
        source_variable=payload.get("source_variable"),
        source_family=payload.get("source_family"),
        source_variables=tuple(payload.get("source_variables", ())),
        fallback_variables=tuple(payload.get("fallback_variables", ())),
        status=payload.get("status", MappingStatus.AVAILABLE.value),
        kind=payload.get("kind", MappingKind.DIRECT.value),
        evidence=_evidence_from_dict(payload.get("evidence")),
        reason=payload.get("reason"),
        caveats=tuple(payload.get("caveats", ())),
        required=bool(payload.get("required", True)),
    )


def _recipe_derived_feature_to_dict(feature: RecipeDerivedFeature) -> dict[str, Any]:
    return {
        "name": feature.name,
        "kind": feature.kind,
        "source_mappings": [
            _source_variable_mapping_to_dict(mapping)
            for mapping in feature.source_mappings
        ],
        "parameters": _json_ready(feature.parameters),
        "output_columns": list(feature.output_columns),
        "caveats": list(feature.caveats),
    }


def _recipe_derived_feature_from_dict(
    payload: Mapping[str, Any],
) -> RecipeDerivedFeature:
    return RecipeDerivedFeature(
        name=str(payload["name"]),
        kind=payload["kind"],
        source_mappings=tuple(
            _source_variable_mapping_from_dict(mapping)
            for mapping in payload.get("source_mappings", ())
        ),
        parameters=dict(payload.get("parameters", {})),
        output_columns=tuple(payload.get("output_columns", ())),
        caveats=tuple(payload.get("caveats", ())),
    )


def _evidence_to_dict(evidence: MappingEvidence) -> dict[str, Any]:
    payload = asdict(evidence)
    payload["search_terms"] = list(evidence.search_terms)
    return payload


def _evidence_from_dict(payload: object) -> MappingEvidence:
    if payload is None:
        return MappingEvidence()
    if not isinstance(payload, Mapping):
        raise ValueError("Mapping evidence payload must be a mapping")
    values = dict(payload)
    values["search_terms"] = tuple(values.get("search_terms", ()))
    return MappingEvidence(**values)


def _json_ready(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, tuple | list):
        return [_json_ready(item) for item in value]
    if isinstance(value, MappingStatus | MappingKind):
        return value.value
    return value


def _value(value: Any) -> Any:
    if isinstance(value, MappingStatus | MappingKind):
        return value.value
    return value


def _recipe_mapping_records(recipe: CrossSectionalRecipe) -> tuple[MappingRecord, ...]:
    records: list[MappingRecord] = []
    for source in recipe.sources:
        records.extend(source.to_mappings(recipe.cycles))
    for variable in recipe.variables:
        records.extend(variable.to_mappings(recipe.cycles))
    records.extend(recipe.source_mappings)
    records.extend(recipe.variable_mappings)
    for feature in recipe.derived_features:
        records.extend(feature.source_mappings)
    return tuple(records)


def _apply_derived_feature(
    data: pd.DataFrame,
    feature: RecipeDerivedFeature,
    *,
    errors: Literal["raise", "ignore"],
) -> DerivedFeatureResult:
    params = dict(feature.parameters)
    if feature.kind == "row_mean":
        try:
            output_name = params.pop("output_name")
            columns = params.pop("columns")
        except KeyError as exc:
            raise ValueError(
                "row_mean derived features require output_name and columns"
            ) from exc
        return derive_row_mean_feature(
            data,
            output_name=output_name,
            columns=columns,
            mappings=feature.source_mappings,
            caveats=feature.caveats,
            errors=errors,
            **params,
        )
    if feature.kind == "oscillometric_blood_pressure":
        return derive_oscillometric_blood_pressure_averages(
            data,
            mappings=feature.source_mappings,
            errors=errors,
            **params,
        )
    if feature.kind == "pure_tone_average":
        return derive_pure_tone_average_features(
            data,
            mappings=feature.source_mappings,
            errors=errors,
            **params,
        )
    if feature.kind == "dentition_count":
        return derive_dentition_count_features(
            data,
            mappings=feature.source_mappings,
            errors=errors,
            **params,
        )
    raise ValueError(f"Unsupported derived feature kind: {feature.kind!r}")


def _select_output_columns(
    data: pd.DataFrame,
    output_columns: Sequence[str],
) -> pd.DataFrame:
    if not output_columns:
        return data
    missing = [column for column in output_columns if column not in data.columns]
    if missing:
        joined = ", ".join(missing)
        raise ValueError(f"Recipe output columns are missing from data: {joined}")
    return data.loc[:, list(output_columns)].copy()


def _mapping_inspection_row(record: MappingRecord) -> dict[str, Any]:
    if isinstance(record, SourceTableMapping):
        return {
            "section": "source_mapping",
            "name": f"{record.cycle.cycle_id}:{record.source_family}",
            "detail": record.reason,
            "status": record.status.value,
            "kind": record.kind.value,
            "source_table": record.source_table,
            "source_variable": None,
            "output_columns": None,
            "caveats": _join_values(record.caveats),
        }
    if isinstance(record, SourceVariableMapping):
        return {
            "section": "variable_mapping",
            "name": f"{record.cycle.cycle_id}:{record.harmonized_variable}",
            "detail": record.reason,
            "status": record.status.value,
            "kind": record.kind.value,
            "source_table": record.source_table,
            "source_variable": _join_values(record.source_variables),
            "output_columns": record.harmonized_variable,
            "caveats": _join_values(record.caveats),
        }
    raise TypeError("Unsupported recipe mapping record")


def _derived_output_columns(feature: RecipeDerivedFeature) -> tuple[str, ...]:
    if feature.output_columns:
        return feature.output_columns
    params = dict(feature.parameters)
    if feature.kind == "row_mean" and "output_name" in params:
        return (str(params["output_name"]),)
    if feature.kind == "oscillometric_blood_pressure":
        return (
            str(params.get("systolic_name", "BPXOSY_AVG")),
            str(params.get("diastolic_name", "BPXODI_AVG")),
            str(params.get("pulse_name", "BPXOPLS_AVG")),
        )
    if feature.kind == "pure_tone_average":
        return (
            str(params.get("right_name", "HEARING_PTA_RIGHT")),
            str(params.get("left_name", "HEARING_PTA_LEFT")),
            str(params.get("better_ear_name", "HEARING_PTA_BETTER_EAR")),
            str(params.get("worse_ear_name", "HEARING_PTA_WORSE_EAR")),
        )
    if feature.kind == "dentition_count":
        return (
            str(params.get("natural_teeth_name", "DENTITION_NATURAL_TEETH_COUNT")),
            str(params.get("missing_teeth_name", "DENTITION_MISSING_TEETH_COUNT")),
            str(params.get("implant_name", "DENTITION_IMPLANT_COUNT")),
            str(params.get("root_fragment_name", "DENTITION_ROOT_FRAGMENT_COUNT")),
        )
    return ()


def _recipe_fingerprint_payload(recipe: CrossSectionalRecipe) -> dict[str, Any]:
    payload = asdict(recipe)
    payload["cycles"] = [
        {
            "cycle_id": cycle.cycle_id,
            "label": cycle.label,
            "start_year": cycle.start_year,
            "end_year": cycle.end_year,
            "suffix": cycle.suffix,
            "kind": cycle.kind,
        }
        for cycle in recipe.cycles
    ]
    payload["mappings"] = mapping_records_to_dataframe(
        _recipe_mapping_records(recipe)
    ).to_dict(orient="records")
    return payload


def _recipe_inspection_columns() -> list[str]:
    return [
        "section",
        "name",
        "detail",
        "status",
        "kind",
        "source_table",
        "source_variable",
        "output_columns",
        "caveats",
    ]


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


def _coerce_status(value: MappingStatus | str) -> MappingStatus:
    if isinstance(value, MappingStatus):
        return value
    return MappingStatus(str(value))


def _coerce_kind(value: MappingKind | str) -> MappingKind:
    if isinstance(value, MappingKind):
        return value
    return MappingKind(str(value))


def _join_values(values: Sequence[str | None]) -> str | None:
    cleaned = tuple(str(value) for value in values if value)
    if not cleaned:
        return None
    return "; ".join(cleaned)


__all__ = [
    "CrossSectionalRecipe",
    "RecipeBuildResult",
    "RecipeDerivedFeature",
    "RecipeSource",
    "RecipeVariable",
    "build_cross_sectional_dataset",
    "recipe_fingerprint",
    "recipe_to_dataframe",
    "validate_recipe",
]
