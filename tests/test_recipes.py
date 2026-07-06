"""Tests for recipe-driven repeated cross-sectional exports."""

from __future__ import annotations

import pandas as pd
import pytest

from nhanespy.dataset import (
    CrossSectionalRecipe,
    RecipeBuildResult,
    RecipeDerivedFeature,
    RecipeSource,
    RecipeVariable,
    build_cross_sectional_dataset,
    recipe_export_frames,
    recipe_export_records,
    recipe_fingerprint,
    recipe_from_dict,
    recipe_to_dataframe,
    recipe_to_dict,
    validate_recipe,
)
from nhanespy.mapping import MappingKind, MappingStatus, SourceVariableMapping


def _tables() -> dict[str, pd.DataFrame]:
    return {
        "DEMO_J": pd.DataFrame(
            {
                "SEQN": [1.0, 2.0],
                "RIDAGEYR": [40, 50],
                "WTMEC2YR": [0.5, 0.7],
            }
        ),
        "BPX_J": pd.DataFrame(
            {
                "SEQN": [1.0, 2.0],
                "BPXOSY1": [120, 130],
                "BPXOSY2": [122, 132],
                "BPXOSY3": [124, None],
            }
        ),
        "DEMO_H": pd.DataFrame(
            {
                "SEQN": [10.0],
                "RIDAGEYR": [35],
                "WTMEC2YR": [0.6],
            }
        ),
        "BPX_H": pd.DataFrame(
            {
                "SEQN": [10.0],
                "BPXOSY1": [118],
                "BPXOSY2": [120],
                "BPXOSY3": [122],
            }
        ),
    }


def _bp_mappings() -> tuple[SourceVariableMapping, ...]:
    return tuple(
        SourceVariableMapping(
            "BPXOSY_AVG",
            cycle,
            source_family="BPX",
            source_variables=("BPXOSY1", "BPXOSY2", "BPXOSY3"),
            status=MappingStatus.AVAILABLE_REQUIRES_DERIVATION_REBUILD,
            kind=MappingKind.DERIVED,
            reason="Systolic average must be rebuilt from source readings.",
        )
        for cycle in ("2017-2018", "2013-2014")
    )


def _recipe(*, output_columns: tuple[str, ...] = ()) -> CrossSectionalRecipe:
    return CrossSectionalRecipe(
        name="fixture-trend",
        cycles=("2017-2018", "2013-2014"),
        variables=(
            RecipeVariable(
                "age_years",
                source_family="DEMO",
                source_variable="RIDAGEYR",
                reason="Age is a direct demographic source.",
            ),
        ),
        derived_features=(
            RecipeDerivedFeature(
                "systolic_average",
                "row_mean",
                source_mappings=_bp_mappings(),
                parameters={
                    "output_name": "BPXOSY_AVG",
                    "columns": ("BPXOSY1", "BPXOSY2", "BPXOSY3"),
                },
                output_columns=("BPXOSY_AVG",),
                caveats=("Protocol differences need review before trend claims.",),
            ),
        ),
        output_columns=output_columns,
        survey_design_columns=("WTMEC2YR",),
        caveats=("Repeated cross-sectional slices are not longitudinal follow-up.",),
    )


def test_recipe_build_returns_data_diagnostics_provenance_and_manifest() -> None:
    recipe = _recipe()

    result = build_cross_sectional_dataset(recipe, table_loader=_tables())

    assert isinstance(result, RecipeBuildResult)
    assert result.data.shape[0] == 3
    assert "BPXOSY_AVG" in result.data.columns
    assert result.data.loc[result.data["SEQN"].eq(1.0), "BPXOSY_AVG"].iloc[0] == 122.0
    assert set(result.diagnostics["status"]).issuperset({"loaded", "merged"})
    assert result.sources["table"].tolist() == ["DEMO_J", "BPX_J", "DEMO_H", "BPX_H"]
    assert "variable_mapping" in set(result.recipe["section"])
    assert result.derived["status"].tolist() == ["derived"]
    assert result.manifest["fingerprint"] == result.fingerprint
    assert result.manifest["metadata"]["checkpoint_behavior"] == "not_used"
    assert result.manifest["metrics"]["row_count"] == 3


def test_recipe_output_columns_select_final_export() -> None:
    recipe = _recipe(
        output_columns=(
            "SEQN",
            "nhanes_cycle_label",
            "RIDAGEYR",
            "BPXOSY_AVG",
        )
    )

    result = build_cross_sectional_dataset(recipe, table_loader=_tables())

    assert result.data.columns.tolist() == [
        "SEQN",
        "nhanes_cycle_label",
        "RIDAGEYR",
        "BPXOSY_AVG",
    ]


def test_recipe_build_is_deterministic_for_same_inputs() -> None:
    recipe = _recipe(output_columns=("SEQN", "nhanes_cycle_id", "BPXOSY_AVG"))

    first = build_cross_sectional_dataset(recipe, table_loader=_tables())
    second = build_cross_sectional_dataset(recipe, table_loader=_tables())

    pd.testing.assert_frame_equal(first.data, second.data)
    assert first.fingerprint == second.fingerprint == recipe_fingerprint(recipe)


def test_recipe_to_dataframe_supports_detailed_and_names_only_inspection() -> None:
    recipe = _recipe(output_columns=("SEQN", "BPXOSY_AVG"))

    detailed = recipe_to_dataframe(recipe)
    names = recipe_to_dataframe(recipe, names_only=True)

    assert {
        "cycle",
        "variable_mapping",
        "derived_feature",
        "output_column",
        "survey_design",
        "caveat",
    }.issubset(set(detailed["section"]))
    assert names.columns.tolist() == ["section", "name"]
    assert "BPXOSY_AVG" in names["name"].tolist()


def test_recipe_export_frames_returns_definition_artifacts() -> None:
    recipe = _recipe(output_columns=("SEQN", "BPXOSY_AVG"))

    frames = recipe_export_frames(recipe)

    assert set(frames) == {"summary", "recipe", "mappings"}
    assert frames["summary"].loc[0, "kind"] == "recipe_definition"
    assert frames["summary"].loc[0, "recipe_name"] == "fixture-trend"
    assert frames["summary"].loc[0, "mapping_count"] == frames["mappings"].shape[0]
    assert "variable_mapping" in frames["recipe"]["section"].tolist()


def test_recipe_export_records_returns_json_ready_build_records() -> None:
    result = build_cross_sectional_dataset(
        _recipe(output_columns=("SEQN", "nhanes_cycle_id", "BPXOSY_AVG")),
        table_loader=_tables(),
    )

    payload = recipe_export_records(result, include_data=True)

    assert payload["schema_version"] == "nhanespy.recipe_export.v0"
    assert payload["kind"] == "recipe_export"
    assert payload["fingerprint"] == result.fingerprint
    assert "diagnostics" in payload["frames"]
    assert "data" in payload["frames"]
    assert payload["metadata"]["data_row_count"] == result.data.shape[0]


def test_recipe_to_dict_round_trips_simple_recipe() -> None:
    recipe = _recipe(output_columns=("SEQN", "BPXOSY_AVG"))

    payload = recipe_to_dict(recipe)
    restored = recipe_from_dict(payload)

    assert payload["schema_version"] == "nhanespy.recipe.v0"
    assert restored.name == recipe.name
    assert [cycle.cycle_id for cycle in restored.cycles] == [
        cycle.cycle_id for cycle in recipe.cycles
    ]
    assert restored.variables[0].harmonized_variable == "age_years"
    assert restored.derived_features[0].name == "systolic_average"
    assert recipe_to_dict(restored) == payload


def test_recipe_from_dict_rejects_unknown_schema_version() -> None:
    with pytest.raises(ValueError, match="schema_version"):
        recipe_from_dict(
            {"schema_version": "unknown", "kind": "cross_sectional_recipe"}
        )


def test_validate_recipe_rejects_recipe_without_mappings() -> None:
    recipe = CrossSectionalRecipe(name="empty", cycles=(2017,))

    with pytest.raises(ValueError, match="at least one source or variable"):
        validate_recipe(recipe)


def test_validate_recipe_rejects_mapping_cycle_outside_recipe() -> None:
    recipe = CrossSectionalRecipe(
        name="bad-cycle",
        cycles=(2017,),
        variable_mappings=(
            SourceVariableMapping(
                "age_years",
                "2013-2014",
                source_family="DEMO",
                source_variable="RIDAGEYR",
            ),
        ),
    )

    with pytest.raises(ValueError, match="outside recipe"):
        validate_recipe(recipe)


def test_build_rejects_missing_output_columns() -> None:
    recipe = _recipe(output_columns=("SEQN", "NOT_PRESENT"))

    with pytest.raises(ValueError, match="output columns are missing"):
        build_cross_sectional_dataset(recipe, table_loader=_tables())


def test_recipe_source_can_record_deferred_source_family_caveat() -> None:
    recipe = CrossSectionalRecipe(
        name="deferred-source",
        cycles=("2017-2018",),
        sources=(
            RecipeSource("DEMO"),
            RecipeSource(
                "DR1TOT",
                status=MappingStatus.DEFERRED,
                kind=MappingKind.DEFERRED,
                reason="Dietary aggregation is not implemented in this recipe.",
                caveats=("Participant-level dietary aggregation must be declared.",),
            ),
        ),
        errors="ignore",
    )

    result = build_cross_sectional_dataset(recipe, table_loader=_tables())

    assert result.data.shape[0] == 2
    skipped = result.diagnostics.loc[
        result.diagnostics["source_table"].eq("DR1TOT_J")
    ].iloc[0]
    assert skipped["status"] == "deferred"
    detailed = recipe_to_dataframe(recipe)
    last_caveat = detailed["caveats"].dropna().iloc[-1]
    assert "Participant-level dietary aggregation" in last_caveat


def test_recipe_derived_feature_validates_supported_kind() -> None:
    with pytest.raises(ValueError, match="Unsupported derived feature kind"):
        RecipeDerivedFeature(
            "bad",
            "unknown",  # type: ignore[arg-type]
            source_mappings=_bp_mappings(),
        )
