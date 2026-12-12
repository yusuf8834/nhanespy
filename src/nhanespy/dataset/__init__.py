"""Dataset-building utilities for NHANESPy."""

from .builder import DatasetBuildError, build_dataset, get
from .cross_cycle import (
    ColumnProvenanceWarning,
    CrossCycleBuildResult,
    CrossCycleDiagnostic,
    UnpublishedTableWarning,
    build_cross_cycle_participant_table,
)
from .participant import (
    MergeDiagnostic,
    SharedColumnWarning,
    build_participant_table,
    validate_one_row_per_participant,
)
from .recipes import (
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

__all__ = [
    "ColumnProvenanceWarning",
    "DatasetBuildError",
    "CrossCycleBuildResult",
    "CrossCycleDiagnostic",
    "CrossSectionalRecipe",
    "MergeDiagnostic",
    "RecipeBuildResult",
    "RecipeDerivedFeature",
    "RecipeSource",
    "RecipeVariable",
    "SharedColumnWarning",
    "UnpublishedTableWarning",
    "build_dataset",
    "build_cross_cycle_participant_table",
    "build_cross_sectional_dataset",
    "build_participant_table",
    "get",
    "recipe_export_frames",
    "recipe_export_records",
    "recipe_fingerprint",
    "recipe_from_dict",
    "recipe_to_dict",
    "recipe_to_dataframe",
    "validate_recipe",
    "validate_one_row_per_participant",
]
