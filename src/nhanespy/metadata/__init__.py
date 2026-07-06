"""Metadata models and lookup utilities for NHANESPy."""

from .catalog import MetadataCatalog, MetadataNotFoundError
from .codebook import (
    ParsedCodebookTable,
    ParsedCodebookVariable,
    build_metadata_bundle,
    catalog_from_generated_bundle,
    codebook,
    codebook_from_url,
    codebook_to_dataframe,
    parse_cached_codebook,
    parse_codebook_html,
    write_metadata_bundle,
)
from .models import (
    CycleMetadata,
    IngestionStatusMetadata,
    MissingCodeMetadata,
    SourceSnapshotMetadata,
    TableKeyMetadata,
    TableMetadata,
    ValueLabelMetadata,
    VariableMetadata,
)
from .sample import SAMPLE_VARIABLES
from .serialization import catalog_from_json, load_catalog_json

_DEFAULT_CATALOG = MetadataCatalog(SAMPLE_VARIABLES)


def get_default_catalog() -> MetadataCatalog:
    """Return the default Phase 1 metadata catalog.

    Returns
    -------
    MetadataCatalog
        In-memory catalog containing a small known NHANES metadata subset.

    Examples
    --------
    >>> from nhanespy.metadata import get_default_catalog
    >>> get_default_catalog().get_variable("RIDAGEYR").component
    'Demographics'
    """

    return _DEFAULT_CATALOG


def get_variable(name: str) -> VariableMetadata:
    """Return metadata for an exact NHANES variable name.

    Parameters
    ----------
    name
        Variable name to look up. Matching is case-insensitive.

    Returns
    -------
    VariableMetadata
        Metadata for the requested variable.

    Raises
    ------
    MetadataNotFoundError
        If the variable is not present in the current prototype catalog.
    """

    return _DEFAULT_CATALOG.get_variable(name)


def search_variables(
    query: str | list[str] | tuple[str, ...],
    *,
    component: str | None = None,
    cycle: str | None = None,
    exclude: str | list[str] | tuple[str, ...] | None = None,
    case_sensitive: bool = False,
) -> tuple[VariableMetadata, ...]:
    """Search prototype NHANES variable metadata.

    Parameters
    ----------
    query
        Search term or terms matched against variable names and descriptions.
    component
        Optional component filter, such as ``"Demographics"``.
    cycle
        Optional survey cycle filter, such as ``"2017-2018"``.
    exclude
        Optional term or terms that remove matching variables from results.
    case_sensitive
        Whether matching should be case-sensitive.

    Returns
    -------
    tuple of VariableMetadata
        Matching variable metadata records in catalog order.
    """

    return _DEFAULT_CATALOG.search_variables(
        query,
        component=component,
        cycle=cycle,
        exclude=exclude,
        case_sensitive=case_sensitive,
    )


__all__ = [
    "CycleMetadata",
    "IngestionStatusMetadata",
    "MetadataCatalog",
    "MetadataNotFoundError",
    "MissingCodeMetadata",
    "ParsedCodebookTable",
    "ParsedCodebookVariable",
    "SourceSnapshotMetadata",
    "TableKeyMetadata",
    "TableMetadata",
    "ValueLabelMetadata",
    "VariableMetadata",
    "build_metadata_bundle",
    "catalog_from_json",
    "catalog_from_generated_bundle",
    "codebook",
    "codebook_from_url",
    "codebook_to_dataframe",
    "get_default_catalog",
    "get_variable",
    "load_catalog_json",
    "parse_cached_codebook",
    "parse_codebook_html",
    "search_variables",
    "write_metadata_bundle",
]
