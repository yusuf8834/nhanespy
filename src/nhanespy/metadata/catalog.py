"""In-memory metadata catalog for the Phase 1 prototype."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from .models import TableMetadata, VariableMetadata


class MetadataNotFoundError(KeyError):
    """Raised when requested NHANES metadata is not available."""


def _as_terms(value: str | Sequence[str] | None) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        terms = (value,)
    else:
        terms = tuple(value)
    return tuple(term.strip() for term in terms if term.strip())


def _normalize(value: str, *, case_sensitive: bool) -> str:
    if case_sensitive:
        return value
    return value.casefold()


@dataclass(frozen=True, slots=True)
class MetadataCatalog:
    """Search and retrieve NHANES variable metadata.

    Parameters
    ----------
    variables
        Iterable of variable metadata records.

    Notes
    -----
    This catalog is intentionally small for Phase 1. It provides the same
    lookup shape that later CDC-derived metadata can use without requiring
    network access or a local database during initial development.
    """

    variables: tuple[VariableMetadata, ...]
    tables: tuple[TableMetadata, ...]
    _by_name: Mapping[str, VariableMetadata] = field(
        init=False,
        repr=False,
        compare=False,
    )
    _by_name_and_cycle: Mapping[tuple[str, str], VariableMetadata] = field(
        init=False,
        repr=False,
        compare=False,
    )
    _tables_by_name: Mapping[str, TableMetadata] = field(
        init=False,
        repr=False,
        compare=False,
    )

    def __init__(self, variables: Iterable[VariableMetadata]) -> None:
        ordered = tuple(variables)
        tables_by_name: dict[str, TableMetadata] = {}
        for variable in ordered:
            tables_by_name.setdefault(variable.table.name.upper(), variable.table)

        object.__setattr__(self, "variables", ordered)
        object.__setattr__(self, "tables", tuple(tables_by_name.values()))
        object.__setattr__(
            self,
            "_by_name",
            {item.name.upper(): item for item in ordered},
        )
        object.__setattr__(
            self,
            "_by_name_and_cycle",
            {
                (item.name.upper(), item.table.cycle.name.casefold()): item
                for item in ordered
            },
        )
        object.__setattr__(self, "_tables_by_name", tables_by_name)

    def get_variable(
        self,
        name: str,
        *,
        cycle: str | None = None,
    ) -> VariableMetadata:
        """Return metadata for an exact NHANES variable name.

        Parameters
        ----------
        name
            Variable name to look up. Matching is case-insensitive.
        cycle
            Optional survey cycle name, such as ``"2017-2018"``, matched as in
            :meth:`search_variables`. Pass it when the catalog covers several
            cycles: without it, the last record listed for ``name`` is
            returned, whichever cycle that is.

        Returns
        -------
        VariableMetadata
            Metadata for the requested variable.

        Raises
        ------
        MetadataNotFoundError
            If the variable is not present in the current catalog, or not in
            ``cycle`` when one is given.

        Examples
        --------
        >>> from nhanespy.metadata import get_variable
        >>> get_variable("RIDAGEYR").table.name
        'DEMO_J'
        """

        try:
            latest = self._by_name[name.upper()]
        except KeyError as exc:
            raise MetadataNotFoundError(f"Unknown NHANES variable: {name}") from exc
        if cycle is None:
            return latest
        try:
            return self._by_name_and_cycle[name.upper(), cycle.casefold()]
        except KeyError as exc:
            raise MetadataNotFoundError(
                f"NHANES variable {name} is not available in {cycle}"
            ) from exc

    def get_table(self, name: str) -> TableMetadata:
        """Return metadata for an exact NHANES table name.

        Parameters
        ----------
        name
            Table name to look up. Matching is case-insensitive.

        Returns
        -------
        TableMetadata
            Metadata for the requested table.

        Raises
        ------
        MetadataNotFoundError
            If the table is not present in the current catalog.
        """

        try:
            return self._tables_by_name[name.upper()]
        except KeyError as exc:
            raise MetadataNotFoundError(f"Unknown NHANES table: {name}") from exc

    def search_variables(
        self,
        query: str | Sequence[str],
        *,
        component: str | None = None,
        cycle: str | None = None,
        exclude: str | Sequence[str] | None = None,
        case_sensitive: bool = False,
    ) -> tuple[VariableMetadata, ...]:
        """Search variable names and descriptions by keyword.

        Parameters
        ----------
        query
            Search term or terms. A variable matches when any query term appears
            in the variable name or description.
        component
            Optional NHANES component filter, such as ``"Demographics"`` or
            ``"Laboratory"``.
        cycle
            Optional survey cycle filter, such as ``"2017-2018"``.
        exclude
            Optional term or terms that remove matching variables from results.
        case_sensitive
            Whether matching should be case-sensitive. The default is
            case-insensitive for Python usability.

        Returns
        -------
        tuple of VariableMetadata
            Matching variable metadata records in catalog order.

        Raises
        ------
        ValueError
            If no non-empty query terms are provided.

        Examples
        --------
        >>> from nhanespy.metadata import search_variables
        >>> [item.name for item in search_variables("cholesterol")]
        ['LBXTC']
        """

        terms = _as_terms(query)
        if not terms:
            raise ValueError("At least one search term is required")

        exclude_terms = _as_terms(exclude)
        normalized_terms = tuple(
            _normalize(term, case_sensitive=case_sensitive) for term in terms
        )
        normalized_exclude = tuple(
            _normalize(term, case_sensitive=case_sensitive) for term in exclude_terms
        )
        normalized_component = (
            _normalize(component, case_sensitive=False) if component else None
        )
        normalized_cycle = _normalize(cycle, case_sensitive=False) if cycle else None

        matches: list[VariableMetadata] = []
        for variable in self.variables:
            if normalized_component and _normalize(
                variable.component,
                case_sensitive=False,
            ) != normalized_component:
                continue
            if normalized_cycle and _normalize(
                variable.table.cycle.name,
                case_sensitive=False,
            ) != normalized_cycle:
                continue

            haystack = _normalize(
                f"{variable.name} {variable.description}",
                case_sensitive=case_sensitive,
            )
            if not any(term in haystack for term in normalized_terms):
                continue
            if any(term in haystack for term in normalized_exclude):
                continue
            matches.append(variable)
        return tuple(matches)
