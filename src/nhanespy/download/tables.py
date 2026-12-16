"""R-like public NHANES table discovery and raw table loading."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd

from nhanespy.cycles import cycle_for_table
from nhanespy.options import resolve_cache_dir, resolve_retries, resolve_timeout

from .client import load_xpt_from_url, normalize_nhanes_url
from .docs import HtmlOpener, cache_html_document, read_cached_html

NHANES_PUBLIC_DATA_PATH = "/Nchs/Data/Nhanes/Public"
NHANES_NNYFS_DATA_PATH = "/Nchs/Data/Nnyfs/Public/2012/DataFiles"
NHANES_SEARCH_BASE = "https://wwwn.cdc.gov/Nchs/Nhanes/search"

COMPONENT_ALIASES = {
    "DEMO": "Demographics",
    "DEMOGRAPHICS": "Demographics",
    "DIET": "Dietary",
    "DIETARY": "Dietary",
    "EXAM": "Examination",
    "EXAMINATION": "Examination",
    "LAB": "Laboratory",
    "LABORATORY": "Laboratory",
    "Q": "Questionnaire",
    "QUESTIONNAIRE": "Questionnaire",
}

@dataclass(frozen=True, slots=True)
class PublicTable:
    """One row from a CDC public table manifest."""

    table: str
    description: str | None = None
    component: str | None = None
    years: str | None = None
    data_url: str | None = None
    doc_url: str | None = None
    date_published: str | None = None
    use_constraints: str | None = None
    status: str = "available"


@dataclass(frozen=True, slots=True)
class PublicVariable:
    """One row from a CDC public variable manifest."""

    name: str
    description: str
    table: str
    table_description: str | None = None
    begin_year: int | None = None
    end_year: int | None = None
    component: str | None = None
    use_constraints: str | None = None


class _HtmlTableParser(HTMLParser):
    """Collect plain-text cell values from HTML tables."""

    def __init__(self) -> None:
        super().__init__()
        self.tables: list[list[list[str]]] = []
        self._active_table: list[list[str]] | None = None
        self._active_row: list[str] | None = None
        self._active_cell: list[str] | None = None

    def handle_starttag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        del attrs
        tag = tag.lower()
        if tag == "table" and self._active_table is None:
            self._active_table = []
        elif tag == "tr" and self._active_table is not None:
            self._active_row = []
        elif tag in {"td", "th"} and self._active_row is not None:
            self._active_cell = []

    def handle_data(self, data: str) -> None:
        if self._active_cell is not None:
            self._active_cell.append(data)

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in {"td", "th"} and self._active_cell is not None:
            assert self._active_row is not None
            self._active_row.append(_clean_cell("".join(self._active_cell)))
            self._active_cell = None
        elif tag == "tr" and self._active_row is not None:
            assert self._active_table is not None
            if any(self._active_row):
                self._active_table.append(self._active_row)
            self._active_row = None
        elif tag == "table" and self._active_table is not None:
            if self._active_table:
                self.tables.append(self._active_table)
            self._active_table = None


def normalize_table_name(table_name: str) -> str:
    """Return a normalized NHANES table name."""

    cleaned = table_name.strip().upper()
    if not cleaned:
        raise ValueError("NHANES table name is required")
    return cleaned.removesuffix(".XPT").removesuffix(".HTM")


def survey_year_for_table(table_name: str) -> str:
    """Infer the CDC start year or special collection from a table name."""

    return str(cycle_for_table(table_name).data_path_year)


def table_file_url(table_name: str, *, base_url: str | None = None) -> str:
    """Resolve a public NHANES table name to its CDC XPT URL."""

    table_name = normalize_table_name(table_name)
    year = survey_year_for_table(table_name)
    if year == "Nnyfs":
        path = f"{NHANES_NNYFS_DATA_PATH}/{table_name}.XPT"
    else:
        path = f"{NHANES_PUBLIC_DATA_PATH}/{year}/DataFiles/{table_name}.XPT"
    return normalize_nhanes_url(path, base_url=base_url)


def table_document_url(table_name: str, *, base_url: str | None = None) -> str:
    """Resolve a public NHANES table name to its CDC documentation URL."""

    table_name = normalize_table_name(table_name)
    return table_file_url(table_name, base_url=base_url).removesuffix(".XPT") + ".htm"


def table(
    table_name: str,
    *,
    cache_dir: str | Path | None = None,
    overwrite: bool = False,
    timeout: float | None = None,
    retries: int | None = None,
    base_url: str | None = None,
) -> pd.DataFrame:
    """Load a raw public NHANES table by table name.

    This is the R ``nhanes("DEMO_J")``-style raw table path. It only loads the
    XPT file into pandas; label translation, missing-code cleaning, and safe
    dataset merging remain separate metadata-driven steps. The one exception
    is the near-zero value NHANES XPT files use to encode zero (about
    ``5.4e-79``, for example in zero exam weights), which is returned as
    literal ``0.0``. When cache,
    timeout, retry, or source-base arguments are omitted, package options are
    used; explicit arguments override package options.
    """

    return load_xpt_from_url(
        table_file_url(table_name, base_url=base_url),
        cache_dir=resolve_cache_dir(cache_dir),
        overwrite=overwrite,
        timeout=resolve_timeout(timeout),
        retries=resolve_retries(retries),
    )


def table_summary(
    table_name: str,
    *,
    use: str = "both",
    data: pd.DataFrame | None = None,
    codebook_source: object | None = None,
    cache_dir: str | Path | None = None,
    overwrite: bool = False,
    source_base_url: str | None = None,
    timeout: float | None = None,
    retries: int | None = None,
    opener: HtmlOpener | None = None,
    data_loader: object | None = None,
    errors: str = "ignore",
) -> pd.DataFrame:
    """Summarize an NHANES table from data, codebook metadata, or both.

    Parameters
    ----------
    table_name
        NHANES table name, such as ``"DEMO_J"``.
    use
        One of ``"data"``, ``"codebook"``, or ``"both"``.
    data
        Optional already-loaded table. Supplying this avoids a data download.
    codebook_source
        Optional parsed codebook returned by :func:`nhanespy.codebook`.
    cache_dir, overwrite, source_base_url, timeout, retries, opener
        Cache and network controls used when fetching the codebook or raw data.
    data_loader
        Optional callable used to load raw data. Tests can inject this to avoid
        live downloads.
    errors
        ``"ignore"`` records fetch/parse failures in status columns;
        ``"raise"`` propagates them.

    Returns
    -------
    pandas.DataFrame
        One row per variable with data availability, missingness, dtype,
        codebook metadata, source URL/cache path, and status columns.

    Notes
    -----
    This is the Python counterpart to R ``nhanesA::nhanesTableSummary`` and is
    also the replacement path for deprecated R ``nhanesAttr``-style table
    inspection.
    """

    normalized = normalize_table_name(table_name)
    use_kind = _normalize_summary_use(use)
    if errors not in {"ignore", "raise"}:
        raise ValueError("errors must be 'ignore' or 'raise'")

    data_frame, data_status, data_error = _summary_data_frame(
        normalized,
        use_data=use_kind in {"data", "both"},
        data=data,
        cache_dir=cache_dir,
        overwrite=overwrite,
        timeout=timeout,
        retries=retries,
        data_loader=data_loader,
        errors=errors,
    )
    parsed_codebook, codebook_status, codebook_error = _summary_codebook(
        normalized,
        use_codebook=use_kind in {"codebook", "both"},
        codebook_source=codebook_source,
        cache_dir=cache_dir,
        overwrite=overwrite,
        source_base_url=source_base_url,
        timeout=timeout,
        retries=retries,
        opener=opener,
        errors=errors,
    )
    return _build_summary_frame(
        normalized,
        data_frame=data_frame,
        parsed_codebook=parsed_codebook,
        data_status=data_status,
        data_error=data_error,
        codebook_status=codebook_status,
        codebook_error=codebook_error,
    )


def public_table_manifest_url(component: str | None = None) -> str:
    """Return the CDC public table manifest URL."""

    if component is None:
        return f"{NHANES_SEARCH_BASE}/DataPage.aspx"
    component_name = _normalize_component(component)
    query = urlencode({"Component": component_name})
    return f"{NHANES_SEARCH_BASE}/DataPage.aspx?{query}"


def limited_access_manifest_url() -> str:
    """Return the CDC limited-access table manifest URL.

    This mirrors the listing used by R ``nhanesA::nhanesManifest("limitedaccess")``.
    The returned manifest is metadata-only; it does not provide public download
    URLs for restricted tables.
    """

    query = urlencode({"Component": "LimitedAccess"})
    return f"{NHANES_SEARCH_BASE}/DataPage.aspx?{query}"


def variable_manifest_url(component: str) -> str:
    """Return the CDC variable manifest URL for a component."""

    component_name = _normalize_component(component)
    query = urlencode({"Component": component_name})
    return f"{NHANES_SEARCH_BASE}/variablelist.aspx?{query}"


def parse_public_table_manifest(html: str) -> tuple[PublicTable, ...]:
    """Parse CDC public table manifest HTML into records."""

    records: list[PublicTable] = []
    for row in _records_from_html(html):
        table_name = _first(row, "docfile", "datafilename", "table")
        table_name = _extract_table_name(table_name)
        if not table_name:
            continue
        data_value = _first(row, "datafile", "dataurl", "datafilename")
        status = _table_status(row, data_value)
        data_url = _manifest_url_or_none(data_value)
        description = _first(row, "datafiledescription", "description")
        doc_url = _manifest_url_or_none(_first(row, "docurl"))
        records.append(
            PublicTable(
                table=table_name,
                description=description or None,
                component=_first(row, "component") or None,
                years=_first(row, "years") or _row_years(row),
                data_url=(
                    None
                    if status == "restricted"
                    else data_url or _fallback_url(table_name, ".XPT")
                ),
                doc_url=doc_url or _fallback_url(table_name, ".htm"),
                date_published=_first(row, "datepublished") or None,
                use_constraints=_first(row, "useconstraints") or None,
                status=status,
            )
        )
    return tuple(records)


def parse_limited_access_table_manifest(html: str) -> tuple[PublicTable, ...]:
    """Parse CDC limited-access manifest HTML into table records.

    The R reference exposes these rows through
    ``nhanesManifest("limitedaccess")``. NHANESPy returns the metadata with
    ``status="restricted"`` and without a ``data_url`` so users do not confuse
    the listing with public data access.
    """

    records: list[PublicTable] = []
    for row in _records_from_html(html):
        table_name = _first(row, "docfile", "datafilename", "table")
        table_name = _extract_table_name(table_name)
        if not table_name:
            continue
        published = _first(row, "datepublished")
        status = "withdrawn" if published.casefold() == "withdrawn" else "restricted"
        records.append(
            PublicTable(
                table=table_name,
                description=_first(row, "datafiledescription", "description")
                or None,
                component="LimitedAccess",
                years=_first(row, "years") or _row_years(row),
                data_url=None,
                doc_url=_manifest_url_or_none(_first(row, "docurl"))
                or _manifest_url_or_none(_first(row, "docfile")),
                date_published=published or None,
                use_constraints=_first(row, "useconstraints") or "RDC Only",
                status=status,
            )
        )
    return tuple(records)


def parse_variable_manifest(html: str) -> tuple[PublicVariable, ...]:
    """Parse CDC variable manifest HTML into records."""

    records: list[PublicVariable] = []
    for row in _records_from_html(html):
        name = _first(row, "variablename", "varname")
        table_name = _first(row, "datafilename", "table")
        if not name or not table_name:
            continue
        records.append(
            PublicVariable(
                name=name,
                description=_first(row, "variabledescription", "vardesc"),
                table=normalize_table_name(table_name),
                table_description=_first(row, "datafiledescription", "tabledesc")
                or None,
                begin_year=_int_or_none(_first(row, "beginyear")),
                end_year=_int_or_none(_first(row, "endyear")),
                component=_first(row, "component") or None,
                use_constraints=_first(row, "useconstraints") or None,
            )
        )
    return tuple(records)


def list_public_tables(
    *,
    component: str | None = None,
    year_start: int | str | None = None,
    year_stop: int | str | None = None,
    names_only: bool = False,
    cache_dir: str | Path | None = None,
    overwrite: bool = False,
    include_restricted: bool = False,
    include_withdrawn: bool = False,
    source_base_url: str | None = None,
    timeout: float | None = None,
    retries: int | None = None,
    opener: HtmlOpener | None = None,
) -> tuple[PublicTable, ...] | tuple[str, ...]:
    """Fetch, cache, parse, and filter the CDC public table manifest.

    This covers the table-listing portion of R
    ``nhanesA::nhanesTables``/``nhanesManifest``. NHANESPy returns structured
    :class:`PublicTable` records by default; set ``names_only=True`` for the R
    ``namesonly``-style tuple of table names.
    """

    start_year, stop_year = _validate_year_range(year_start, year_stop)

    html = _cached_manifest_text(
        public_table_manifest_url(component),
        cache_dir=cache_dir,
        overwrite=overwrite,
        source_base_url=source_base_url,
        timeout=timeout,
        retries=retries,
        opener=opener,
    )
    records = parse_public_table_manifest(html)
    filtered = tuple(
        record
        for record in records
        if _include_table_record(
            record,
            include_restricted=include_restricted,
            include_withdrawn=include_withdrawn,
        )
        and _table_matches_years(record, start_year=start_year, stop_year=stop_year)
    )
    if names_only:
        return tuple(sorted(record.table for record in filtered))
    return filtered


def list_limited_access_tables(
    *,
    cache_dir: str | Path | None = None,
    overwrite: bool = False,
    include_withdrawn: bool = False,
    source_base_url: str | None = None,
    timeout: float | None = None,
    retries: int | None = None,
    opener: HtmlOpener | None = None,
) -> tuple[PublicTable, ...]:
    """Fetch, cache, parse, and filter the CDC limited-access manifest.

    Returns
    -------
    tuple of PublicTable
        Restricted table metadata. ``data_url`` is always ``None`` because
        limited-access tables cannot be downloaded through the public CDC XPT
        paths.
    """

    html = _cached_manifest_text(
        limited_access_manifest_url(),
        cache_dir=cache_dir,
        overwrite=overwrite,
        source_base_url=source_base_url,
        timeout=timeout,
        retries=retries,
        opener=opener,
    )
    records = parse_limited_access_table_manifest(html)
    return tuple(
        record
        for record in records
        if _include_table_record(
            record,
            include_restricted=True,
            include_withdrawn=include_withdrawn,
        )
    )


def manifest(
    which: str = "public",
    *,
    component: str | None = None,
    cache_dir: str | Path | None = None,
    overwrite: bool = False,
    include_restricted: bool = False,
    include_withdrawn: bool = False,
    source_base_url: str | None = None,
    timeout: float | None = None,
    retries: int | None = None,
    opener: HtmlOpener | None = None,
) -> tuple[PublicTable, ...] | tuple[PublicVariable, ...]:
    """Return an NHANES manifest using an R ``nhanesManifest``-like selector.

    Parameters
    ----------
    which
        Manifest kind. Supported values are ``"public"``,
        ``"limitedaccess"``, and ``"variables"``. ``"limited_access"`` and
        ``"limited-access"`` are accepted as aliases.
    component
        Optional component filter for public table and variable manifests.
    cache_dir, overwrite, source_base_url, timeout, retries
        Cache and network controls. When omitted, package options are used.
    include_restricted
        Include RDC-only rows in public table and variable manifests. Ignored
        for limited-access manifests because all rows are restricted metadata.
    include_withdrawn
        Include withdrawn table rows where present.
    opener
        Injectable HTML opener used by tests.

    Returns
    -------
    tuple of PublicTable or tuple of PublicVariable
        Structured manifest records.

    Notes
    -----
    This is the Python counterpart to R ``nhanesA::nhanesManifest``. Limited
    access rows are listing metadata only; NHANESPy does not download
    restricted data.

    ``years`` is copied from CDC's listing. The listing CDC served in April
    2026 had scrambled rows (for example ``FSQ_F``, a 2009-2010 table, under
    2017-2020), which CDC has since corrected. Cached listings do not expire,
    so pass ``overwrite=True`` to replace an old copy.
    """

    kind = _normalize_manifest_kind(which)
    if kind == "public":
        return list_public_tables(
            component=component,
            cache_dir=cache_dir,
            overwrite=overwrite,
            include_restricted=include_restricted,
            include_withdrawn=include_withdrawn,
            source_base_url=source_base_url,
            timeout=timeout,
            retries=retries,
            opener=opener,
        )
    if kind == "limitedaccess":
        return list_limited_access_tables(
            cache_dir=cache_dir,
            overwrite=overwrite,
            include_withdrawn=include_withdrawn,
            source_base_url=source_base_url,
            timeout=timeout,
            retries=retries,
            opener=opener,
        )
    return list_public_variables(
        component=component,
        cache_dir=cache_dir,
        overwrite=overwrite,
        include_restricted=include_restricted,
        source_base_url=source_base_url,
        timeout=timeout,
        retries=retries,
        opener=opener,
    )


def search_public_tables(
    pattern: str,
    *,
    component: str | None = None,
    year_start: int | str | None = None,
    year_stop: int | str | None = None,
    names_only: bool = False,
    cache_dir: str | Path | None = None,
    overwrite: bool = False,
    ignore_case: bool = True,
    include_restricted: bool = False,
    include_withdrawn: bool = False,
    source_base_url: str | None = None,
    timeout: float | None = None,
    retries: int | None = None,
    opener: HtmlOpener | None = None,
) -> tuple[PublicTable, ...] | tuple[str, ...]:
    """Search CDC public table manifest records by table name or description.

    This is the Python counterpart to R ``nhanesSearchTableNames``. Matching is
    performed against table names and descriptions; use ``names_only=True`` for
    a tuple of matching table names.
    """

    needle = pattern if not ignore_case else pattern.casefold()
    tables = list_public_tables(
        component=component,
        year_start=year_start,
        year_stop=year_stop,
        cache_dir=cache_dir,
        overwrite=overwrite,
        include_restricted=include_restricted,
        include_withdrawn=include_withdrawn,
        source_base_url=source_base_url,
        timeout=timeout,
        retries=retries,
        opener=opener,
    )
    matches = tuple(
        record
        for record in tables
        if needle
        in _search_text(record.table, record.description, ignore_case=ignore_case)
    )
    if names_only:
        return tuple(sorted(record.table for record in matches))
    return matches


def list_public_variables(
    *,
    component: str | None = None,
    year_start: int | str | None = None,
    year_stop: int | str | None = None,
    names_only: bool = False,
    cache_dir: str | Path | None = None,
    overwrite: bool = False,
    include_restricted: bool = False,
    source_base_url: str | None = None,
    timeout: float | None = None,
    retries: int | None = None,
    opener: HtmlOpener | None = None,
) -> tuple[PublicVariable, ...] | tuple[str, ...]:
    """Fetch, cache, parse, and filter CDC variable manifests.

    This is the variable-listing counterpart to R ``nhanesManifest("variables")``.
    NHANESPy returns structured :class:`PublicVariable` records by default; set
    ``names_only=True`` for unique variable names.
    """

    start_year, stop_year = _validate_year_range(year_start, year_stop)

    components = (
        (_normalize_component(component),)
        if component is not None
        else tuple(dict.fromkeys(COMPONENT_ALIASES.values()))
    )
    records: list[PublicVariable] = []
    for component_name in components:
        html = _cached_manifest_text(
            variable_manifest_url(component_name),
            cache_dir=cache_dir,
            overwrite=overwrite,
            source_base_url=source_base_url,
            timeout=timeout,
            retries=retries,
            opener=opener,
        )
        records.extend(parse_variable_manifest(html))

    filtered = tuple(
        record
        for record in records
        if include_restricted
        or (record.use_constraints or "").casefold() != "rdc only"
        if _variable_matches_years(
            record,
            start_year=start_year,
            stop_year=stop_year,
        )
    )
    if names_only:
        return tuple(sorted({record.name for record in filtered}))
    return filtered


def search_public_variables(
    search_terms: str | Sequence[str],
    *,
    exclude_terms: str | Sequence[str] | None = None,
    component: str | None = None,
    year_start: int | str | None = None,
    year_stop: int | str | None = None,
    table_names_only: bool = False,
    cache_dir: str | Path | None = None,
    overwrite: bool = False,
    ignore_case: bool = True,
    include_restricted: bool = False,
    source_base_url: str | None = None,
    timeout: float | None = None,
    retries: int | None = None,
    opener: HtmlOpener | None = None,
) -> tuple[PublicVariable, ...] | tuple[str, ...]:
    """Search CDC variable manifests by variable name or description.

    This is the Python counterpart to R ``nhanesSearch``. Matching variables
    must contain at least one ``search_terms`` value and none of the
    ``exclude_terms`` values. Set ``table_names_only=True`` for the R
    ``namesonly`` behavior.
    """

    include = _term_tuple(search_terms, ignore_case=ignore_case)
    exclude = _term_tuple(exclude_terms, ignore_case=ignore_case)
    variables = list_public_variables(
        component=component,
        year_start=year_start,
        year_stop=year_stop,
        cache_dir=cache_dir,
        overwrite=overwrite,
        include_restricted=include_restricted,
        source_base_url=source_base_url,
        timeout=timeout,
        retries=retries,
        opener=opener,
    )
    matches: list[PublicVariable] = []
    for variable in variables:
        text = _search_text(
            variable.name,
            variable.description,
            variable.table,
            variable.table_description,
            ignore_case=ignore_case,
        )
        if include and not any(term in text for term in include):
            continue
        if exclude and any(term in text for term in exclude):
            continue
        matches.append(variable)
    if table_names_only:
        return tuple(sorted({record.table for record in matches}))
    return tuple(matches)


def search_public_variable_names(
    varname: str,
    *,
    component: str | None = None,
    year_start: int | str | None = None,
    year_stop: int | str | None = None,
    names_only: bool = True,
    cache_dir: str | Path | None = None,
    overwrite: bool = False,
    ignore_case: bool = True,
    include_restricted: bool = False,
    source_base_url: str | None = None,
    timeout: float | None = None,
    retries: int | None = None,
    opener: HtmlOpener | None = None,
) -> tuple[PublicVariable, ...] | tuple[str, ...]:
    """Find tables that contain an exact public variable name.

    This mirrors the useful behavior of R ``nhanesSearchVarName`` while using
    typed records by default when ``names_only=False``. The default
    ``names_only=True`` returns the matching table names, matching the R
    default.
    """

    target = varname.strip()
    if not target:
        raise ValueError("NHANES variable name is required")
    if ignore_case:
        target = target.casefold()
    matches = tuple(
        variable
        for variable in list_public_variables(
            component=component,
            year_start=year_start,
            year_stop=year_stop,
            cache_dir=cache_dir,
            overwrite=overwrite,
            include_restricted=include_restricted,
            source_base_url=source_base_url,
            timeout=timeout,
            retries=retries,
            opener=opener,
        )
        if (variable.name.casefold() if ignore_case else variable.name) == target
    )
    if names_only:
        return tuple(sorted({record.table for record in matches}))
    return matches


def public_table_variables(
    table_name: str,
    *,
    component: str | None = None,
    names_only: bool = False,
    cache_dir: str | Path | None = None,
    overwrite: bool = False,
    include_restricted: bool = False,
    source_base_url: str | None = None,
    timeout: float | None = None,
    retries: int | None = None,
    opener: HtmlOpener | None = None,
) -> tuple[PublicVariable, ...] | tuple[str, ...]:
    """Return CDC manifest variables for one public table.

    This is the Python counterpart to R ``nhanesTableVars``. Structured
    variable records are returned by default; set ``names_only=True`` for the R
    ``namesonly``-style tuple of variable names.
    """

    table_name = normalize_table_name(table_name)
    variables = tuple(
        variable
        for variable in list_public_variables(
            component=component,
            cache_dir=cache_dir,
            overwrite=overwrite,
            include_restricted=include_restricted,
            source_base_url=source_base_url,
            timeout=timeout,
            retries=retries,
            opener=opener,
        )
        if variable.table == table_name
    )
    if names_only:
        return tuple(variable.name for variable in variables)
    return variables


def _cached_manifest_text(
    url: str,
    *,
    cache_dir: str | Path | None,
    overwrite: bool,
    source_base_url: str | None,
    timeout: float | None,
    retries: int | None,
    opener: HtmlOpener | None,
) -> str:
    kwargs = {
        "cache_dir": cache_dir,
        "overwrite": overwrite,
        "source_base_url": source_base_url,
        "timeout": timeout,
        "retries": retries,
    }
    if opener is not None:
        kwargs["opener"] = opener
    record = cache_html_document(url, **kwargs)
    return read_cached_html(record)


def _records_from_html(html: str) -> tuple[dict[str, str], ...]:
    parser = _HtmlTableParser()
    parser.feed(html)
    records: list[dict[str, str]] = []
    for table_rows in parser.tables:
        if len(table_rows) < 2:
            continue
        headers = [_normalize_header(cell) for cell in table_rows[0]]
        if not any(headers):
            continue
        for cells in table_rows[1:]:
            row = {
                header: cells[index]
                for index, header in enumerate(headers)
                if header and index < len(cells)
            }
            if row:
                records.append(row)
    return tuple(records)


def _normalize_component(component: str) -> str:
    cleaned = component.strip().upper()
    if not cleaned:
        raise ValueError("NHANES component is required")
    try:
        return COMPONENT_ALIASES[cleaned]
    except KeyError:
        matches = {
            value
            for key, value in COMPONENT_ALIASES.items()
            if key.startswith(cleaned) or value.upper().startswith(cleaned)
        }
        if len(matches) == 1:
            return matches.pop()
        raise ValueError(f"Unknown NHANES component: {component}") from None


def _normalize_manifest_kind(which: str) -> str:
    cleaned = re.sub(r"[^a-z]", "", which.casefold())
    aliases = {
        "public": "public",
        "limitedaccess": "limitedaccess",
        "variables": "variables",
        "variable": "variables",
    }
    try:
        return aliases[cleaned]
    except KeyError as exc:
        raise ValueError(
            "Unknown NHANES manifest kind; expected 'public', "
            "'limitedaccess', or 'variables'"
        ) from exc


def _normalize_summary_use(use: str) -> str:
    cleaned = use.strip().casefold()
    if cleaned not in {"data", "codebook", "both"}:
        raise ValueError("use must be one of 'data', 'codebook', or 'both'")
    return cleaned


def _summary_data_frame(
    table_name: str,
    *,
    use_data: bool,
    data: pd.DataFrame | None,
    cache_dir: str | Path | None,
    overwrite: bool,
    timeout: float | None,
    retries: int | None,
    data_loader: object | None,
    errors: str,
) -> tuple[pd.DataFrame | None, str, str | None]:
    if not use_data:
        return None, "not_requested", None
    if data is not None:
        return data, "provided", None
    try:
        loader = data_loader or table
        loaded = loader(
            table_name,
            cache_dir=cache_dir,
            overwrite=overwrite,
            timeout=timeout,
            retries=retries,
        )
    except Exception as exc:
        if errors == "raise":
            raise
        return None, "error", str(exc)
    return loaded, "loaded", None


def _summary_codebook(
    table_name: str,
    *,
    use_codebook: bool,
    codebook_source: object | None,
    cache_dir: str | Path | None,
    overwrite: bool,
    source_base_url: str | None,
    timeout: float | None,
    retries: int | None,
    opener: HtmlOpener | None,
    errors: str,
) -> tuple[object | None, str, str | None]:
    if not use_codebook:
        return None, "not_requested", None
    if codebook_source is not None:
        return codebook_source, "provided", None
    try:
        from nhanespy.metadata.codebook import codebook

        kwargs: dict[str, object] = {
            "cache_dir": cache_dir,
            "overwrite": overwrite,
            "source_base_url": source_base_url,
            "timeout": timeout,
            "retries": retries,
        }
        if opener is not None:
            kwargs["opener"] = opener
        parsed = codebook(table_name, **kwargs)
    except Exception as exc:
        if errors == "raise":
            raise
        return None, "error", str(exc)
    return parsed, "loaded", None


def _build_summary_frame(
    table_name: str,
    *,
    data_frame: pd.DataFrame | None,
    parsed_codebook: object | None,
    data_status: str,
    data_error: str | None,
    codebook_status: str,
    codebook_error: str | None,
) -> pd.DataFrame:
    codebook_variables = {
        variable.name: variable
        for variable in getattr(parsed_codebook, "variables", ()) or ()
    }
    names = list(data_frame.columns) if data_frame is not None else []
    for name in codebook_variables:
        if name not in names:
            names.append(name)
    if not names:
        names = [None]

    rows: list[dict[str, object]] = []
    row_count = len(data_frame) if data_frame is not None else None
    for name in names:
        series = (
            data_frame[name]
            if data_frame is not None and name in data_frame
            else None
        )
        variable = codebook_variables.get(name) if name is not None else None
        rows.append(
            {
                "table": table_name,
                "variable": name,
                "row_count": row_count,
                "in_data": series is not None,
                "in_codebook": variable is not None,
                "non_missing_count": int(series.notna().sum())
                if series is not None
                else None,
                "missing_count": int(series.isna().sum())
                if series is not None
                else None,
                "dtype": str(series.dtype) if series is not None else None,
                "description": getattr(variable, "description", None),
                "sas_label": getattr(variable, "sas_label", None),
                "english_text": getattr(variable, "english_text", None),
                "target": getattr(variable, "target", None),
                "code_row_count": len(getattr(variable, "code_rows", ()) or ())
                if variable is not None
                else None,
                "source_url": getattr(parsed_codebook, "source_url", None),
                "cache_path": str(getattr(parsed_codebook, "cache_path", "") or "")
                or None,
                "data_status": data_status,
                "codebook_status": codebook_status,
                "data_error": data_error,
                "codebook_error": codebook_error,
            }
        )
    return pd.DataFrame(rows)


def _clean_cell(value: str) -> str:
    return re.sub(r"\s+", " ", value.replace("\xa0", " ")).strip()


def _normalize_header(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.casefold())


def _first(row: dict[str, str], *keys: str) -> str:
    for key in keys:
        value = row.get(key, "")
        if value:
            return value
    return ""


def _extract_table_name(value: str) -> str:
    value = value.strip()
    value = re.sub(r"\s+Doc$", "", value, flags=re.IGNORECASE)
    value = Path(value).name if "/" in value else value
    value = value.removesuffix(".XPT").removesuffix(".xpt")
    value = value.removesuffix(".HTM").removesuffix(".htm")
    return normalize_table_name(value) if value else ""


def _manifest_url_or_none(value: str) -> str | None:
    value = value.strip()
    if not value or value.casefold() == "rdc only":
        return None
    if value.startswith(("http://", "https://", "/Nchs/", "/nchs/")):
        return normalize_nhanes_url(value)
    return None


def _fallback_url(table_name: str, extension: str) -> str | None:
    try:
        if extension.casefold() == ".xpt":
            return table_file_url(table_name)
        return table_document_url(table_name)
    except ValueError:
        return None


def _row_years(row: dict[str, str]) -> str | None:
    begin = _first(row, "beginyear")
    end = _first(row, "endyear")
    if begin and end:
        return f"{begin}-{end}"
    return None


def _table_status(row: dict[str, str], data_value: str) -> str:
    published = _first(row, "datepublished")
    constraints = _first(row, "useconstraints")
    if published.casefold() == "withdrawn":
        return "withdrawn"
    if data_value.casefold() == "rdc only" or constraints.casefold() == "rdc only":
        return "restricted"
    return "available"


def _include_table_record(
    record: PublicTable,
    *,
    include_restricted: bool,
    include_withdrawn: bool,
) -> bool:
    if record.status == "restricted" and not include_restricted:
        return False
    if record.status == "withdrawn" and not include_withdrawn:
        return False
    return True


def _validate_year_range(
    year_start: int | str | None,
    year_stop: int | str | None,
) -> tuple[int | None, int | None]:
    start = _year_or_none(year_start, label="year_start")
    stop = _year_or_none(year_stop, label="year_stop")
    if start is not None and start < 1999:
        raise ValueError("year_start must be 1999 or later")
    if stop is not None and stop < 1999:
        raise ValueError("year_stop must be 1999 or later")
    if start is not None and stop is not None and start > stop:
        raise ValueError("year_start cannot be after year_stop")
    return start, stop


def _year_or_none(value: int | str | None, *, label: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, str) and value.strip().upper() in {"P", "Y", "NNYFS"}:
        if value.strip().upper() == "P":
            return 2017
        return 2012
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a four-digit year") from exc


def _table_matches_years(
    record: PublicTable,
    *,
    start_year: int | None,
    stop_year: int | None,
) -> bool:
    begin, end = _years_span(record.years)
    if begin is None and end is None:
        try:
            cycle = cycle_for_table(record.table)
        except ValueError:
            pass
        else:
            begin, end = cycle.start_year, cycle.end_year
    return _span_overlaps(begin, end, start_year=start_year, stop_year=stop_year)


def _variable_matches_years(
    record: PublicVariable,
    *,
    start_year: int | None,
    stop_year: int | None,
) -> bool:
    return _span_overlaps(
        record.begin_year,
        record.end_year,
        start_year=start_year,
        stop_year=stop_year,
    )


def _span_overlaps(
    begin: int | None,
    end: int | None,
    *,
    start_year: int | None,
    stop_year: int | None,
) -> bool:
    if start_year is None and stop_year is None:
        return True
    if begin is None and end is None:
        return True
    begin = begin if begin is not None else end
    end = end if end is not None else begin
    assert begin is not None
    assert end is not None
    if start_year is not None and end < start_year:
        return False
    if stop_year is not None and begin > stop_year:
        return False
    return True


def _years_span(value: str | None) -> tuple[int | None, int | None]:
    if value is None:
        return None, None
    years = [int(match) for match in re.findall(r"\d{4}", value)]
    if not years:
        return None, None
    if len(years) == 1:
        return years[0], years[0]
    return years[0], years[-1]


def _search_text(
    *parts: str | None,
    ignore_case: bool,
) -> str:
    text = " ".join(part or "" for part in parts)
    return text.casefold() if ignore_case else text


def _term_tuple(
    terms: str | Sequence[str] | None,
    *,
    ignore_case: bool,
) -> tuple[str, ...]:
    if terms is None:
        return ()
    if isinstance(terms, str):
        values = (terms,)
    else:
        values = tuple(terms)
    cleaned = tuple(term.strip() for term in values if term.strip())
    if ignore_case:
        return tuple(term.casefold() for term in cleaned)
    return cleaned


def _int_or_none(value: str) -> int | None:
    try:
        return int(value)
    except ValueError:
        return None


__all__ = [
    "PublicTable",
    "PublicVariable",
    "limited_access_manifest_url",
    "list_limited_access_tables",
    "list_public_tables",
    "list_public_variables",
    "manifest",
    "normalize_table_name",
    "parse_limited_access_table_manifest",
    "parse_public_table_manifest",
    "parse_variable_manifest",
    "public_table_manifest_url",
    "public_table_variables",
    "search_public_variable_names",
    "search_public_tables",
    "search_public_variables",
    "survey_year_for_table",
    "table",
    "table_document_url",
    "table_file_url",
    "table_summary",
    "variable_manifest_url",
]
