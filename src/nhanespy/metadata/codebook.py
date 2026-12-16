"""Parse cached NHANES codebook HTML into metadata bundle records."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Protocol

import pandas as pd

from .catalog import MetadataCatalog
from .serialization import catalog_from_json

# Codebook value descriptions that mark a non-response code. Keys are in the
# normalized form produced by ``_normalize_description`` (casefolded, curly
# apostrophes straightened, whitespace collapsed, trailing punctuation removed).
# These codes are treated as missing for every variable.
MISSING_ACTION_LABELS = {
    "don't know": "missing",
    "don't know/not sure": "missing",
    "dont know": "missing",
    "missing": "missing",
    "refuse": "missing",
    "refused": "missing",
    "sp refused": "missing",
}

# Descriptions meaning "no value could be measured or derived". They are only
# treated as missing for numeric variables (codebooks with a "Range of Values"
# row), where a code such as 888 would otherwise be read as a measurement. In
# coded variables, such as exam comment or tooth-status codes, they are real
# categories and are kept. This mirrors R ``nhanesA``, which only cleanses
# special codes in variables with a "Range of Values" row.
NOT_ASCERTAINED_LABELS = frozenset(
    {
        "calculation cannot be determined",
        "can not assess",
        "can not be assessed",
        "cannot assess",
        "cannot be assessed",
        "could not assess",
        "could not determine",
        "could not interpret",
        "could not obtain",
        "unable to determine",
    }
)

RANGE_OF_VALUES_LABEL = "range of values"


@dataclass(frozen=True, slots=True)
class ParsedCodebookVariable:
    """Variable metadata parsed from a CDC codebook section."""

    name: str
    description: str
    sas_label: str | None = None
    english_text: str | None = None
    target: str | None = None
    code_rows: tuple[dict[str, str], ...] = field(default_factory=tuple)


@dataclass(frozen=True, slots=True)
class ParsedCodebookTable:
    """Table metadata parsed from a CDC documentation/codebook page.

    ``description`` is CDC's table title, such as "Blood Pressure" for
    ``BPX_C``.
    """

    name: str
    description: str
    variables: tuple[ParsedCodebookVariable, ...]
    source_url: str | None = None
    cache_path: Path | None = None


class CachedHtmlRecord(Protocol):
    """Minimal cached HTML record interface required by the parser."""

    cache_path: Path


_VARIABLE_NAME_FIELD = "Variable Name"


@dataclass(slots=True)
class _VariableBuilder:
    name: str
    description: str
    anchor: str | None = None
    fields: dict[str, str] = field(default_factory=dict)
    tables: list[list[dict[str, str]]] = field(default_factory=list)

    @property
    def is_marked_variable(self) -> bool:
        """Whether the section carries CDC variable-section markup."""

        return self.anchor is not None or _VARIABLE_NAME_FIELD in self.fields


class _CodebookHtmlParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title: str | None = None
        self.h1: str | None = None
        self.plain_headings: list[str] = []
        self.variables: list[_VariableBuilder] = []
        self._tag_stack: list[str] = []
        self._capture_heading: str | None = None
        self._heading_parts: list[str] = []
        self._heading_anchor: str | None = None
        self._capture_dt = False
        self._capture_dd = False
        self._current_dt: str | None = None
        self._text_parts: list[str] = []
        self._current_variable: _VariableBuilder | None = None
        self._in_table = False
        self._current_table: list[list[dict[str, str]]] | None = None
        self._current_row: list[dict[str, str]] | None = None
        self._current_cell_name: str | None = None
        self._current_cell_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self._tag_stack.append(tag)
        if tag in {"title", "h1", "h3"}:
            self._capture_heading = tag
            self._heading_parts = []
            self._heading_anchor = _attr(attrs, "id") if tag == "h3" else None
        elif tag == "a" and self._capture_heading == "h3":
            # Older CDC pages mark variable sections as <h3><a name="VAR">.
            if self._heading_anchor is None:
                self._heading_anchor = _attr(attrs, "name") or _attr(attrs, "id")
        elif tag == "dt" and self._current_variable is not None:
            self._capture_dt = True
            self._text_parts = []
        elif tag == "dd" and self._current_variable is not None:
            self._capture_dd = True
            self._text_parts = []
        elif tag == "table" and self._current_variable is not None:
            self._in_table = True
            self._current_table = []
        elif tag == "tr" and self._in_table:
            self._current_row = []
        elif tag in {"th", "td"} and self._in_table:
            self._current_cell_name = tag
            self._current_cell_parts = []

    def handle_endtag(self, tag: str) -> None:
        if tag == self._capture_heading:
            self._finish_heading(tag)
        elif tag == "dt" and self._capture_dt:
            self._current_dt = _clean_text(" ".join(self._text_parts)).rstrip(":")
            self._capture_dt = False
        elif tag == "dd" and self._capture_dd:
            if self._current_variable is not None and self._current_dt:
                self._current_variable.fields[self._current_dt] = _clean_text(
                    " ".join(self._text_parts)
                )
            self._capture_dd = False
            self._current_dt = None
        elif tag in {"th", "td"} and self._current_cell_name == tag:
            if self._current_row is not None:
                self._current_row.append(
                    {
                        "kind": tag,
                        "text": _clean_text(" ".join(self._current_cell_parts)),
                    }
                )
            self._current_cell_name = None
            self._current_cell_parts = []
        elif tag == "tr" and self._current_row is not None:
            if self._current_table is not None and any(
                cell["text"] for cell in self._current_row
            ):
                self._current_table.append(self._current_row)
            self._current_row = None
        elif tag == "table" and self._in_table:
            if (
                self._current_variable is not None
                and self._current_table is not None
                and self._current_table
            ):
                self._current_variable.tables.append(self._current_table)
            self._in_table = False
            self._current_table = None

        if self._tag_stack and self._tag_stack[-1] == tag:
            self._tag_stack.pop()

    def handle_data(self, data: str) -> None:
        if self._capture_heading:
            self._heading_parts.append(data)
        if self._capture_dt or self._capture_dd:
            self._text_parts.append(data)
        if self._current_cell_name:
            self._current_cell_parts.append(data)

    def _finish_heading(self, tag: str) -> None:
        text = _clean_text(" ".join(self._heading_parts))
        if tag == "title":
            self.title = text or self.title
        elif tag == "h1":
            self.h1 = text or self.h1
        elif tag == "h3":
            if self._heading_anchor is None:
                self.plain_headings.append(text)
            parsed = _split_variable_heading(text)
            if parsed is None and self._heading_anchor is not None:
                parsed = (self._heading_anchor, text)
            if parsed is not None:
                variable = _VariableBuilder(*parsed, anchor=self._heading_anchor)
                self.variables.append(variable)
                self._current_variable = variable
            else:
                self._current_variable = None
        self._capture_heading = None
        self._heading_parts = []
        self._heading_anchor = None

    def table_description(self, table_name: str) -> str | None:
        """Return the table description from the page's title heading.

        CDC pages put the survey name in ``<h1>``, the bare table name in
        ``<title>``, and the description in an unanchored ``<h3>`` that ends
        with the table name in parentheses, such as "Blood Pressure (BPX_C)".
        The name's case varies ("Cholesterol - Total & HDL (l13_b)").
        """

        for name in (table_name, self.title):
            if not name:
                continue
            suffix = f"({name.strip()})".casefold()
            for heading in self.plain_headings:
                if heading.casefold().endswith(suffix):
                    description = heading[: heading.rindex("(")].strip()
                    if description:
                        return description
        return None

    def variable_sections(self) -> list[_VariableBuilder]:
        """Return the ``<h3>`` sections that describe variables.

        CDC codebook pages mark each variable section with an anchor on its
        heading (``<h3 id="VAR">`` or ``<h3><a name="VAR">``) and list a
        "Variable Name" entry under it. Other ``<h3>`` headings, such as the
        page title "Smoking - Cigarette Use (P_SMQ)", have neither. When no
        heading on the page carries that markup (minimal hand-written HTML),
        every "NAME - description" heading is kept, as before.
        """

        marked = [item for item in self.variables if item.is_marked_variable]
        return marked if marked else list(self.variables)


def _clean_text(value: str) -> str:
    return " ".join(value.split()).strip()


def _attr(attrs: list[tuple[str, str | None]], name: str) -> str | None:
    for key, value in attrs:
        if key == name and value and value.strip():
            return value.strip()
    return None


def _split_variable_heading(text: str) -> tuple[str, str] | None:
    if " - " in text:
        name, description = text.split(" - ", 1)
    elif "-" in text:
        name, description = text.split("-", 1)
    else:
        return None

    name = name.strip()
    description = description.strip()
    if not name:
        return None
    return name, description


def _rows_from_table(table: list[list[dict[str, str]]]) -> tuple[dict[str, str], ...]:
    if not table:
        return ()

    headers = [cell["text"] for cell in table[0] if cell["kind"] == "th"]
    data_rows = table[1:] if headers else table
    if not headers and data_rows:
        headers = [f"column_{index + 1}" for index in range(len(data_rows[0]))]

    rows: list[dict[str, str]] = []
    for row in data_rows:
        values = [cell["text"] for cell in row]
        if not any(values):
            continue
        rows.append(
            {
                headers[index]: value
                for index, value in enumerate(values)
                if index < len(headers)
            }
        )
    return tuple(rows)


def parse_codebook_html(
    html: str,
    *,
    table_name: str,
    source_url: str | None = None,
    cache_path: str | Path | None = None,
) -> ParsedCodebookTable:
    """Parse one CDC table documentation/codebook HTML document.

    Parameters
    ----------
    html
        HTML text from a cached CDC documentation/codebook page.
    table_name
        NHANES table name represented by the document.
    source_url
        Optional source documentation URL used to retrieve the HTML.
    cache_path
        Optional local cache path for the HTML.

    Returns
    -------
    ParsedCodebookTable
        Parsed table description and variable codebook records.

    Notes
    -----
    This parser targets CDC-style NHANES codebook pages and is currently used
    for fixture-backed generated metadata. A ``<h3>`` heading is a variable
    section when it is anchored (``<h3 id="VAR">`` or ``<h3><a name="VAR">``)
    or its section has a "Variable Name" entry; other headings, such as the
    page title "Smoking - Cigarette Use (P_SMQ)", are skipped. HTML in which no
    heading carries such markup falls back to treating every
    ``"NAME - description"`` heading as a variable.

    The table description is the page's title heading without the table name:
    "Smoking - Cigarette Use" for ``P_SMQ``. CDC's ``<h1>`` is the survey name
    on every codebook page, so it is used only when the page has no title
    heading, followed by ``<title>`` and then ``table_name``.

    The parser does not fetch documents itself; use
    :func:`nhanespy.download.cache_table_document` first when working with
    live CDC pages.

    Examples
    --------
    >>> from nhanespy.metadata import parse_codebook_html
    >>> html = "<h1>Demo</h1><h3>RIAGENDR - Gender</h3>"
    >>> parse_codebook_html(html, table_name="DEMO_J").variables[0].name
    'RIAGENDR'
    """

    parser = _CodebookHtmlParser()
    parser.feed(html)

    variables = tuple(
        ParsedCodebookVariable(
            name=variable.name,
            description=variable.description,
            sas_label=variable.fields.get("SAS Label"),
            english_text=variable.fields.get("English Text"),
            target=variable.fields.get("Target"),
            code_rows=(
                _rows_from_table(variable.tables[0]) if variable.tables else ()
            ),
        )
        for variable in parser.variable_sections()
    )
    description = (
        parser.table_description(table_name)
        or parser.h1
        or parser.title
        or table_name
    )
    return ParsedCodebookTable(
        name=table_name,
        description=description,
        variables=variables,
        source_url=source_url,
        cache_path=Path(cache_path) if cache_path is not None else None,
    )


def parse_cached_codebook(
    record: CachedHtmlRecord,
    *,
    table_name: str,
) -> ParsedCodebookTable:
    """Parse a cached documentation/codebook page.

    Parameters
    ----------
    record
        Cached HTML record from the documentation cache layer.
    table_name
        NHANES table name represented by the cached page.

    Returns
    -------
    ParsedCodebookTable
        Parsed table and variable metadata.

    Examples
    --------
    ``record`` can be any object with a ``cache_path`` attribute, including the
    records returned by ``nhanespy.download.cache_table_document``.
    """

    return parse_codebook_html(
        record.cache_path.read_text(encoding="utf-8"),
        table_name=table_name,
        source_url=getattr(record, "source_url", None),
        cache_path=record.cache_path,
    )


def codebook(
    table_name: str,
    *,
    variable: str | None = None,
    as_dataframe: bool = False,
    cache_dir: str | Path | None = None,
    overwrite: bool = False,
    source_base_url: str | None = None,
    timeout: float | None = None,
    retries: int | None = None,
    opener: object | None = None,
) -> ParsedCodebookTable | ParsedCodebookVariable | pd.DataFrame:
    """Fetch, cache, and parse a public NHANES table codebook.

    Parameters
    ----------
    table_name
        NHANES table name, such as ``"DEMO_J"``.
    variable
        Optional variable name. When supplied, return only that variable's
        codebook record.
    as_dataframe
        Return a tidy pandas DataFrame instead of parsed dataclasses.
    cache_dir, overwrite, source_base_url, timeout, retries
        Cache and network controls. When omitted, package options are used.
    opener
        Injectable HTML opener used by tests.

    Returns
    -------
    ParsedCodebookTable, ParsedCodebookVariable, or pandas.DataFrame
        Parsed table codebook, selected variable codebook, or flattened rows.

    Notes
    -----
    This is the Python counterpart to R ``nhanesA::nhanesCodebook``.
    NHANESPy keeps parsed dataclasses as the default return shape and offers
    ``as_dataframe=True`` for tabular browsing.
    """

    from nhanespy.download.docs import cache_html_document, read_cached_html
    from nhanespy.download.tables import normalize_table_name, table_document_url

    normalized = normalize_table_name(table_name)
    kwargs: dict[str, object] = {
        "cache_dir": cache_dir,
        "overwrite": overwrite,
        "source_base_url": source_base_url,
        "timeout": timeout,
        "retries": retries,
    }
    if opener is not None:
        kwargs["opener"] = opener
    record = cache_html_document(table_document_url(normalized), **kwargs)
    parsed = parse_codebook_html(
        read_cached_html(record),
        table_name=normalized,
        source_url=record.source_url,
        cache_path=record.cache_path,
    )
    return _format_codebook_result(
        parsed,
        variable=variable,
        as_dataframe=as_dataframe,
    )


def codebook_from_url(
    url: str,
    *,
    table_name: str | None = None,
    variable: str | None = None,
    as_dataframe: bool = False,
    cache_dir: str | Path | None = None,
    overwrite: bool = False,
    source_base_url: str | None = None,
    timeout: float | None = None,
    retries: int | None = None,
    opener: object | None = None,
) -> ParsedCodebookTable | ParsedCodebookVariable | pd.DataFrame:
    """Fetch, cache, and parse a codebook from a documentation URL.

    Parameters
    ----------
    url
        Absolute CDC documentation URL or an NHANES ``/Nchs/`` path.
    table_name
        Optional table name. If omitted, NHANESPy infers it from the URL
        basename.
    variable
        Optional variable name. When supplied, return only that variable's
        codebook record.
    as_dataframe
        Return a tidy pandas DataFrame instead of parsed dataclasses.

    Notes
    -----
    This is the Python counterpart to R ``nhanesA::nhanesCodebookFromURL``.
    """

    from nhanespy.download.docs import cache_html_document, read_cached_html
    from nhanespy.download.tables import normalize_table_name

    normalized = normalize_table_name(table_name or _table_name_from_url(url))
    kwargs: dict[str, object] = {
        "cache_dir": cache_dir,
        "overwrite": overwrite,
        "source_base_url": source_base_url,
        "timeout": timeout,
        "retries": retries,
    }
    if opener is not None:
        kwargs["opener"] = opener
    record = cache_html_document(url, **kwargs)
    parsed = parse_codebook_html(
        read_cached_html(record),
        table_name=normalized,
        source_url=record.source_url,
        cache_path=record.cache_path,
    )
    return _format_codebook_result(
        parsed,
        variable=variable,
        as_dataframe=as_dataframe,
    )


def codebook_to_dataframe(
    parsed: ParsedCodebookTable | ParsedCodebookVariable,
) -> pd.DataFrame:
    """Convert parsed codebook records to a tidy pandas DataFrame.

    Parameters
    ----------
    parsed
        Parsed table or variable codebook record.

    Returns
    -------
    pandas.DataFrame
        One row per code/value row where present, or one metadata-only row for
        variables without value rows.
    """

    if isinstance(parsed, ParsedCodebookVariable):
        table_name = None
        table_description = None
        source_url = None
        cache_path = None
        variables = (parsed,)
    else:
        table_name = parsed.name
        table_description = parsed.description
        source_url = parsed.source_url
        cache_path = str(parsed.cache_path) if parsed.cache_path else None
        variables = parsed.variables

    rows: list[dict[str, object]] = []
    for variable in variables:
        base = {
            "table": table_name,
            "table_description": table_description,
            "variable": variable.name,
            "description": variable.description,
            "sas_label": variable.sas_label,
            "english_text": variable.english_text,
            "target": variable.target,
            "source_url": source_url,
            "cache_path": cache_path,
        }
        if not variable.code_rows:
            rows.append({**base, "code_or_value": None, "value_description": None})
            continue
        for code_row in variable.code_rows:
            rows.append(
                {
                    **base,
                    "code_or_value": _code_row_value(code_row),
                    "value_description": _code_row_description(code_row),
                    "raw_code_row": code_row,
                }
            )
    return pd.DataFrame(rows)


def _format_codebook_result(
    parsed: ParsedCodebookTable,
    *,
    variable: str | None,
    as_dataframe: bool,
) -> ParsedCodebookTable | ParsedCodebookVariable | pd.DataFrame:
    selected: ParsedCodebookTable | ParsedCodebookVariable
    if variable is None:
        selected = parsed
    else:
        variable_key = variable.strip().casefold()
        for item in parsed.variables:
            if item.name.casefold() == variable_key:
                selected = item
                break
        else:
            raise ValueError(
                f"Variable {variable!r} was not found in codebook {parsed.name!r}"
            )
    if as_dataframe:
        return codebook_to_dataframe(selected)
    return selected


def _table_name_from_url(url: str) -> str:
    basename = Path(url.split("?", 1)[0]).name
    if not basename:
        raise ValueError("Could not infer NHANES table name from URL")
    return basename.removesuffix(".htm").removesuffix(".HTM")


def _code_row_value(row: dict[str, str]) -> str | None:
    return row.get("Code or Value") or row.get("Code.or.Value") or row.get("Code")


def _code_row_description(row: dict[str, str]) -> str | None:
    return (
        row.get("Value Description")
        or row.get("Value.Description")
        or row.get("Description")
    )


def _looks_numeric(value: str) -> bool:
    try:
        float(value)
    except ValueError:
        return False
    return True


def _coerce_code(value: str) -> object:
    stripped = value.strip()
    if not _looks_numeric(stripped):
        return stripped

    numeric = float(stripped)
    if numeric.is_integer():
        return int(numeric)
    return numeric


def _normalize_description(description: str) -> str:
    text = (
        description.replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u02bc", "'")
        .replace("`", "'")
    )
    text = " ".join(text.split()).casefold()
    text = text.replace(" / ", "/").replace("/ ", "/").replace(" /", "/")
    return text.strip(" .?!:;,")


def _has_range_of_values(rows: tuple[dict[str, str], ...]) -> bool:
    return any(
        _normalize_description(_code_row_description(row) or "")
        == RANGE_OF_VALUES_LABEL
        for row in rows
    )


def _special_code_action(description: str, *, numeric: bool = False) -> str | None:
    """Return the cleaning action implied by a codebook value description.

    ``numeric`` is ``True`` for variables whose codebook has a
    "Range of Values" row. Non-response descriptions ("Refused",
    "Don't know", ...) always map to ``"missing"``; not-ascertained
    descriptions ("Could not obtain", "Cannot be assessed", ...) only do so for
    numeric variables. Everything else, including top codes such as
    "80 years or older" and legitimate answers such as "Since birth", maps to
    ``None``.
    """

    normalized = _normalize_description(description)
    action = MISSING_ACTION_LABELS.get(normalized)
    if action is not None:
        return action
    if numeric and normalized in NOT_ASCERTAINED_LABELS:
        return "missing"
    return None


def _value_labels(
    rows: tuple[dict[str, str], ...],
) -> tuple[dict[str, object], ...]:
    numeric = _has_range_of_values(rows)
    labels: list[dict[str, object]] = []
    for row in rows:
        value = _code_row_value(row)
        description = _code_row_description(row)
        if not value or not description:
            continue
        if _normalize_description(description) == RANGE_OF_VALUES_LABEL:
            continue
        if _special_code_action(description, numeric=numeric):
            continue
        labels.append({"code": _coerce_code(value), "label": description})
    return tuple(labels)


def _missing_codes(
    rows: tuple[dict[str, str], ...],
) -> tuple[dict[str, object], ...]:
    numeric = _has_range_of_values(rows)
    missing: list[dict[str, object]] = []
    for row in rows:
        value = _code_row_value(row)
        description = _code_row_description(row)
        if not value or not description:
            continue
        action = _special_code_action(description, numeric=numeric)
        if action is None:
            continue
        missing.append(
            {
                "code": _coerce_code(value),
                "meaning": description,
                "source_label": description,
                "action": action,
            }
        )
    return tuple(missing)


def _infer_data_type(variable: ParsedCodebookVariable) -> str:
    if variable.name == "SEQN":
        return "identifier"
    if _value_labels(variable.code_rows):
        return "categorical"
    return "numeric"


def _infer_unit(variable: ParsedCodebookVariable) -> str | None:
    text = " ".join(
        item
        for item in (
            variable.sas_label,
            variable.english_text,
            variable.description,
        )
        if item
    )
    if "mg/dL" in text:
        return "mg/dL"
    if "kg/m**2" in text or "kg/m2" in text:
        return "kg/m2"
    if "Age in years" in text or "age in years" in text:
        return "years"
    return None


def build_metadata_bundle(
    parsed_tables: list[ParsedCodebookTable],
    *,
    cycle: dict[str, object],
    table_sources: dict[str, dict[str, str]],
    snapshot_id: str,
    source_kind: str = "cached-cdc-docs",
    source_url: str = "",
    generated_at: str | None = None,
) -> dict[str, Any]:
    """Build a JSON-compatible metadata bundle from parsed codebook tables.

    Parameters
    ----------
    parsed_tables
        Parsed codebook tables.
    cycle
        Cycle record with ``cycle_id``, ``name``, ``start_year``, ``end_year``,
        and ``suffix`` fields.
    table_sources
        Mapping from table name to source URLs. Expected keys per table are
        ``file_url`` and ``doc_url``.
    snapshot_id
        Source snapshot identifier to record in generated metadata.
    source_kind
        Source kind label.
    source_url
        Base source URL or path used for generation.
    generated_at
        Optional generation timestamp. Defaults to current UTC time.

    Returns
    -------
    dict
        JSON-compatible metadata bundle loadable by
        :func:`nhanespy.metadata.catalog_from_json`.
    """

    timestamp = generated_at or datetime.now(timezone.utc).isoformat()
    bundle: dict[str, Any] = {
        "source_snapshots": [
            {
                "snapshot_id": snapshot_id,
                "source_kind": source_kind,
                "source_url": source_url,
                "generated_at": timestamp,
                "description": "Generated sample-table metadata from cached CDC docs.",
            }
        ],
        "cycles": [cycle],
        "tables": [],
        "variables": [],
        "ingestion_status": [],
    }

    cycle_name = str(cycle["name"])
    seen_variables: set[str] = set()
    for table in parsed_tables:
        source = table_sources[table.name]
        bundle["tables"].append(
            {
                "table_id": table.name,
                "name": table.name,
                "description": table.description,
                "component": source["component"],
                "cycle": cycle_name,
                "file_url": source["file_url"],
                "doc_url": source["doc_url"],
                "use_constraints": source.get("use_constraints", "None"),
                "source_snapshot_id": snapshot_id,
                "table_key": {
                    "key_columns": ["SEQN"],
                    "is_unique": True,
                    "seqn_is_unique": True,
                    "supports_person_join": True,
                    "notes": "Generated Phase 2 sample table key hint.",
                },
            }
        )
        bundle["ingestion_status"].append(
            {
                "table_name": table.name,
                "stage": "metadata",
                "status": "generated",
                "checked_at": timestamp,
                "source_url": source["doc_url"],
            }
        )

        for index, variable in enumerate(table.variables, start=1):
            if variable.name in seen_variables:
                continue
            seen_variables.add(variable.name)
            bundle["variables"].append(
                {
                    "variable_id": f"{table.name}.{variable.name}",
                    "name": variable.name,
                    "description": variable.sas_label or variable.description,
                    "table": table.name,
                    "data_type": _infer_data_type(variable),
                    "unit": _infer_unit(variable),
                    "sas_label": variable.sas_label,
                    "english_text": variable.english_text,
                    "target": variable.target,
                    "source_variable_order": index,
                    "value_labels": list(_value_labels(variable.code_rows)),
                    "missing_codes": list(_missing_codes(variable.code_rows)),
                }
            )
    return bundle


def catalog_from_generated_bundle(bundle: dict[str, Any]) -> MetadataCatalog:
    """Build a metadata catalog from a generated bundle.

    Parameters
    ----------
    bundle
        JSON-compatible generated metadata bundle.

    Returns
    -------
    MetadataCatalog
        Catalog with the same lookup/search API as the default catalog.
    """

    return catalog_from_json(bundle)


def write_metadata_bundle(bundle: dict[str, Any], path: str | Path) -> Path:
    """Write a generated metadata bundle as stable JSON.

    Parameters
    ----------
    bundle
        JSON-compatible metadata bundle.
    path
        Destination JSON path.

    Returns
    -------
    pathlib.Path
        Path that was written.
    """

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(bundle, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return destination


__all__ = [
    "ParsedCodebookTable",
    "ParsedCodebookVariable",
    "build_metadata_bundle",
    "catalog_from_generated_bundle",
    "codebook",
    "codebook_from_url",
    "codebook_to_dataframe",
    "parse_cached_codebook",
    "parse_codebook_html",
    "write_metadata_bundle",
]
