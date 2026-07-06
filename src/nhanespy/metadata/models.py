"""Metadata data structures used by NHANESPy."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType


@dataclass(frozen=True, slots=True)
class SourceSnapshotMetadata:
    """Describe the source used to create a metadata bundle.

    Parameters
    ----------
    snapshot_id
        Stable identifier for the metadata source snapshot.
    source_kind
        Source type, such as ``"cdc-docs"`` or ``"nhanes-snapshot"``.
    source_url
        Base URL or local path used to build the snapshot.
    collection_date
        Optional source collection date when known.
    source_version
        Optional version from a generated source bundle.
    generated_at
        Timestamp or date when the NHANESPy metadata bundle was generated.
    description
        Optional human-readable note about the snapshot.
    """

    snapshot_id: str
    source_kind: str
    source_url: str
    collection_date: str | None = None
    source_version: str | None = None
    generated_at: str | None = None
    description: str | None = None


@dataclass(frozen=True, slots=True)
class TableKeyMetadata:
    """Describe the intended key columns for an NHANES table.

    Parameters
    ----------
    key_columns
        Column names that identify rows, or best describe the intended key.
    is_unique
        Whether the key has been verified to uniquely identify rows.
    seqn_is_unique
        Whether ``SEQN`` alone has been verified unique for this table.
    supports_person_join
        Whether the table can be safely joined into a person-level dataset.
    notes
        Optional caveat for long-format or non-person-level tables.
    """

    key_columns: tuple[str, ...]
    is_unique: bool | None = None
    seqn_is_unique: bool | None = None
    supports_person_join: bool | None = None
    notes: str | None = None

    def __post_init__(self) -> None:
        """Freeze key-column inputs and require at least one key column."""

        key_columns = tuple(column.strip() for column in self.key_columns if column)
        if not key_columns:
            raise ValueError("At least one table key column is required")
        object.__setattr__(self, "key_columns", key_columns)

    @property
    def uses_seqn(self) -> bool:
        """Return whether the key includes the participant identifier."""

        return "SEQN" in self.key_columns

    @property
    def is_person_level_join_safe(self) -> bool:
        """Return whether this key supports one-row-per-``SEQN`` joins."""

        return (
            self.key_columns == ("SEQN",)
            and self.is_unique is not False
            and self.seqn_is_unique is not False
            and self.supports_person_join is not False
        )


@dataclass(frozen=True, slots=True)
class IngestionStatusMetadata:
    """Describe source or cache status for one table-processing stage.

    Parameters
    ----------
    table_name
        NHANES table name the status applies to.
    stage
        Processing stage, such as ``"docs"``, ``"metadata"``, or ``"xpt"``.
    status
        Stage status, such as ``"available"``, ``"cached"``, or ``"failed"``.
    message
        Optional diagnostic detail.
    checked_at
        Optional timestamp or date when this status was recorded.
    source_url
        Optional source URL checked for this stage.
    """

    table_name: str
    stage: str
    status: str
    message: str | None = None
    checked_at: str | None = None
    source_url: str | None = None


@dataclass(frozen=True, slots=True)
class ValueLabelMetadata:
    """Describe one code-to-label mapping from an NHANES codebook."""

    code: object
    label: str


@dataclass(frozen=True, slots=True)
class MissingCodeMetadata:
    """Describe one special code and how NHANESPy should treat it.

    Parameters
    ----------
    code
        Raw code from the NHANES codebook.
    meaning
        Interpreted meaning, such as ``"Refused"`` or ``"Missing"``.
    source_label
        Original codebook label when it differs from ``meaning``.
    action
        Cleaning action. Initial supported convention uses values such as
        ``"missing"``, ``"unknown"``, ``"censored"``, ``"interval"``, and
        ``"categorical"``.
    """

    code: object
    meaning: str
    source_label: str | None = None
    action: str = "missing"


@dataclass(frozen=True, slots=True)
class CycleMetadata:
    """Describe an NHANES survey cycle.

    Parameters
    ----------
    name
        Human-readable survey cycle label, such as ``"2017-2018"``.
    start_year
        First year in the survey cycle.
    end_year
        Final year in the survey cycle.
    suffix
        CDC file suffix used for the cycle, such as ``"J"``.
    cycle_id
        Optional stable cycle identifier for persisted metadata.
    """

    name: str
    start_year: int
    end_year: int
    suffix: str
    cycle_id: str | None = None


@dataclass(frozen=True, slots=True)
class TableMetadata:
    """Describe an NHANES data table.

    Parameters
    ----------
    name
        NHANES table name, such as ``"DEMO_J"``.
    description
        Human-readable table description.
    component
        NHANES component name, such as ``"Demographics"``.
    cycle
        Survey cycle metadata.
    file_url
        Source XPT file URL.
    table_id
        Optional stable table identifier for persisted metadata.
    doc_url
        CDC documentation/codebook page URL.
    use_constraints
        CDC or snapshot use-constraint value when known.
    source_snapshot
        Source snapshot used to create this table metadata.
    table_key
        Intended key metadata for safe joins.
    ingestion_status
        Stage status records for source/cache diagnostics.
    """

    name: str
    description: str
    component: str
    cycle: CycleMetadata
    file_url: str
    table_id: str | None = None
    doc_url: str | None = None
    use_constraints: str | None = None
    source_snapshot: SourceSnapshotMetadata | None = None
    table_key: TableKeyMetadata | None = None
    ingestion_status: tuple[IngestionStatusMetadata, ...] = field(
        default_factory=tuple
    )

    def __post_init__(self) -> None:
        """Freeze status records after dataclass initialization."""

        object.__setattr__(self, "ingestion_status", tuple(self.ingestion_status))


@dataclass(frozen=True, slots=True)
class VariableMetadata:
    """Describe an NHANES variable.

    Parameters
    ----------
    name
        NHANES variable name, such as ``"RIDAGEYR"``.
    description
        Human-readable variable description.
    table
        Source NHANES table metadata.
    data_type
        Coarse variable type, such as ``"numeric"`` or ``"categorical"``.
    unit
        Optional measurement unit.
    labels
        Optional mapping from encoded values to human-readable labels.
    missing_codes
        Optional mapping from encoded missing-value codes to meanings.
    variable_id
        Optional stable variable identifier for persisted metadata.
    sas_label
        SAS label from the codebook when available.
    english_text
        Codebook English text when available.
    target
        Codebook target population when available.
    source_variable_order
        One-based variable order from the source table documentation.
    value_labels
        Source-aware code-to-label records. ``labels`` remains available as a
        convenience mapping for existing cleaning code.
    missing_code_actions
        Source-aware special-code records. ``missing_codes`` remains available
        as a convenience mapping for existing cleaning code.
    """

    name: str
    description: str
    table: TableMetadata
    data_type: str
    unit: str | None = None
    labels: Mapping[object, str] = field(default_factory=dict)
    missing_codes: Mapping[object, str] = field(default_factory=dict)
    variable_id: str | None = None
    sas_label: str | None = None
    english_text: str | None = None
    target: str | None = None
    source_variable_order: int | None = None
    value_labels: tuple[ValueLabelMetadata, ...] = field(default_factory=tuple)
    missing_code_actions: tuple[MissingCodeMetadata, ...] = field(
        default_factory=tuple
    )

    def __post_init__(self) -> None:
        """Freeze mutable inputs and keep convenience mappings synchronized."""

        value_labels = tuple(self.value_labels)
        if not value_labels and self.labels:
            value_labels = tuple(
                ValueLabelMetadata(code=code, label=label)
                for code, label in self.labels.items()
            )

        labels = dict(self.labels)
        if not labels and value_labels:
            labels = {record.code: record.label for record in value_labels}

        missing_code_actions = tuple(self.missing_code_actions)
        if not missing_code_actions and self.missing_codes:
            missing_code_actions = tuple(
                MissingCodeMetadata(code=code, meaning=meaning)
                for code, meaning in self.missing_codes.items()
            )

        missing_codes = dict(self.missing_codes)
        if not missing_codes and missing_code_actions:
            missing_codes = {
                record.code: record.meaning for record in missing_code_actions
            }

        object.__setattr__(self, "labels", MappingProxyType(labels))
        object.__setattr__(
            self,
            "missing_codes",
            MappingProxyType(missing_codes),
        )
        object.__setattr__(self, "value_labels", value_labels)
        object.__setattr__(self, "missing_code_actions", missing_code_actions)

    @property
    def component(self) -> str:
        """Return the NHANES component for this variable.

        Returns
        -------
        str
            The component inherited from the source table.
        """

        return self.table.component

    @property
    def cycles(self) -> tuple[str, ...]:
        """Return the survey cycles where this prototype variable is available.

        Returns
        -------
        tuple of str
            Survey cycle names known to the prototype metadata catalog.
        """

        return (self.table.cycle.name,)
