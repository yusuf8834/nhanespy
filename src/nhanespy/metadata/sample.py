"""Sample metadata records for the Phase 1 prototype."""

from __future__ import annotations

from .models import (
    CycleMetadata,
    MissingCodeMetadata,
    SourceSnapshotMetadata,
    TableKeyMetadata,
    TableMetadata,
    ValueLabelMetadata,
    VariableMetadata,
)

SOURCE_CDC_2017_2018_SAMPLE = SourceSnapshotMetadata(
    snapshot_id="cdc-2017-2018-phase1-sample",
    source_kind="cdc-docs",
    source_url="https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/",
    generated_at="2026-04-22",
    description=(
        "Phase 1 sample metadata seeded from CDC documentation pages for "
        "DEMO_J, BMX_J, and TCHOL_J."
    ),
)

PERSON_LEVEL_SEQN_KEY = TableKeyMetadata(
    key_columns=("SEQN",),
    is_unique=True,
    seqn_is_unique=True,
    supports_person_join=True,
    notes="Person-level table expected to be safe for one-row-per-SEQN joins.",
)

CYCLE_2017_2018 = CycleMetadata(
    name="2017-2018",
    start_year=2017,
    end_year=2018,
    suffix="J",
    cycle_id="2017-2018",
)

DEMO_J = TableMetadata(
    name="DEMO_J",
    description="Demographic Variables and Sample Weights",
    component="Demographics",
    cycle=CYCLE_2017_2018,
    file_url="https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/DEMO_J.XPT",
    table_id="DEMO_J",
    doc_url="https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/DEMO_J.htm",
    use_constraints="None",
    source_snapshot=SOURCE_CDC_2017_2018_SAMPLE,
    table_key=PERSON_LEVEL_SEQN_KEY,
)

BMX_J = TableMetadata(
    name="BMX_J",
    description="Body Measures",
    component="Examination",
    cycle=CYCLE_2017_2018,
    file_url="https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/BMX_J.XPT",
    table_id="BMX_J",
    doc_url="https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/BMX_J.htm",
    use_constraints="None",
    source_snapshot=SOURCE_CDC_2017_2018_SAMPLE,
    table_key=PERSON_LEVEL_SEQN_KEY,
)

TCHOL_J = TableMetadata(
    name="TCHOL_J",
    description="Cholesterol - Total",
    component="Laboratory",
    cycle=CYCLE_2017_2018,
    file_url="https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/TCHOL_J.XPT",
    table_id="TCHOL_J",
    doc_url="https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/TCHOL_J.htm",
    use_constraints="None",
    source_snapshot=SOURCE_CDC_2017_2018_SAMPLE,
    table_key=PERSON_LEVEL_SEQN_KEY,
)

SAMPLE_VARIABLES: tuple[VariableMetadata, ...] = (
    VariableMetadata(
        name="SEQN",
        description="Respondent sequence number",
        table=DEMO_J,
        data_type="identifier",
        variable_id="DEMO_J.SEQN",
        sas_label="Respondent sequence number",
        english_text="Respondent sequence number.",
        target="Both males and females 0 YEARS - 150 YEARS",
        source_variable_order=1,
    ),
    VariableMetadata(
        name="RIDAGEYR",
        description="Age in years at screening",
        table=DEMO_J,
        data_type="numeric",
        unit="years",
        variable_id="DEMO_J.RIDAGEYR",
        sas_label="Age in years at screening",
        english_text="Age in years at screening",
        target="Both males and females 0 YEARS - 150 YEARS",
        source_variable_order=5,
    ),
    VariableMetadata(
        name="RIAGENDR",
        description="Gender",
        table=DEMO_J,
        data_type="categorical",
        variable_id="DEMO_J.RIAGENDR",
        sas_label="Gender",
        english_text="Gender of the participant.",
        target="Both males and females 0 YEARS - 150 YEARS",
        source_variable_order=4,
        value_labels=(
            ValueLabelMetadata(code=1, label="Male"),
            ValueLabelMetadata(code=2, label="Female"),
        ),
        missing_code_actions=(
            MissingCodeMetadata(
                code=".",
                meaning="Missing",
                source_label="Missing",
                action="missing",
            ),
        ),
    ),
    VariableMetadata(
        name="BMXBMI",
        description="Body Mass Index (kg/m**2)",
        table=BMX_J,
        data_type="numeric",
        unit="kg/m2",
        variable_id="BMX_J.BMXBMI",
        sas_label="Body Mass Index (kg/m**2)",
        english_text="Body Mass Index (kg/m**2)",
        target="Both males and females 2 YEARS - 150 YEARS",
        source_variable_order=11,
        missing_code_actions=(
            MissingCodeMetadata(
                code=".",
                meaning="Missing",
                source_label="Missing",
                action="missing",
            ),
        ),
    ),
    VariableMetadata(
        name="LBXTC",
        description="Total cholesterol (mg/dL)",
        table=TCHOL_J,
        data_type="numeric",
        unit="mg/dL",
        variable_id="TCHOL_J.LBXTC",
        sas_label="Total Cholesterol (mg/dL)",
        english_text="Total Cholesterol (mg/dL)",
        target="Both males and females 6 YEARS - 150 YEARS",
        source_variable_order=2,
        missing_code_actions=(
            MissingCodeMetadata(
                code=".",
                meaning="Missing",
                source_label="Missing",
                action="missing",
            ),
        ),
    ),
)
