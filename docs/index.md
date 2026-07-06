# NHANESPy Docs

NHANESPy is a Python package for working with data from the National Health and
Nutrition Examination Survey (NHANES).

The package is aimed at pandas-first workflows. It currently helps with:

- loading raw public NHANES tables by table name
- searching public tables and variables from CDC manifests
- building small one-cycle datasets from metadata-backed variables
- cleaning labels and missing codes when metadata is available
- diagnosing cache and metadata state during development

NHANESPy is still early-stage. Some parts of the package are already useful,
while other parts are intentionally narrow or still planned. These docs are
written to help you succeed with what works now and understand the limits
clearly.

## Start Here

- [Getting Started](getting-started.md)
- [Quickstart](quickstart.md)

## Concepts

- [NHANES Data Model](concepts/nhanes-data-model.md)
- [Raw vs Cleaned Data](concepts/raw-vs-cleaned.md)
- [Safe Joins](concepts/safe-joins.md)
- [Repeated Cross-Sectional Data](concepts/repeated-cross-sectional.md)

## Guides

- [Public Table Access](guides/public-table-access.md)
- [Dataset Building](guides/dataset-building.md)
- [Cross-Cycle Trends](guides/cross-cycle-trends.md)
- [Survey Weights](guides/survey-weights.md)

## Current Status

Today, the strongest package path is raw public table access:

```python
import nhanespy as nh

demo = nh.table("DEMO_J")
tables = nh.search_public_tables("BMX")
variables = nh.public_table_variables("DEMO_J", component="DEMO")
```

The metadata-backed dataset builder also exists, but it is still intentionally
limited to one cycle at a time and one-row-per-`SEQN` joinable tables.

