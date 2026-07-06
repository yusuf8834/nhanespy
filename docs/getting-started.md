# Getting Started

This page gets you from a repo checkout to your first successful NHANESPy use.

## What You Need

- Python 3.10 or newer
- the project dependencies installed in a local environment

The repository currently prefers `uv` for environment management. If `uv` is
available on your machine, the usual setup is:

```bash
uv sync --group dev
```

If you are working from an existing checked-out repo that already has a local
environment, use that environment instead.

## First Import

```python
import nhanespy as nh
```

Top-level public helpers currently include:

- `nh.table`
- `nh.search_public_tables`
- `nh.search_public_variables`
- `nh.public_table_variables`
- `nh.get`
- `nh.build_dataset`
- `nh.decode_labels`
- `nh.clean`
- `nh.doctor`

## First Successful Result

The easiest first success is loading a public NHANES table by name:

```python
import nhanespy as nh

demo = nh.table("DEMO_J")
print(demo.shape)
print(demo.columns[:10])
```

This loads the raw public `DEMO_J` XPT file into a pandas DataFrame.

## What Happens Behind The Scenes

- NHANESPy resolves the table name into a CDC source URL.
- The source file is downloaded and cached locally.
- The XPT file is parsed into pandas.

At this stage, the result is raw table data, not a fully harmonized or fully
translated analysis-ready dataset.

## Where To Go Next

- Read the [Quickstart](quickstart.md) for a small end-to-end workflow.
- Read [Public Table Access](guides/public-table-access.md) for the raw-table
  path.
- Read [Dataset Building](guides/dataset-building.md) for the metadata-backed
  one-cycle builder.

