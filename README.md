# NHANESPy

NHANESPy is a Python package (beta) for working with data from the
National Health and Nutrition Examination Survey (NHANES).

The project aims to make NHANES data easier to access, explore, clean, merge,
and prepare for analysis in Python workflows built around pandas, Jupyter, and
scikit-learn.

NHANESPy is independent open-source software. It is not affiliated with or
endorsed by CDC, NCHS, or NHANES.

## Documentation

Early Markdown documentation now lives in:

```text
docs/
```

Start with:

- `docs/index.md`
- `docs/getting-started.md`
- `docs/quickstart.md`

## Development Status

NHANESPy is a beta package (v0.1.0): the public API is usable but may still
change before 1.0. Implemented capabilities include raw public table access by
name, CDC manifest/codebook parsing with cache-backed downloads, metadata
search, label translation and special-code cleaning, table-key join diagnostics
and participant-level dataset building, R `nhanesA`-parity codebook /
translation / table-summary APIs, cross-cycle dataset builders and derived
features, exploration/summary tooling, reproducible run manifests, and a
`nhanespy.doctor()` diagnostic. The default suite has 300+ fixture-based tests.

The top-level API is the stable surface; cross-cycle and exploration helpers are
exposed through their submodules and marked experimental.

## Examples

Start with the curated notebook path:

```text
notebooks/README.md
notebooks/01_quickstart.ipynb
```

The notebooks are organized by capability rather than development phase:
quickstart, public table access, metadata/codebooks, safe participant joins,
cross-cycle harmonization, recipe dataset building, and exploration/quality
checks.

For a scriptable metadata/cache example that runs without live network access:

```bash
uv run python examples/phase2_metadata_workflow.py
```

These examples demonstrate loading the generated metadata bundle, parsing
cached CDC-style codebook HTML fixtures, inspecting documentation cache records,
triggering table-key diagnostics, and printing `nhanespy.doctor()` output.

Raw public NHANES tables can also be loaded by table name:

```python
import nhanespy as nh

demo = nh.table("DEMO_J")
tables = nh.search_public_tables("BMX")
variables = nh.public_table_variables("DEMO_J", component="DEMO")
```

This path loads raw public XPT files. Label translation, missing-code cleaning,
and safe dataset merging remain separate metadata-driven steps.

Install notebook dependencies and start JupyterLab with:

```bash
uv sync --extra notebook
uv run jupyter lab
```

## Development

The preferred project tool is `uv`.

Run the default test and lint checks with:

```bash
uv run pytest
uv run ruff check .
```

The default test suite uses local fixtures and does not require live CDC access
or an R installation. Optional parity notes live in `tests/PARITY.md`.
