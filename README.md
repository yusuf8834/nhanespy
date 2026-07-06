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

Start with the Phase 1 notebook:

```text
notebooks/phase1_minimal_workflow.ipynb
```

It demonstrates metadata search, offline dataset building, cleaning labels and
missing codes, and an optional live CDC download cell.

For Phase 2 metadata/cache examples that run without live network access:

```text
notebooks/phase2_metadata_workflow.ipynb
```

The same workflow is also available as a script for quick automated checks:

```bash
uv run python examples/phase2_metadata_workflow.py
```

These examples demonstrate loading the generated metadata bundle, parsing
cached CDC-style codebook HTML fixtures, inspecting documentation cache records,
triggering table-key diagnostics, and printing `nhanespy.doctor()` output.

Further notebooks cover later capabilities: R `nhanesA`-parity codebook,
translation, and table-summary APIs (`notebooks/phase_4_step_*`), cross-cycle
dataset builders (`notebooks/phase_6_step_*`), and exploration/summary tools
(`notebooks/phase_7_step_*`).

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
