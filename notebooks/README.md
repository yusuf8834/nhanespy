# NHANESPy Notebooks

These notebooks are the public, capability-oriented learning path for
NHANESPy. They avoid internal roadmap labels so filenames remain stable as the
implementation evolves.

Recommended order:

- `01_quickstart.ipynb` - package orientation, public discovery, fixture-backed
  joins, cleaning, and fingerprints.
- `02_public_table_access.ipynb` - live CDC public-table discovery, variable
  lookup, and table loading.
- `03_metadata_and_codebooks.ipynb` - metadata lookup, codebook table shape, and
  the conservative metadata-backed dataset builder.
- `04_safe_participant_joins.ipynb` - one-row-per-participant checks and join
  diagnostics.
- `05_cross_cycle_harmonization.ipynb` - cycle parsing, explicit mapping
  records, and repeated cross-sectional participant builds.
- `06_recipe_dataset_building.ipynb` - inspectable cross-sectional recipes,
  derived features, fingerprints, and export frames.
- `07_exploration_and_quality_checks.ipynb` - missingness, special-code, value
  distribution, numeric, and cycle-readiness summaries.

Most notebooks use small in-memory fixture data so they are quick to run.
`02_public_table_access.ipynb` intentionally uses live CDC public data and may
require network access on first run.

Historical development notebooks are kept only in the private monorepo under
`.devtools/archive/notebooks/package-phase-history/` and are not exported to
the public package repository.
