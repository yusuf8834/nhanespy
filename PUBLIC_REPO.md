# Public Package Repository Workflow

This repository is the curated public package repo for NHANESPy. It is exported
from the private development monorepo with:

```bash
uv run python scripts/export_package_repo.py --init-git
```

The public package repo intentionally contains only package-facing source,
tests, docs, examples, notebooks, packaging metadata, and release files.
Private planning files, paper manuscripts, paper analyses, generated model/data
artifacts, local caches, and internal review material are not exported.

## After Each Export

Run these checks from the package repo root:

```bash
uv lock
uv run ruff check src tests examples/*.py
uv run python -m pytest tests -q
uv build
```

The package repo is local/private until a remote is added and pushed. Do not
make the private development monorepo public.
