"""Offline Phase 2 metadata, cache, diagnostics, and parity workflow.

Run from the repository root:

    uv run python examples/phase2_metadata_workflow.py

The script uses only local fixtures. It does not download from CDC.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import nhanespy as nh  # noqa: E402
from nhanespy.cache import cached_doc_path, ensure_cache_stage_dir  # noqa: E402
from nhanespy.dataset import DatasetBuildError, build_dataset  # noqa: E402
from nhanespy.download import CachedHtmlDocument  # noqa: E402
from nhanespy.metadata import (  # noqa: E402
    load_catalog_json,
    parse_cached_codebook,
)

FIXTURES = ROOT / "tests" / "fixtures"
EXAMPLE_CACHE = ROOT / ".cache" / "nhanespy" / "examples" / "phase2"


def show_generated_metadata() -> None:
    """Load generated metadata and print compact search/table examples."""

    catalog = load_catalog_json(
        FIXTURES / "metadata" / "generated_sample_metadata.json"
    )
    print("Generated metadata")
    print(f"  Tables: {[table.name for table in catalog.tables]}")
    cholesterol_matches = [v.name for v in catalog.search_variables("cholesterol")]
    print(f"  Cholesterol search: {cholesterol_matches}")

    gender = catalog.get_variable("RIAGENDR")
    print(f"  RIAGENDR labels: {dict(gender.labels)}")
    print(f"  RIAGENDR missing codes: {dict(gender.missing_codes)}")


def show_docs_cache_parsing() -> None:
    """Copy a fixture doc into cache and parse it through cached-record API."""

    cache_dir = EXAMPLE_CACHE
    shutil.rmtree(cache_dir, ignore_errors=True)
    docs_dir = ensure_cache_stage_dir("docs", cache_dir)
    source_url = (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/DEMO_J.htm"
    )
    cache_path = cached_doc_path(source_url, cache_dir)
    cache_path.write_text(
        (FIXTURES / "docs" / "DEMO_J.htm").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    record = CachedHtmlDocument(
        source_url=source_url,
        cache_path=cache_path,
        metadata_path=docs_dir / f"{cache_path.name}.json",
        fetched_at=None,
        status_code=None,
        from_cache=True,
    )
    parsed = parse_cached_codebook(record, table_name="DEMO_J")

    print("\nCached docs parsing")
    print(f"  Cache path: {record.cache_path}")
    print(f"  Table: {parsed.name} - {parsed.description}")
    print(f"  Variables: {[variable.name for variable in parsed.variables]}")


def show_join_diagnostics() -> None:
    """Build a safe fixture dataset and show an unsafe join diagnostic."""

    catalog = load_catalog_json(
        FIXTURES / "metadata" / "generated_sample_metadata.json"
    )
    frames = {
        "DEMO_J": pd.DataFrame(
            {
                "SEQN": [1.0, 2.0],
                "RIDAGEYR": [42.0, 35.0],
                "RIAGENDR": [1.0, 2.0],
            }
        ),
        "BMX_J": pd.DataFrame({"SEQN": [1.0, 1.0], "BMXBMI": [25.1, 31.2]}),
    }

    def table_loader(table, **_kwargs):
        return frames[table.name]

    safe = build_dataset(
        ["RIDAGEYR", "RIAGENDR"],
        catalog=catalog,
        table_loader=table_loader,
    )
    print("\nDataset diagnostics")
    print("  Safe dataset:")
    print(safe.to_string(index=False))

    try:
        build_dataset("BMXBMI", catalog=catalog, table_loader=table_loader)
    except DatasetBuildError as exc:
        print(f"  Expected unsafe join diagnostic: {exc}")


def show_doctor() -> None:
    """Print a stable doctor summary."""

    catalog = load_catalog_json(
        FIXTURES / "metadata" / "generated_sample_metadata.json"
    )
    cache_dir = EXAMPLE_CACHE
    print("\nDoctor")
    nh.doctor(cache_dir=cache_dir, catalog=catalog, print_report=True)


def main() -> None:
    """Run the offline Phase 2 example workflow."""

    print(f"NHANESPy {nh.__version__} Phase 2 metadata workflow")
    show_generated_metadata()
    show_docs_cache_parsing()
    show_join_diagnostics()
    show_doctor()


if __name__ == "__main__":
    main()
