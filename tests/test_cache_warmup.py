"""Tests for selected public-table cache warm-up helpers."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from nhanespy.cache import cached_xpt_path
from nhanespy.dataset import CrossSectionalRecipe, RecipeVariable
from nhanespy.download import (
    cache_warmup_execute,
    cache_warmup_plan,
    table_file_url,
)


def test_cache_warmup_plan_builds_dry_run_rows_for_selected_tables(
    tmp_path: Path,
) -> None:
    plan = cache_warmup_plan("DEMO_J", cache_dir=tmp_path)

    assert plan["table"].tolist() == ["DEMO_J"]
    assert plan.loc[0, "cycle_id"] == "2017-2018"
    assert plan.loc[0, "url"].endswith("/DEMO_J.XPT")
    assert plan.loc[0, "cache_path"].endswith("DEMO_J.XPT")
    assert plan.loc[0, "status"] == "planned"
    assert plan.loc[0, "action"] == "download"
    assert bool(plan.loc[0, "dry_run"]) is True


def test_cache_warmup_plan_marks_existing_cache_file(
    tmp_path: Path,
) -> None:
    url = table_file_url("DEMO_J")
    cached = cached_xpt_path(url, cache_dir=tmp_path)
    cached.write_bytes(b"fixture")

    plan = cache_warmup_plan("DEMO_J", cache_dir=tmp_path)

    assert plan.loc[0, "status"] == "cached"
    assert plan.loc[0, "action"] == "skipped"


def test_cache_warmup_plan_expands_source_families_and_cycles(
    tmp_path: Path,
) -> None:
    plan = cache_warmup_plan(
        source_families=["DEMO", "BMX"],
        cycles=["2017-2018", "2013-2014"],
        cache_dir=tmp_path,
    )

    assert plan["table"].tolist() == ["DEMO_J", "DEMO_H", "BMX_J", "BMX_H"]


def test_cache_warmup_plan_extracts_recipe_source_tables(
    tmp_path: Path,
) -> None:
    recipe = CrossSectionalRecipe(
        name="fixture",
        cycles=("2017-2018",),
        variables=(
            RecipeVariable(
                "age_years",
                source_family="DEMO",
                source_variable="RIDAGEYR",
            ),
        ),
    )

    plan = cache_warmup_plan(recipe=recipe, cache_dir=tmp_path)

    assert plan["table"].tolist() == ["DEMO_J"]


def test_cache_warmup_plan_uses_resolver_evidence(tmp_path: Path) -> None:
    def resolver(table_name: str) -> dict[str, object]:
        return {
            "data_url": f"https://mirror.example/{table_name}.XPT",
            "component": "Demographics",
            "status": "available",
        }

    plan = cache_warmup_plan("DEMO_J", cache_dir=tmp_path, resolver=resolver)

    assert plan.loc[0, "url"] == "https://mirror.example/DEMO_J.XPT"
    assert plan.loc[0, "component"] == "Demographics"
    assert plan.loc[0, "status"] == "planned"


def test_cache_warmup_plan_rejects_unbounded_selection() -> None:
    with pytest.raises(ValueError, match="Select tables"):
        cache_warmup_plan()


def test_cache_warmup_execute_uses_injectable_downloader(tmp_path: Path) -> None:
    plan = cache_warmup_plan("DEMO_J", cache_dir=tmp_path)
    calls: list[str] = []

    def downloader(url: str, cache_path: Path) -> Path:
        calls.append(url)
        cache_path.write_bytes(b"fixture")
        return cache_path

    result = cache_warmup_execute(plan, downloader=downloader)

    assert calls == [plan.loc[0, "url"]]
    assert result.loc[0, "status"] == "cached"
    assert result.loc[0, "action"] == "downloaded"
    assert bool(result.loc[0, "dry_run"]) is False
    assert Path(result.loc[0, "cache_path"]).exists()


def test_cache_warmup_execute_records_downloader_errors(tmp_path: Path) -> None:
    plan = cache_warmup_plan("DEMO_J", cache_dir=tmp_path)

    def downloader(url: str, cache_path: Path) -> Path:
        del url, cache_path
        raise RuntimeError("network disabled")

    result = cache_warmup_execute(plan, downloader=downloader)

    assert result.loc[0, "status"] == "error"
    assert result.loc[0, "action"] == "failed"
    assert "network disabled" in result.loc[0, "error"]


def test_cache_warmup_execute_requires_plan_columns() -> None:
    with pytest.raises(KeyError, match="cache_path"):
        cache_warmup_execute(pd.DataFrame({"table": ["DEMO_J"]}))
