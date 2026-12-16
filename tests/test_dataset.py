"""Tests for Phase 1 dataset-building utilities."""

from __future__ import annotations

import unittest
import warnings
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pandas as pd

import nhanespy
from nhanespy.dataset import (
    DatasetBuildError,
    SharedColumnWarning,
    build_dataset,
    get,
)
from nhanespy.metadata import (
    CycleMetadata,
    MetadataCatalog,
    MetadataNotFoundError,
    TableKeyMetadata,
    TableMetadata,
    get_variable,
)
from nhanespy.metadata.models import VariableMetadata


def make_loader(frames: dict[str, pd.DataFrame]) -> Mock:
    """Return a mocked table loader keyed by table name."""

    def load(table: TableMetadata, **_: Any) -> pd.DataFrame:
        return frames[table.name]

    return Mock(side_effect=load)


def catalog_with_variable(variable: VariableMetadata) -> MetadataCatalog:
    """Return a single-variable catalog including SEQN for a custom table."""

    return MetadataCatalog(
        [
            VariableMetadata(
                name="SEQN",
                description="Respondent sequence number",
                table=variable.table,
                data_type="identifier",
            ),
            variable,
        ]
    )


def table_variant(
    base: TableMetadata,
    *,
    name: str,
    table_key: TableKeyMetadata | None,
) -> TableMetadata:
    """Return a table metadata variant for join diagnostic tests."""

    return TableMetadata(
        name=name,
        description=base.description,
        component=base.component,
        cycle=base.cycle,
        file_url=base.file_url,
        table_id=name,
        doc_url=base.doc_url,
        use_constraints=base.use_constraints,
        source_snapshot=base.source_snapshot,
        table_key=table_key,
    )


class DatasetBuilderTests(unittest.TestCase):
    """Verify variable resolution, table loading, and merge behavior."""

    def test_single_table_dataset_keeps_seqn_and_requested_columns(self) -> None:
        loader = make_loader(
            {
                "DEMO_J": pd.DataFrame(
                    {
                        "SEQN": [1.0, 2.0],
                        "RIDAGEYR": [42.0, 35.0],
                        "RIAGENDR": [1.0, 2.0],
                        "UNREQUESTED": ["x", "y"],
                    }
                )
            }
        )

        result = build_dataset(["RIDAGEYR", "RIAGENDR"], table_loader=loader)

        self.assertEqual(list(result.columns), ["SEQN", "RIDAGEYR", "RIAGENDR"])
        self.assertEqual(result.to_dict("list")["SEQN"], [1.0, 2.0])
        self.assertEqual(loader.call_count, 1)
        self.assertEqual(loader.call_args.args[0].name, "DEMO_J")

    def test_multi_table_dataset_outer_merges_on_seqn(self) -> None:
        loader = make_loader(
            {
                "DEMO_J": pd.DataFrame({"SEQN": [1.0, 2.0], "RIDAGEYR": [42.0, 35.0]}),
                "BMX_J": pd.DataFrame({"SEQN": [2.0, 3.0], "BMXBMI": [25.1, 31.2]}),
            }
        )

        result = build_dataset(["RIDAGEYR", "BMXBMI"], table_loader=loader)

        self.assertEqual(list(result.columns), ["SEQN", "RIDAGEYR", "BMXBMI"])
        self.assertEqual(result["SEQN"].tolist(), [1.0, 2.0, 3.0])
        self.assertTrue(pd.isna(result.loc[result["SEQN"] == 1.0, "BMXBMI"]).iloc[0])
        self.assertTrue(pd.isna(result.loc[result["SEQN"] == 3.0, "RIDAGEYR"]).iloc[0])
        self.assertEqual(loader.call_count, 2)

    def test_join_strategy_is_passed_to_pandas_merge(self) -> None:
        loader = make_loader(
            {
                "DEMO_J": pd.DataFrame({"SEQN": [1.0, 2.0], "RIDAGEYR": [42.0, 35.0]}),
                "BMX_J": pd.DataFrame({"SEQN": [2.0, 3.0], "BMXBMI": [25.1, 31.2]}),
            }
        )

        result = build_dataset(
            ["RIDAGEYR", "BMXBMI"],
            join="inner",
            table_loader=loader,
        )

        self.assertEqual(
            result.to_dict("list"),
            {"SEQN": [2.0], "RIDAGEYR": [35.0], "BMXBMI": [25.1]},
        )

    def test_seqn_request_returns_identifier_once(self) -> None:
        loader = make_loader({"DEMO_J": pd.DataFrame({"SEQN": [1.0, 2.0]})})

        result = build_dataset(["SEQN", "SEQN"], table_loader=loader)

        self.assertEqual(list(result.columns), ["SEQN"])
        self.assertEqual(result["SEQN"].tolist(), [1.0, 2.0])

    def test_variable_requested_in_two_cases_is_returned_once(self) -> None:
        loader = make_loader(
            {"DEMO_J": pd.DataFrame({"SEQN": [1.0], "RIDAGEYR": [42.0]})}
        )

        result = build_dataset(["ridageyr", "RIDAGEYR"], table_loader=loader)

        self.assertEqual(list(result.columns), ["SEQN", "RIDAGEYR"])

    def test_seqn_request_does_not_load_another_table(self) -> None:
        frames = {
            "DEMO_J": pd.DataFrame({"SEQN": [1.0, 2.0, 3.0]}),
            "BMX_J": pd.DataFrame({"SEQN": [2.0], "BMXBMI": [25.1]}),
        }
        for variables in (["SEQN", "BMXBMI"], ["BMXBMI", "seqn"]):
            for join in ("outer", "left", "inner"):
                with self.subTest(variables=variables, join=join):
                    loader = make_loader(frames)
                    result = build_dataset(variables, join=join, table_loader=loader)
                    self.assertEqual(
                        result.to_dict("list"), {"SEQN": [2.0], "BMXBMI": [25.1]}
                    )
                    self.assertEqual(loader.call_count, 1)

    def test_loader_receives_cache_options(self) -> None:
        loader = make_loader(
            {"DEMO_J": pd.DataFrame({"SEQN": [1.0], "RIDAGEYR": [42.0]})}
        )
        cache_dir = Path(".cache") / "nhanespy" / "tests" / "dataset-cache"

        build_dataset(
            "RIDAGEYR",
            cache_dir=cache_dir,
            overwrite=True,
            timeout=30,
            retries=4,
            table_loader=loader,
        )

        self.assertEqual(loader.call_args.kwargs["cache_dir"], cache_dir)
        self.assertEqual(loader.call_args.kwargs["overwrite"], True)
        self.assertEqual(loader.call_args.kwargs["timeout"], 30)
        self.assertEqual(loader.call_args.kwargs["retries"], 4)

    def test_cycle_filter_accepts_available_cycle(self) -> None:
        loader = make_loader(
            {"DEMO_J": pd.DataFrame({"SEQN": [1.0], "RIDAGEYR": [42.0]})}
        )

        result = build_dataset("RIDAGEYR", cycles="2017-2018", table_loader=loader)

        self.assertEqual(result["RIDAGEYR"].tolist(), [42.0])

    def test_cycle_filter_rejects_unavailable_cycle(self) -> None:
        loader = make_loader(
            {"DEMO_J": pd.DataFrame({"SEQN": [1.0], "RIDAGEYR": [42.0]})}
        )

        with self.assertRaises(DatasetBuildError):
            build_dataset("RIDAGEYR", cycles="2015-2016", table_loader=loader)

    def test_cycle_selects_the_record_of_that_cycle(self) -> None:
        age_j = get_variable("RIDAGEYR")
        table_i = replace(
            age_j.table,
            name="DEMO_I",
            cycle=CycleMetadata("2015-2016", 2015, 2016, "I"),
        )
        age_i = replace(age_j, table=table_i)
        frames = {
            "DEMO_I": pd.DataFrame({"SEQN": [1.0], "RIDAGEYR": [10.0]}),
            "DEMO_J": pd.DataFrame({"SEQN": [2.0], "RIDAGEYR": [20.0]}),
        }

        for records in ((age_i, age_j), (age_j, age_i)):
            catalog = MetadataCatalog(records)
            for cycle, table, age in (
                ("2015-2016", "DEMO_I", 10.0),
                ("2017-2018", "DEMO_J", 20.0),
            ):
                with self.subTest(first=records[0].table.name, cycle=cycle):
                    loader = make_loader(frames)
                    result = build_dataset(
                        "RIDAGEYR", cycles=cycle, catalog=catalog, table_loader=loader
                    )
                    self.assertEqual(result["RIDAGEYR"].tolist(), [age])
                    self.assertEqual(
                        [call.args[0].name for call in loader.call_args_list], [table]
                    )
            with self.assertRaisesRegex(
                DatasetBuildError, "not available in 2013-2014: RIDAGEYR"
            ):
                build_dataset(
                    "RIDAGEYR",
                    cycles="2013-2014",
                    catalog=catalog,
                    table_loader=make_loader(frames),
                )

    def test_multiple_cycles_are_not_supported_yet(self) -> None:
        with self.assertRaises(DatasetBuildError):
            build_dataset(["RIDAGEYR"], cycles=["2015-2016", "2017-2018"])

    def test_unknown_variable_raises_metadata_error(self) -> None:
        with self.assertRaises(MetadataNotFoundError):
            build_dataset(["NOT_A_VARIABLE"], table_loader=make_loader({}))

    def test_empty_variable_list_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            build_dataset([], table_loader=make_loader({}))

    def test_missing_seqn_raises_dataset_error(self) -> None:
        loader = make_loader({"DEMO_J": pd.DataFrame({"RIDAGEYR": [42.0]})})

        with self.assertRaisesRegex(DatasetBuildError, "missing join key SEQN"):
            build_dataset("RIDAGEYR", table_loader=loader)

    def test_missing_requested_column_raises_dataset_error(self) -> None:
        loader = make_loader({"DEMO_J": pd.DataFrame({"SEQN": [1.0]})})

        with self.assertRaisesRegex(DatasetBuildError, "RIDAGEYR"):
            build_dataset("RIDAGEYR", table_loader=loader)

    def test_duplicate_seqn_raises_dataset_error(self) -> None:
        loader = make_loader(
            {"BMX_J": pd.DataFrame({"SEQN": [1.0, 1.0], "BMXBMI": [25.0, 26.0]})}
        )

        with self.assertRaisesRegex(DatasetBuildError, "duplicate SEQN values"):
            build_dataset("BMXBMI", table_loader=loader)

    def test_unknown_table_key_metadata_blocks_dataset_build(self) -> None:
        table = table_variant(
            get_variable("BMXBMI").table,
            name="BMX_UNKNOWN_KEY",
            table_key=None,
        )
        variable = VariableMetadata(
            name="BMXTEST",
            description="Test BMI variable",
            table=table,
            data_type="numeric",
        )
        loader = make_loader(
            {"BMX_UNKNOWN_KEY": pd.DataFrame({"SEQN": [1.0], "BMXTEST": [25.0]})}
        )

        with self.assertRaisesRegex(DatasetBuildError, "no table-key metadata"):
            build_dataset(
                "BMXTEST",
                catalog=catalog_with_variable(variable),
                table_loader=loader,
            )
        loader.assert_not_called()

    def test_composite_table_key_metadata_blocks_person_level_join(self) -> None:
        table = table_variant(
            get_variable("BMXBMI").table,
            name="LONG_FORMAT",
            table_key=TableKeyMetadata(
                key_columns=("SEQN", "LINE"),
                is_unique=True,
                seqn_is_unique=False,
                supports_person_join=False,
                notes="Long-format test table.",
            ),
        )
        variable = VariableMetadata(
            name="LONGVAR",
            description="Long-format test variable",
            table=table,
            data_type="numeric",
        )
        loader = make_loader(
            {
                "LONG_FORMAT": pd.DataFrame(
                    {"SEQN": [1.0], "LINE": [1], "LONGVAR": [10.0]}
                )
            }
        )

        with self.assertRaisesRegex(DatasetBuildError, "key columns \\[SEQN, LINE\\]"):
            build_dataset(
                "LONGVAR",
                catalog=catalog_with_variable(variable),
                table_loader=loader,
            )
        loader.assert_not_called()

    def test_non_unique_seqn_metadata_blocks_person_level_join(self) -> None:
        table = table_variant(
            get_variable("BMXBMI").table,
            name="NON_UNIQUE_SEQN",
            table_key=TableKeyMetadata(
                key_columns=("SEQN",),
                is_unique=False,
                seqn_is_unique=False,
                supports_person_join=False,
                notes="SEQN repeats in this test table.",
            ),
        )
        variable = VariableMetadata(
            name="REPEATVAR",
            description="Repeated test variable",
            table=table,
            data_type="numeric",
        )
        loader = make_loader(
            {"NON_UNIQUE_SEQN": pd.DataFrame({"SEQN": [1.0], "REPEATVAR": [10.0]})}
        )

        with self.assertRaisesRegex(DatasetBuildError, "not a verified unique key"):
            build_dataset(
                "REPEATVAR",
                catalog=catalog_with_variable(variable),
                table_loader=loader,
            )
        loader.assert_not_called()

    @staticmethod
    def _shared_variable_catalog(
        *extra: tuple[str, str],
        rhq_key_known: bool = True,
    ) -> MetadataCatalog:
        base = get_variable("BMXBMI").table
        safe_key = TableKeyMetadata(("SEQN",))
        tables = {
            "MCQ_J": table_variant(base, name="MCQ_J", table_key=safe_key),
            "RHQ_J": table_variant(
                base,
                name="RHQ_J",
                table_key=safe_key if rhq_key_known else None,
            ),
        }
        return MetadataCatalog(
            VariableMetadata(
                name=name,
                description=name,
                table=tables[table],
                data_type="numeric",
            )
            for name, table in (
                ("RHD018", "MCQ_J"),
                ("MCQ300C", "MCQ_J"),
                ("RHD018", "RHQ_J"),
                ("RHQ010", "RHQ_J"),
                *extra,
            )
        )

    @staticmethod
    def _shared_variable_frames() -> dict[str, pd.DataFrame]:
        return {
            "MCQ_J": pd.DataFrame(
                {"SEQN": [1.0, 2.0], "RHD018": [3.0, 4.0], "MCQ300C": [1.0, 2.0]}
            ),
            "RHQ_J": pd.DataFrame(
                {"SEQN": [1.0, 2.0], "RHD018": [8.0, 9.0], "RHQ010": [12.0, 13.0]}
            ),
        }

    def test_variable_in_two_tables_is_returned_once_per_table(self) -> None:
        with self.assertWarnsRegex(SharedColumnWarning, r"RHD018 \(MCQ_J, RHQ_J\)"):
            result = build_dataset(
                ["MCQ300C", "RHD018", "RHQ010"],
                catalog=self._shared_variable_catalog(),
                table_loader=make_loader(self._shared_variable_frames()),
            )

        self.assertEqual(
            result.to_dict("list"),
            {
                "SEQN": [1.0, 2.0],
                "MCQ300C": [1.0, 2.0],
                "RHD018__MCQ_J": [3.0, 4.0],
                "RHD018__RHQ_J": [8.0, 9.0],
                "RHQ010": [12.0, 13.0],
            },
        )

    def test_unrequested_shared_variable_changes_nothing(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error", SharedColumnWarning)
            result = build_dataset(
                ["MCQ300C", "RHQ010"],
                catalog=self._shared_variable_catalog(),
                table_loader=make_loader(self._shared_variable_frames()),
            )

        self.assertEqual(result.columns.tolist(), ["SEQN", "MCQ300C", "RHQ010"])

    def test_shared_variable_in_unsafe_table_raises(self) -> None:
        with self.assertRaisesRegex(DatasetBuildError, "RHQ_J has no table-key"):
            build_dataset(
                "RHD018",
                catalog=self._shared_variable_catalog(rhq_key_known=False),
                table_loader=make_loader(self._shared_variable_frames()),
            )

    def test_shared_variable_name_collision_raises(self) -> None:
        frames = self._shared_variable_frames()
        frames["MCQ_J"]["RHD018__RHQ_J"] = 0.0

        with self.assertRaisesRegex(DatasetBuildError, "already has that name"):
            build_dataset(
                ["RHD018", "RHD018__RHQ_J"],
                catalog=self._shared_variable_catalog(("RHD018__RHQ_J", "MCQ_J")),
                table_loader=make_loader(frames),
            )

    def test_invalid_join_strategy_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            build_dataset("RIDAGEYR", join="right", table_loader=make_loader({}))

    def test_public_get_wrapper_uses_default_loader(self) -> None:
        frame = pd.DataFrame({"SEQN": [1.0], "RIDAGEYR": [42.0]})

        with unittest.mock.patch(
            "nhanespy.dataset.builder.load_table",
            return_value=frame,
        ):
            result = get("RIDAGEYR")

        self.assertEqual(
            result.to_dict("list"),
            {"SEQN": [1.0], "RIDAGEYR": [42.0]},
        )

    def test_top_level_get_is_exported(self) -> None:
        self.assertIs(nhanespy.get, get)
        self.assertIn("get", nhanespy.__all__)
        self.assertIn("build_dataset", nhanespy.__all__)


if __name__ == "__main__":
    unittest.main()
