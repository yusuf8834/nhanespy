"""Tests for experimental NHANES cycle metadata helpers."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from nhanespy.cycles import (
    NNYFS_CYCLE,
    PREPANDEMIC_CYCLE,
    NHANESCycle,
    cycle_for_suffix,
    cycle_for_table,
    cycle_for_year,
    cycle_mask,
    known_cycles,
    normalize_cycle,
    parse_table_name,
    select_cycles,
    table_name_for_cycle,
    table_source_family,
)
from nhanespy.download import survey_year_for_table, table_file_url


class CycleMetadataTests(unittest.TestCase):
    """Verify R nhanesA-compatible cycle records and normalization."""

    def test_known_cycles_include_continuous_and_special_collections(self) -> None:
        cycles = known_cycles()

        self.assertIsInstance(cycles[0], NHANESCycle)
        self.assertEqual(cycles[0].label, "1999-2000")
        self.assertEqual(cycles[0].suffix, "A")
        self.assertIn(PREPANDEMIC_CYCLE, cycles)
        self.assertIn(NNYFS_CYCLE, cycles)
        self.assertNotIn(PREPANDEMIC_CYCLE, known_cycles(include_special=False))

    def test_years_normalize_to_two_year_cycles(self) -> None:
        self.assertEqual(cycle_for_year(2005).label, "2005-2006")
        self.assertEqual(cycle_for_year(2006).label, "2005-2006")
        self.assertEqual(cycle_for_year("2023").suffix, "L")

    def test_invalid_year_raises_clear_error(self) -> None:
        with self.assertRaisesRegex(ValueError, "Data for year 1998"):
            cycle_for_year(1998)

        with self.assertRaisesRegex(ValueError, "Invalid NHANES survey year"):
            cycle_for_year("not-a-year")

    def test_normalize_cycle_accepts_year_suffix_label_and_special_values(
        self,
    ) -> None:
        self.assertEqual(normalize_cycle(2018).suffix, "J")
        self.assertEqual(normalize_cycle("2017-2018").suffix, "J")
        self.assertEqual(normalize_cycle("j").label, "2017-2018")
        self.assertEqual(normalize_cycle("P").kind, "prepandemic")
        self.assertEqual(normalize_cycle("pre-pandemic").kind, "prepandemic")
        self.assertEqual(normalize_cycle("Y").kind, "nnyfs")
        self.assertEqual(normalize_cycle("Nnyfs").kind, "nnyfs")

    def test_unknown_suffix_raises_clear_error(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unknown NHANES table suffix"):
            cycle_for_suffix("Z")


class TableNameParsingTests(unittest.TestCase):
    """Verify table-name parsing against R nhanesA edge cases."""

    def test_standard_suffix_table_parses_cycle_and_family(self) -> None:
        parsed = parse_table_name("DEMO_J")

        self.assertEqual(parsed.table_name, "DEMO_J")
        self.assertEqual(parsed.source_family, "DEMO")
        self.assertEqual(parsed.cycle.label, "2017-2018")
        self.assertEqual(parsed.mapping_kind, "suffix")

    def test_no_suffix_table_is_1999_cycle(self) -> None:
        parsed = parse_table_name("DEMO")

        self.assertEqual(parsed.source_family, "DEMO")
        self.assertEqual(parsed.cycle.label, "1999-2000")
        self.assertEqual(parsed.mapping_kind, "no_suffix_1999")

    def test_prefix_collections_parse_as_special_cycles(self) -> None:
        p_parsed = parse_table_name("P_DEMO")
        y_parsed = parse_table_name("Y_CVX")

        self.assertEqual(p_parsed.source_family, "DEMO")
        self.assertEqual(p_parsed.cycle, PREPANDEMIC_CYCLE)
        self.assertEqual(p_parsed.mapping_kind, "prepandemic")
        self.assertEqual(y_parsed.source_family, "CVX")
        self.assertEqual(y_parsed.cycle, NNYFS_CYCLE)
        self.assertEqual(y_parsed.mapping_kind, "nnyfs")

    def test_historical_anomaly_tables_use_r_reference_years(self) -> None:
        self.assertEqual(cycle_for_table("SSUECD_R").label, "2003-2004")
        self.assertEqual(cycle_for_table("CHLMD_DR").label, "2005-2006")
        self.assertEqual(cycle_for_table("HSV_DR").label, "2005-2006")
        self.assertEqual(cycle_for_table("PFC_POOL").label, "2001-2002")
        self.assertEqual(cycle_for_table("SSNH4THY").label, "2001-2002")

    def test_table_source_family_removes_cycle_context(self) -> None:
        self.assertEqual(table_source_family("P_DEMO"), "DEMO")
        self.assertEqual(table_source_family("DEMO_J"), "DEMO")
        self.assertEqual(table_source_family("Y_CVX"), "CVX")
        self.assertEqual(table_source_family("PFC_POOL"), "PFC_POOL")

    def test_invalid_r_suffix_form_still_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "Invalid NHANES table name"):
            parse_table_name("FOO_R")

    def test_unknown_suffix_still_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unknown NHANES table suffix"):
            parse_table_name("FOO_Z")


class TableNameForCycleTests(unittest.TestCase):
    """Verify source-family to table-name construction."""

    def test_table_name_for_standard_cycle(self) -> None:
        self.assertEqual(table_name_for_cycle("DEMO", "2017-2018"), "DEMO_J")
        self.assertEqual(table_name_for_cycle("P_DEMO", "2013-2014"), "DEMO_H")

    def test_table_name_for_1999_cycle_omits_suffix(self) -> None:
        self.assertEqual(table_name_for_cycle("DEMO_J", 1999), "DEMO")

    def test_table_name_for_special_collections_uses_prefix(self) -> None:
        self.assertEqual(table_name_for_cycle("DEMO", "P"), "P_DEMO")
        self.assertEqual(table_name_for_cycle("CVX", "Y"), "Y_CVX")


class CycleAliasAuditTests(unittest.TestCase):
    """Pin which spellings normalize_cycle accepts for each cycle."""

    def test_prepandemic_aliases_resolve_to_one_cycle(self) -> None:
        for alias in (
            "2017-2020",
            "2017-March 2020",
            "2017-march 2020",
            "2017\u2013March 2020",
            "2017\u20132020",
            " 2017-2020 ",
            "2017-March  2020",
            "P",
            "p",
            "prepandemic",
            "Pre-Pandemic",
            "prepandemic-2017-2020",
            "2017-March 2020 pre-pandemic",
            PREPANDEMIC_CYCLE,
        ):
            with self.subTest(alias=alias):
                self.assertIs(normalize_cycle(alias), PREPANDEMIC_CYCLE)

    def test_nnyfs_aliases_resolve_to_one_cycle(self) -> None:
        for alias in ("Y", "y", "nnyfs", "NNYFS 2012", "2012 youth", "nnyfs-2012"):
            with self.subTest(alias=alias):
                self.assertIs(normalize_cycle(alias), NNYFS_CYCLE)

    def test_continuous_cycle_aliases_agree(self) -> None:
        for cycle in known_cycles(include_special=False):
            names = [
                cycle.cycle_id,
                cycle.label,
                cycle.suffix,
                cycle.suffix.lower(),
                cycle.start_year,
                cycle.end_year,
                str(cycle.start_year),
                f"{cycle.start_year}\u2013{cycle.end_year}",
            ]
            for name in names:
                with self.subTest(cycle=cycle.cycle_id, name=name):
                    self.assertIs(normalize_cycle(name), cycle)

    def test_years_never_select_special_cycles(self) -> None:
        for year in (2012, 2017, 2018):
            self.assertEqual(normalize_cycle(year).kind, "continuous")
        for year in (2019, 2020):
            with self.assertRaisesRegex(ValueError, "pre-pandemic"):
                normalize_cycle(year)
        self.assertEqual(normalize_cycle(2012).cycle_id, "2011-2012")

    def test_2017_2020_is_not_a_two_year_cycle(self) -> None:
        # The range spans 2017-2018 and 2019-2020, so it must not silently
        # resolve to either one.
        self.assertEqual(normalize_cycle("2017-2020").kind, "prepandemic")
        self.assertNotEqual(normalize_cycle("2017-2020"), normalize_cycle("2017-2018"))
        with self.assertRaisesRegex(ValueError, "never released 2019-2020"):
            normalize_cycle("2019-2020")

    def test_unrecognized_ranges_raise(self) -> None:
        for value in ("2017-2019", "2018-2019", "1999-2001", "2017-18", "2017-2021"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "Unknown NHANES cycle"):
                    normalize_cycle(value)

    def test_empty_and_unknown_values_raise(self) -> None:
        with self.assertRaisesRegex(ValueError, "required"):
            normalize_cycle("  ")
        with self.assertRaises(ValueError):
            normalize_cycle("Z")
        with self.assertRaises(ValueError):
            normalize_cycle(1998)


class ReleasedCycleTests(unittest.TestCase):
    """Verify cycles match what CDC released after 2017-2018."""

    def test_only_released_suffixes_are_known(self) -> None:
        suffixes = [cycle.suffix for cycle in known_cycles()]
        self.assertEqual(suffixes, [*"ABCDEFGHIJ", "L", "P", "Y"])

    def test_2019_2020_is_rejected_with_pointer_to_prepandemic(self) -> None:
        values = (2019, 2020, "2019", "2020", "2019-2020", "2019\u20132020", "K", " k ")
        for value in values:
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "2017-March 2020 pre-pandemic"):
                    normalize_cycle(value)
        for call in (
            lambda: cycle_for_year(2019),
            lambda: cycle_for_suffix("_K"),
            lambda: parse_table_name("DEMO_K"),
            lambda: table_name_for_cycle("DEMO", "K"),
            lambda: cycle_mask(pd.Series(["2017-2018"]), "2019-2020"),
        ):
            with self.assertRaisesRegex(ValueError, "suffix K"):
                call()

    def test_2023_2024_is_rejected_with_pointer_to_2021_2023(self) -> None:
        for value in (2024, "2024", "2023-2024", "M", "m"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "August 2021-August 2023"):
                    normalize_cycle(value)
        with self.assertRaisesRegex(ValueError, "suffix M"):
            parse_table_name("DEMO_M.XPT")

    def test_l_cycle_is_august_2021_august_2023_with_stable_id(self) -> None:
        cycle = cycle_for_suffix("L")
        self.assertEqual(cycle.cycle_id, "2021-2022")
        self.assertEqual(cycle.label, "August 2021-August 2023")
        self.assertEqual((cycle.start_year, cycle.end_year), (2021, 2023))
        self.assertEqual(cycle.data_path_year, "2021")
        aliases = (
            2021, 2022, 2023, "2021-2022", "2021-2023", "2021\u20132023",
            "08/2021-08/2023", "August 2021-August 2023", "l",
        )
        for alias in aliases:
            with self.subTest(alias=alias):
                self.assertIs(normalize_cycle(alias), cycle)
        self.assertEqual(table_name_for_cycle("P_DEMO", "2021-2023"), "DEMO_L")
        self.assertIs(cycle_for_table("DEMO_L"), cycle)
        self.assertEqual(
            table_file_url("DEMO_L"),
            "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/DEMO_L.XPT",
        )

    def test_l_cycle_selection_accepts_new_and_old_names(self) -> None:
        ids = pd.Series(["2017-2018", "2021-2022"])
        labels = pd.Series(["2017-2018", "August 2021-August 2023"])
        for alias in ("2021-2023", "2021-2022", "L", 2023):
            with self.subTest(alias=alias):
                self.assertEqual(cycle_mask(ids, alias).tolist(), [False, True])
                self.assertEqual(cycle_mask(labels, alias).tolist(), [False, True])


class CycleInputValidationTests(unittest.TestCase):
    """Verify unusual cycle and year inputs fail clearly."""

    def test_booleans_are_rejected(self) -> None:
        for value in (True, False, np.bool_(True)):
            with self.subTest(value=value):
                with self.assertRaisesRegex(TypeError, "boolean"):
                    normalize_cycle(value)
                with self.assertRaisesRegex(TypeError, "boolean"):
                    cycle_for_year(value)

    def test_non_ascii_digits_are_rejected(self) -> None:
        for value in ("\uff12\uff10\uff11\uff18", "\u0662\u0660\u0661\u0668", "\u00b2"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "ASCII digits"):
                    normalize_cycle(value)
                with self.assertRaisesRegex(ValueError, "ASCII digits"):
                    cycle_for_year(value)

    def test_integer_like_years_still_work(self) -> None:
        self.assertEqual(normalize_cycle(" 2018 ").cycle_id, "2017-2018")
        self.assertEqual(cycle_for_year(" 2018 ").cycle_id, "2017-2018")

    def test_whole_number_floats_and_numpy_scalars_are_accepted(self) -> None:
        values = (
            2018.0,
            np.float64(2018),
            np.float32(2018),
            np.int64(2018),
            np.int32(2017),
            np.uint16(2018),
        )
        for value in values:
            with self.subTest(value=value):
                self.assertEqual(normalize_cycle(value).cycle_id, "2017-2018")
                self.assertEqual(cycle_for_year(value).cycle_id, "2017-2018")

    def test_fractional_and_non_finite_years_are_rejected(self) -> None:
        for value in (2018.5, np.float64(2018.5), float("nan"), float("inf")):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "Invalid NHANES survey year"):
                    cycle_for_year(value)
                with self.assertRaisesRegex(ValueError, "Invalid NHANES survey year"):
                    normalize_cycle(value)

    def test_unreleased_whole_number_floats_keep_the_explanation(self) -> None:
        for value in (2019.0, np.float64(2020), 2024.0):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "never released|no 2023-2024"):
                    normalize_cycle(value)


class CycleSelectionTests(unittest.TestCase):
    """Verify alias-aware row selection against canonical cycle IDs."""

    def setUp(self) -> None:
        self.data = pd.DataFrame(
            {
                "SEQN": [1, 2, 3, 4],
                "nhanes_cycle_id": [
                    "2015-2016",
                    "2017-2018",
                    "prepandemic-2017-2020",
                    "prepandemic-2017-2020",
                ],
                "nhanes_cycle_label": [
                    "2015-2016",
                    "2017-2018",
                    "2017-March 2020 pre-pandemic",
                    "2017-March 2020 pre-pandemic",
                ],
            }
        )

    def test_mask_matches_any_alias_of_prepandemic(self) -> None:
        for alias in ("2017-2020", "P", "prepandemic-2017-2020", "2017-March 2020"):
            with self.subTest(alias=alias):
                mask = cycle_mask(self.data["nhanes_cycle_id"], alias)
                self.assertEqual(mask.tolist(), [False, False, True, True])

    def test_mask_matches_label_column_too(self) -> None:
        mask = cycle_mask(self.data["nhanes_cycle_label"], "2017-2020")
        self.assertEqual(mask.tolist(), [False, False, True, True])

    def test_numpy_and_float_scalars_select_one_cycle(self) -> None:
        for value in (np.int64(2018), np.float64(2018), 2018.0):
            with self.subTest(value=value):
                mask = cycle_mask(self.data["nhanes_cycle_id"], value)
                self.assertEqual(mask.tolist(), [False, True, False, False])

    def test_top_level_exports_are_the_submodule_functions(self) -> None:
        import nhanespy

        self.assertIs(nhanespy.select_cycles, select_cycles)
        self.assertIs(nhanespy.cycle_mask, cycle_mask)
        self.assertIn("select_cycles", nhanespy.__all__)
        self.assertIn("cycle_mask", nhanespy.__all__)
        selected = nhanespy.select_cycles(self.data, "2017-2020")
        self.assertEqual(selected["SEQN"].tolist(), [3, 4])

    def test_year_selects_continuous_cycle_only(self) -> None:
        mask = cycle_mask(self.data["nhanes_cycle_id"], 2017)
        self.assertEqual(mask.tolist(), [False, True, False, False])

    def test_multiple_cycles_and_single_values(self) -> None:
        self.assertEqual(
            cycle_mask(self.data["nhanes_cycle_id"], ["J", "P"]).tolist(),
            [False, True, True, True],
        )
        self.assertEqual(
            cycle_mask(self.data["nhanes_cycle_id"], PREPANDEMIC_CYCLE).sum(), 2
        )
        self.assertEqual(
            cycle_mask(self.data["nhanes_cycle_id"], iter(["2015", "2016"])).sum(), 1
        )

    def test_unknown_cycle_raises_instead_of_matching_nothing(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unknown NHANES cycle"):
            cycle_mask(self.data["nhanes_cycle_id"], "2017-2019")

    def test_select_cycles_filters_rows_and_keeps_index(self) -> None:
        selected = select_cycles(self.data, "2017-2020")
        self.assertEqual(selected["SEQN"].tolist(), [3, 4])
        self.assertEqual(selected.index.tolist(), [2, 3])

    def test_select_cycles_custom_column_and_missing_column(self) -> None:
        renamed = self.data.rename(columns={"nhanes_cycle_id": "cyc"})
        self.assertEqual(
            select_cycles(renamed, "P", cycle_id_column="cyc")["SEQN"].tolist(),
            [3, 4],
        )
        with self.assertRaises(KeyError):
            select_cycles(renamed, "P")


class DownloadIntegrationTests(unittest.TestCase):
    """Verify existing download URL behavior delegates to cycle helpers."""

    def test_survey_year_for_table_matches_cycle_data_path_year(self) -> None:
        self.assertEqual(survey_year_for_table("DEMO_J"), "2017")
        self.assertEqual(survey_year_for_table("P_DEMO"), "2017")
        self.assertEqual(survey_year_for_table("Y_CVX"), "Nnyfs")
        self.assertEqual(survey_year_for_table("SSNH4THY"), "2001")

    def test_existing_table_file_urls_remain_compatible(self) -> None:
        self.assertEqual(
            table_file_url("P_DEMO"),
            "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/P_DEMO.XPT",
        )
        self.assertEqual(
            table_file_url("Y_CVX"),
            "https://wwwn.cdc.gov/Nchs/Data/Nnyfs/Public/2012/DataFiles/Y_CVX.XPT",
        )


if __name__ == "__main__":
    unittest.main()
