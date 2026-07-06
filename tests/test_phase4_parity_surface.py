"""Smoke tests tying together the Phase 4 R nhanesA parity surface."""

from __future__ import annotations

import unittest

import nhanespy as nh


class Phase4ParitySurfaceTests(unittest.TestCase):
    """Verify the public Phase 4 parity surface remains exported."""

    def test_top_level_phase4_exports_are_available(self) -> None:
        expected = {
            "NHANESPyOptions",
            "codebook",
            "codebook_from_url",
            "codebook_to_dataframe",
            "get_options",
            "list_limited_access_tables",
            "manifest",
            "options_context",
            "reset_options",
            "search_public_tables",
            "search_public_variable_names",
            "search_public_variables",
            "set_options",
            "table_summary",
            "translate",
            "translation_lookup",
        }

        self.assertTrue(expected.issubset(set(nh.__all__)))
        for name in expected:
            self.assertTrue(hasattr(nh, name), name)


if __name__ == "__main__":
    unittest.main()
