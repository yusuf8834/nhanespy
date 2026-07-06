"""Smoke tests for the NHANESPy package skeleton."""

import unittest

import nhanespy
import nhanespy.cache
import nhanespy.cleaning
import nhanespy.cycles
import nhanespy.dataset
import nhanespy.download
import nhanespy.mapping
import nhanespy.metadata
import nhanespy.search


class PackageSmokeTests(unittest.TestCase):
    """Verify the initial package can be imported and introspected."""

    def test_version_is_exposed(self) -> None:
        self.assertEqual(nhanespy.__version__, "0.1.0")
        self.assertEqual(nhanespy.get_version(), nhanespy.__version__)

    def test_public_api_exports_version_helper(self) -> None:
        self.assertIn("__version__", nhanespy.__all__)
        self.assertIn("get_version", nhanespy.__all__)

    def test_core_subpackages_import(self) -> None:
        self.assertIsNotNone(nhanespy.cache)
        self.assertIsNotNone(nhanespy.cleaning)
        self.assertIsNotNone(nhanespy.cycles)
        self.assertIsNotNone(nhanespy.dataset)
        self.assertIsNotNone(nhanespy.download)
        self.assertIsNotNone(nhanespy.mapping)
        self.assertIsNotNone(nhanespy.metadata)
        self.assertIsNotNone(nhanespy.search)


if __name__ == "__main__":
    unittest.main()
