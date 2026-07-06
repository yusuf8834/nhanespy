"""Tests for workflow fingerprints, checkpoints, and run manifests."""

from __future__ import annotations

import json
import shutil
import unittest
from pathlib import Path
from uuid import uuid4

from nhanespy.workflow import (
    CheckpointStore,
    build_run_manifest,
    stable_fingerprint,
    write_run_manifest,
)


class WorkflowTempDirMixin:
    def setUp(self) -> None:
        self.tmp = Path(".cache") / "nhanespy" / "tests" / uuid4().hex
        self.tmp.mkdir(parents=True, exist_ok=False)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)


class FingerprintTests(unittest.TestCase):
    def test_fingerprint_is_stable_for_mapping_order(self) -> None:
        first = stable_fingerprint({"b": 2, "a": [1, 2]})
        second = stable_fingerprint({"a": [1, 2], "b": 2})

        self.assertEqual(first, second)

    def test_fingerprint_changes_when_input_changes(self) -> None:
        first = stable_fingerprint({"tables": ["P_DEMO", "P_GHB"]})
        second = stable_fingerprint({"tables": ["P_DEMO", "P_DIQ"]})

        self.assertNotEqual(first, second)


class CheckpointStoreTests(WorkflowTempDirMixin, unittest.TestCase):
    def test_run_builds_then_reuses_matching_checkpoint(self) -> None:
        store = CheckpointStore(self.tmp, namespace="paper")
        fingerprint = stable_fingerprint({"step": "manifest", "tables": ["P_DEMO"]})
        calls = 0

        def build() -> dict[str, int]:
            nonlocal calls
            calls += 1
            return {"rows": 10}

        first = store.run("source-manifest", fingerprint, build)
        second = store.run("source-manifest", fingerprint, build)

        self.assertFalse(first.reused)
        self.assertTrue(second.reused)
        self.assertEqual(calls, 1)
        self.assertEqual(second.record.metadata["rows"], 10)

    def test_changed_fingerprint_invalidates_checkpoint(self) -> None:
        store = CheckpointStore(self.tmp)
        calls = 0

        def build() -> dict[str, int]:
            nonlocal calls
            calls += 1
            return {"calls": calls}

        first = stable_fingerprint({"tables": ["P_DEMO"]})
        second = stable_fingerprint({"tables": ["P_DEMO", "P_DIQ"]})

        store.run("manifest", first, build)
        result = store.run("manifest", second, build)

        self.assertFalse(result.reused)
        self.assertEqual(calls, 2)
        self.assertEqual(result.record.metadata["calls"], 2)

    def test_force_rebuilds_matching_checkpoint(self) -> None:
        store = CheckpointStore(self.tmp)
        fingerprint = stable_fingerprint({"step": "audit"})
        calls = 0

        def build() -> dict[str, int]:
            nonlocal calls
            calls += 1
            return {"calls": calls}

        store.run("audit", fingerprint, build)
        result = store.run("audit", fingerprint, build, force=True)

        self.assertFalse(result.reused)
        self.assertEqual(calls, 2)
        self.assertEqual(result.record.metadata["calls"], 2)


class RunManifestTests(WorkflowTempDirMixin, unittest.TestCase):
    def test_write_run_manifest_outputs_json(self) -> None:
        manifest = build_run_manifest(
            name="example-source-manifest",
            status="completed",
            fingerprint=stable_fingerprint({"tables": ["P_DEMO"]}),
            sources=[{"table": "P_DEMO", "url": "https://example.test/P_DEMO.XPT"}],
            cache_paths=[self.tmp / "xpt" / "P_DEMO.XPT"],
            config_paths=["config/study.yaml"],
            output_paths=["outputs/source_tables.csv"],
            parameters={"force": False},
            metadata={"input_shape": [100, 5]},
        )
        path = write_run_manifest(self.tmp / "run.json", manifest)

        payload = json.loads(path.read_text(encoding="utf-8"))

        self.assertEqual(payload["name"], "example-source-manifest")
        self.assertEqual(payload["status"], "completed")
        self.assertEqual(payload["sources"][0]["table"], "P_DEMO")
        self.assertEqual(payload["software"]["nhanespy"], "0.1.0")
        self.assertEqual(payload["schema_version"], 1)
        self.assertEqual(payload["config_paths"], ["config/study.yaml"])
        self.assertEqual(payload["output_paths"], ["outputs/source_tables.csv"])


if __name__ == "__main__":
    unittest.main()
