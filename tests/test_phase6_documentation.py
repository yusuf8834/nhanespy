"""Documentation and notebook coverage checks for Phase 6 helpers."""

from __future__ import annotations

import importlib
import inspect
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PHASE6_MODULES = (
    "nhanespy.cycles",
    "nhanespy.mapping",
    "nhanespy.dataset.cross_cycle",
    "nhanespy.features.derived",
    "nhanespy.dataset.recipes",
)

PACKAGE_NOTEBOOKS = (
    "notebooks/05_cross_cycle_harmonization.ipynb",
    "notebooks/06_recipe_dataset_building.ipynb",
)


def test_phase6_exports_have_module_and_object_docstrings() -> None:
    """Guard the experimental Phase 6 surface against documentation drift."""

    for module_name in PHASE6_MODULES:
        module = importlib.import_module(module_name)
        assert inspect.getdoc(module), f"{module_name} is missing a module docstring"

        missing = [
            name
            for name in getattr(module, "__all__", ())
            if not inspect.getdoc(getattr(module, name))
        ]
        assert not missing, f"{module_name} exports undocumented names: {missing}"


def test_phase6_notebook_showcases_execute_without_paper_state() -> None:
    """Run notebook code cells as fixture-backed examples without Jupyter."""

    for relative_path in PACKAGE_NOTEBOOKS:
        path = PROJECT_ROOT / relative_path
        notebook = json.loads(path.read_text(encoding="utf-8"))
        namespace: dict[str, object] = {"__name__": "__phase6_notebook__"}

        for index, cell in enumerate(notebook["cells"]):
            if cell["cell_type"] != "code":
                continue
            source = "".join(cell.get("source", ())).strip()
            if not source:
                continue
            exec(compile(source, f"{relative_path}:cell-{index}", "exec"), namespace)
