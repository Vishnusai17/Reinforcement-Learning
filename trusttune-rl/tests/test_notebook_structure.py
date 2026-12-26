"""Verify clean repo-backed pod notebook structure, Python syntax, and Rule 3/4 guardrails."""

from __future__ import annotations

import unittest
from pathlib import Path

import nbformat as nbf


REPO_ROOT = Path(__file__).resolve().parent.parent


class TestNotebookStructure(unittest.TestCase):
    def test_notebook_is_clean_repo_backed_without_base64_bundle(self) -> None:
        nb_path = REPO_ROOT / "notebooks" / "trusttune_rl_a100_pod.ipynb"
        self.assertTrue(nb_path.is_file(), f"Missing notebook: {nb_path}")
        nb = nbf.read(str(nb_path), as_version=4)
        self.assertGreaterEqual(len(nb.cells), 8)

        all_src = "\n".join(c["source"] for c in nb.cells)
        self.assertNotIn("_TRUSTTUNE_BUNDLE_B64", all_src)
        self.assertNotIn(".trusttune_bundle_sha", all_src)

        # Verify Rule 3 stdlib zipfile export cell with disk_usage guard & safetensors exclusion
        export_src = nb.cells[-1]["source"]
        self.assertIn("zipfile", export_src)
        self.assertIn("disk_usage", export_src)
        self.assertIn(".safetensors", export_src)

        # Verify every code cell compiles cleanly as Python (excluding ! shell lines)
        for idx, cell in enumerate(nb.cells):
            if cell["cell_type"] == "code":
                py_lines = [
                    ln for ln in cell["source"].splitlines() if not ln.lstrip().startswith("!")
                ]
                compile("\n".join(py_lines), f"cell_{idx}", "exec")


if __name__ == "__main__":
    unittest.main()
