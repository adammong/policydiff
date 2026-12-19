"""Static validation tests for examples/quickstart.ipynb, README badge, and CI job."""

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = ROOT / "examples" / "quickstart.ipynb"
README_PATH = ROOT / "README.md"
CI_WORKFLOW_PATH = ROOT / ".github" / "workflows" / "ci.yml"
COLAB_URL = (
    "https://colab.research.google.com/github/adammong/policydiff/"
    "blob/main/examples/quickstart.ipynb"
)


class QuickstartNotebookTests(unittest.TestCase):
    def setUp(self):
        self.raw = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))

    def test_valid_nbformat_v45_structure(self):
        self.assertEqual(self.raw.get("nbformat"), 4)
        self.assertGreaterEqual(self.raw.get("nbformat_minor", 0), 5)
        self.assertIsInstance(self.raw.get("metadata"), dict)
        cells = self.raw.get("cells")
        self.assertIsInstance(cells, list)
        self.assertGreaterEqual(len(cells), 6)

        seen_ids = set()
        for cell in cells:
            self.assertIn(cell.get("cell_type"), ("markdown", "code", "raw"))
            self.assertIsInstance(cell.get("metadata"), dict)
            self.assertIn("source", cell)
            cell_id = cell.get("id")
            self.assertIsInstance(cell_id, str)
            self.assertTrue(cell_id)
            self.assertNotIn(cell_id, seen_ids)
            seen_ids.add(cell_id)

        try:
            import nbformat
        except ImportError:
            return
        nb = nbformat.from_dict(self.raw)
        nbformat.validate(nb)

    def test_code_cells_have_cleared_outputs(self):
        code_cells = [c for c in self.raw["cells"] if c["cell_type"] == "code"]
        self.assertGreaterEqual(len(code_cells), 4)
        for cell in code_cells:
            with self.subTest(cell_id=cell.get("id")):
                self.assertEqual(cell.get("outputs"), [])
                self.assertIsNone(cell.get("execution_count"))

    def test_expected_tags_present_on_install_and_gpu_cells(self):
        def cell_source(cell):
            src = cell.get("source", "")
            return "".join(src) if isinstance(src, list) else src

        colab_cells = [
            c
            for c in self.raw["cells"]
            if c["cell_type"] == "code"
            and "colab-only" in c.get("metadata", {}).get("tags", [])
        ]
        self.assertEqual(len(colab_cells), 1)
        self.assertIn("policydiff[sim]", cell_source(colab_cells[0]))

        gpu_cells = [
            c
            for c in self.raw["cells"]
            if c["cell_type"] == "code"
            and "gpu" in c.get("metadata", {}).get("tags", [])
        ]
        self.assertEqual(len(gpu_cells), 1)
        gpu_src = cell_source(gpu_cells[0])
        self.assertIn("MUJOCO_GL", gpu_src)
        self.assertIn("vla", gpu_src)
        self.assertIn("smolvla", gpu_src.lower())

    def test_readme_contains_open_in_colab_badge(self):
        readme = README_PATH.read_text(encoding="utf-8")
        self.assertIn("colab-badge.svg", readme)
        self.assertIn(COLAB_URL, readme)

    def test_ci_workflow_defines_notebook_job(self):
        ci = CI_WORKFLOW_PATH.read_text(encoding="utf-8")
        self.assertIn("\n  notebook:\n", ci)
        self.assertIn("examples/quickstart.ipynb", ci)
        self.assertIn("colab-only", ci)
        self.assertIn("gpu", ci)
        self.assertIn("nbclient", ci)


if __name__ == "__main__":
    unittest.main()
