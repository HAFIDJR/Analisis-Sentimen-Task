"""Unit test skrip package_submission.py (berkas uji dibuat di folder temp)."""

import csv
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from package_submission import check_submission_files, create_zip  # noqa: E402


def write_minimal_notebook(root: Path, executed: bool) -> None:
    code_cell = {"cell_type": "code", "execution_count": 1 if executed else None,
                 "metadata": {}, "outputs": ([{"output_type": "stream", "name": "stdout",
                                               "text": ["ok\n"]}] if executed else []),
                 "source": ["predict_sentiment('contoh')"]}
    nb = {"cells": [
        {"cell_type": "markdown", "metadata": {},
         "source": ["## 26. Model Inference\n", "predict_sentiment()"]},
        code_cell,
    ], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}
    (root / "sentiment_analysis.ipynb").write_text(
        json.dumps(nb), encoding="utf-8")


def build_compliant_tree(root: Path) -> None:
    (root / "data" / "raw").mkdir(parents=True)
    write_minimal_notebook(root, executed=True)
    (root / "scraping.py").write_text("# scraping\n", encoding="utf-8")
    (root / "requirements.txt").write_text("pandas\n", encoding="utf-8")
    with open(root / "data" / "raw" / "shopee_reviews_raw.csv", "w",
              newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["reviewId", "content", "score"])
        for i in range(3001):
            writer.writerow([f"id{i}", "ulasan bagus sekali", 5])


class TestPackageSubmission(unittest.TestCase):
    def test_compliant_tree_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build_compliant_tree(root)
            results = check_submission_files(root)
            statuses = {r["Kriteria"]: r["Status"] for r in results}
            self.assertTrue(all(s == "PASS" for s in statuses.values()),
                            msg=str(results))

    def test_missing_dataset_and_outputs_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data" / "raw").mkdir(parents=True)
            write_minimal_notebook(root, executed=False)
            (root / "scraping.py").write_text("# scraping\n", encoding="utf-8")
            (root / "requirements.txt").write_text("pandas\n", encoding="utf-8")
            results = check_submission_files(root)
            failing = {r["Kriteria"] for r in results if r["Status"] == "FAIL"}
            self.assertTrue(any("Dataset" in k for k in failing))
            self.assertTrue(any("output" in k.lower() for k in failing))

    def test_create_zip_single_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build_compliant_tree(root)
            (root / "src").mkdir()
            (root / "src" / "preprocessing.py").write_text("# modul\n", encoding="utf-8")
            zip_path = create_zip(root)
            self.assertTrue(zip_path.exists())
            with zipfile.ZipFile(zip_path) as zf:
                names = zf.namelist()
            self.assertTrue(names)
            self.assertTrue(all(n.startswith("submission-analisis-sentimen-shopee/")
                                for n in names), msg=str(names))
            self.assertIn("submission-analisis-sentimen-shopee/sentiment_analysis.ipynb",
                          names)
            self.assertIn("submission-analisis-sentimen-shopee/data/raw/shopee_reviews_raw.csv",
                          names)


if __name__ == "__main__":
    unittest.main()
