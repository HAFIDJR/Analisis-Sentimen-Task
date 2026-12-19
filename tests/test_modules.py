"""Unit test modul src/ — dijalankan tanpa dataset eksternal.

Jalankan dengan:  python -m pytest tests/ -q   (atau python -m unittest)
Teks contoh di file ini adalah string uji singkat untuk verifikasi fungsi,
bukan dataset penelitian.
"""

import unittest

import pandas as pd

from src.evaluation import compute_metrics, per_class_metrics
from src.preprocessing import (
    add_sentiment_labels,
    clean_reviews_dataframe,
    preprocess_classical,
    preprocess_deep,
    preprocess_transformer,
    rating_to_label,
)
from src.utils import check_text_overlap


class TestRatingLabeling(unittest.TestCase):
    def test_mapping(self):
        self.assertEqual(rating_to_label(1), 0)
        self.assertEqual(rating_to_label(2), 0)
        self.assertEqual(rating_to_label(3), 1)
        self.assertEqual(rating_to_label(4), 2)
        self.assertEqual(rating_to_label(5), 2)

    def test_invalid(self):
        self.assertIsNone(rating_to_label(0))
        self.assertIsNone(rating_to_label(6))
        self.assertIsNone(rating_to_label("x"))
        self.assertIsNone(rating_to_label(None))


class TestPreprocessing(unittest.TestCase):
    def test_negation_preserved_classical(self):
        result = preprocess_classical("Aplikasi ini TIDAK bisa dibuka, gak bisa login!")
        self.assertIn("tidak", result.split())
        self.assertNotIn("bisa dibuka", result)  # stemming boleh mengubah bentuk

    def test_slang_normalization(self):
        result = preprocess_classical("apk nya lemot bgt, ongkir mahal")
        self.assertIn("aplikasi", result.split())
        self.assertIn("lambat", result.split())
        self.assertIn("banget", result.split())
        self.assertIn("ongkos", result.split())

    def test_emoji_becomes_text_not_deleted(self):
        result = preprocess_classical("Bagus banget 👍👍")
        self.assertIn("bagus", result.split())

    def test_url_and_mention_removed(self):
        result = preprocess_classical("cek https://toko.example/x @shopee_id bagus")
        self.assertNotIn("https", result)
        self.assertNotIn("@", result)

    def test_transformer_keeps_punctuation_and_case(self):
        result = preprocess_transformer("Aplikasinya Bagus Banget!!! 😍")
        self.assertIn("!!!", result)

    def test_deep_keeps_stopwords_and_negation(self):
        result = preprocess_deep("Aplikasi ini tidak bagus dan sangat lambat")
        tokens = result.split()
        self.assertIn("tidak", tokens)
        self.assertIn("dan", tokens)  # deep learning mempertahankan kata fungsi


class TestCleaning(unittest.TestCase):
    def test_clean_dataframe_deduplicates(self):
        raw = pd.DataFrame({
            "reviewId": ["a", "a", "b", "c", "d"],
            "content": ["Bagus banget aplikasinya", "Bagus banget aplikasinya",
                        "   ", "jelek sekali", "biasa saja"],
            "score": [5, 5, 4, 1, 3],
        })
        clean, report = clean_reviews_dataframe(raw)
        self.assertEqual(report["awal"], 5)
        self.assertEqual(len(clean), 3)  # duplikat reviewId + teks kosong dibuang

    def test_add_sentiment_labels(self):
        df = pd.DataFrame({"score": [1, 3, 5]})
        labelled = add_sentiment_labels(df)
        self.assertEqual(list(labelled["label"]), [0, 1, 2])
        self.assertEqual(list(labelled["sentiment"]), ["Negatif", "Netral", "Positif"])


class TestEvaluation(unittest.TestCase):
    def test_compute_metrics_perfect(self):
        y_true = [0, 1, 2, 0, 1, 2]
        metrics = compute_metrics(y_true, y_true)
        self.assertAlmostEqual(metrics["accuracy"], 1.0)
        self.assertAlmostEqual(metrics["f1_macro"], 1.0)

    def test_per_class_metrics_shape(self):
        df = per_class_metrics([0, 1, 2, 0, 1, 2], [0, 1, 2, 0, 2, 2])
        self.assertEqual(list(df["Kelas"]), ["Negatif", "Netral", "Positif"])
        self.assertEqual(len(df), 3)


class TestUtils(unittest.TestCase):
    def test_overlap_detection(self):
        clean = check_text_overlap(["a b", "c d"], ["e f", "g h"])
        self.assertFalse(clean["has_leakage"])
        leaked = check_text_overlap(["a b"], ["a b"])
        self.assertTrue(leaked["has_leakage"])
        self.assertEqual(leaked["n_overlap"], 1)


if __name__ == "__main__":
    unittest.main()
