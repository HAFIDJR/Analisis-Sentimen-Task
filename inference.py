"""Inference sentimen dari teks ulasan baru menggunakan model yang tersimpan.

Model dimuat dari folder ``models/`` hasil pelatihan notebook
(``sentiment_analysis.ipynb``) tanpa pelatihan ulang. Preprocessing pada
inference mengikuti jenis model:

* pipeline sklearn (SVM / Logistic Regression) -> ``preprocess_classical``
* BiLSTM (``.keras`` + tokenizer JSON)          -> ``preprocess_deep``
* IndoBERT (folder ``save_pretrained``)         -> ``preprocess_transformer``

Contoh penggunaan:
    python inference.py --model svm --text "Aplikasinya bagus banget"
    python inference.py --model-type indobert --demo

Untuk LinearSVC tidak terdapat probabilitas kelas (decision score bukan
probabilitas), sehingga field probabilitas dinyatakan tidak tersedia secara
eksplisit — tidak dibuat-buat.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from src.preprocessing import preprocess_classical, preprocess_deep, preprocess_transformer
from src.utils import LABEL_NAMES, LABEL_TO_SENTIMENT, find_project_root

PROJECT_ROOT = find_project_root()
MODELS_DIR = PROJECT_ROOT / "models"

DEFAULT_MODEL_FILES = {
    "svm": MODELS_DIR / "svm_pipeline.joblib",
    "logistic_regression": MODELS_DIR / "logistic_regression_pipeline.joblib",
    "bilstm": MODELS_DIR / "bilstm_model.keras",
    "indobert": MODELS_DIR / "indobert",
}

DEMO_TEXTS: List[str] = [
    # Positif (5)
    "Aplikasinya bagus banget, belanja jadi lebih mudah.",
    "Pengiriman cepat dan banyak promo menarik.",
    "Saya sangat puas menggunakan aplikasi ini.",
    "Mantap, sekarang aplikasinya semakin lancar.",
    "Barang sampai dengan aman dan sesuai pesanan.",
    # Netral (5)
    "Aplikasi ini digunakan untuk belanja online.",
    "Saya baru saja menginstal aplikasi ini.",
    "Tampilan aplikasinya berubah setelah diperbarui.",
    "Ada fitur pembayaran menggunakan transfer bank.",
    "Pesanan saya sedang dalam proses pengiriman.",
    # Negatif (5)
    "Aplikasi sering error dan tidak bisa dibuka.",
    "Sangat kecewa karena pesanan saya dibatalkan.",
    "Setelah update aplikasi menjadi semakin lambat.",
    "Pelayanan customer service sangat buruk.",
    "Tidak bisa login padahal password sudah benar.",
    # Ambigu / negasi / informal (5)
    "Bagus sih, tapi ongkirnya mahal banget 😡",
    "Tidak buruk, lumayan lah buat belanja.",
    "Keren!!! Aplikasinya lemot tapi promoku habis 🙄",
    "Biasa aja, tidak jelek tidak bagus juga.",
    "MANTUL parahhh, gak nyesel belanja di sini 👍",
]


def _probabilities_to_dict(probs: Sequence) -> Dict[str, float]:  # type: ignore[type-arg]
    """Ubah vektor probabilitas menjadi dict {sentimen: probabilitas}."""
    return {LABEL_NAMES[i]: float(probs[i]) for i in range(len(LABEL_NAMES))}


class SentimentPredictor:
    """Pembungkus model tersimpan dengan preprocessing yang sesuai."""

    def __init__(self, model_type: str = "svm", model_path: Optional[Path] = None):
        self.model_type = model_type
        self.model_path = Path(model_path) if model_path else DEFAULT_MODEL_FILES[model_type]
        self.model = None
        self.tokenizer = None  # tokenizer Keras (BiLSTM) atau HF (IndoBERT)
        self.max_length = 128
        self._load()

    def _load(self) -> None:
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"File model tidak ditemukan: {self.model_path}\n"
                "Latih model terlebih dahulu melalui sentiment_analysis.ipynb "
                "(atau tentukan --model-type/--model yang benar)."
            )
        if self.model_type in ("svm", "logistic_regression", "sklearn"):
            import joblib

            self.model = joblib.load(self.model_path)
        elif self.model_type == "bilstm":
            import tensorflow as tf
            from tensorflow.keras.preprocessing.sequence import pad_sequences
            from tensorflow.keras.preprocessing.text import tokenizer_from_json

            self._pad_sequences = pad_sequences
            self.model = tf.keras.models.load_model(str(self.model_path))
            tokenizer_path = MODELS_DIR / "bilstm_tokenizer.json"
            config_path = MODELS_DIR / "bilstm_config.json"
            with open(tokenizer_path, encoding="utf-8") as fh:
                self.tokenizer = tokenizer_from_json(fh.read())
            if config_path.exists():
                with open(config_path, encoding="utf-8") as fh:
                    self.max_length = int(json.load(fh).get("max_length", 128))
        elif self.model_type == "indobert":
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self._torch = torch
            self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_path))
            self.model = AutoModelForSequenceClassification.from_pretrained(
                str(self.model_path)
            )
            self.model.eval()
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.model.to(self.device)
        else:
            raise ValueError(f"model_type tidak dikenal: {self.model_type!r}")

    def preprocess(self, text: str) -> str:
        """Terapkan preprocessing sesuai jenis model."""
        if self.model_type in ("svm", "logistic_regression", "sklearn"):
            return preprocess_classical(text)
        if self.model_type == "bilstm":
            return preprocess_deep(text)
        return preprocess_transformer(text)

    def predict(self, text: str) -> Dict[str, object]:
        """Prediksi satu teks. Mengembalikan dict berisi hasil lengkap."""
        cleaned = self.preprocess(text)
        probs: Optional[Dict[str, float]] = None

        if self.model_type in ("svm", "logistic_regression", "sklearn"):
            pred_label = int(self.model.predict([cleaned])[0])
            if hasattr(self.model, "predict_proba"):
                probs = _probabilities_to_dict(self.model.predict_proba([cleaned])[0])
        elif self.model_type == "bilstm":
            seq = self.tokenizer.texts_to_sequences([cleaned])
            padded = self._pad_sequences(seq, maxlen=self.max_length, padding="post")
            raw = self.model.predict(padded, verbose=0)[0]
            pred_label = int(np.argmax(raw))
            probs = _probabilities_to_dict(raw)
        else:  # indobert
            torch = self._torch
            enc = self.tokenizer(
                [cleaned], truncation=True, max_length=128,
                padding=True, return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                logits = self.model(**enc).logits[0]
            raw = torch.softmax(logits, dim=-1).cpu().numpy()
            pred_label = int(np.argmax(raw))
            probs = _probabilities_to_dict(raw)

        result: Dict[str, object] = {
            "input_text": text,
            "preprocessed_text": cleaned,
            "predicted_label": pred_label,
            "predicted_sentiment": LABEL_TO_SENTIMENT[pred_label],
            "confidence": probs[LABEL_TO_SENTIMENT[pred_label]] if probs else None,
            "probabilities": probs,  # None untuk SVM (tidak ada probabilitas)
        }
        return result

    def predict_batch(self, texts: List[str]) -> List[Dict[str, object]]:
        """Prediksi banyak teks sekaligus."""
        return [self.predict(text) for text in texts]


def predict_sentiment(
    text: str,
    model_type: str = "svm",
    predictor: Optional[SentimentPredictor] = None,
    model_path: Optional[Path] = None,
) -> Dict[str, object]:
    """Fungsi praktis: prediksi sentimen satu teks baru.

    Contoh:
        >>> predict_sentiment("Aplikasinya sangat bagus dan mudah digunakan")
    """
    predictor = predictor or SentimentPredictor(model_type=model_type, model_path=model_path)
    return predictor.predict(text)


def format_prediction(result: Dict[str, object]) -> str:
    """Format hasil prediksi menjadi teks yang mudah dibaca."""
    lines = [
        f"Teks masukan     : {result['input_text']}",
        f"Teks preprocessing: {result['preprocessed_text']}",
        f"Prediksi sentimen: {result['predicted_sentiment']}",
    ]
    if result["probabilities"] is not None:
        prob_text = ", ".join(
            f"{k}={v:.3f}" for k, v in result["probabilities"].items()  # type: ignore[union-attr]
        )
        lines.append(f"Probabilitas     : {prob_text}")
        lines.append(f"Confidence       : {result['confidence']:.3f}")
    else:
        lines.append("Probabilitas     : tidak tersedia (LinearSVC tidak menghasilkan probabilitas)")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inference sentimen ulasan Shopee.")
    parser.add_argument("--model-type", default="svm",
                        choices=["svm", "logistic_regression", "bilstm", "indobert", "sklearn"])
    parser.add_argument("--model", default=None, help="Path file/folder model kustom")
    parser.add_argument("--text", nargs="+", help="Teks yang akan diprediksi")
    parser.add_argument("--demo", action="store_true",
                        help="Jalankan 20 contoh inference bawaan")
    args = parser.parse_args()

    predictor = SentimentPredictor(
        model_type=args.model_type,
        model_path=Path(args.model) if args.model else None,
    )
    texts = DEMO_TEXTS if args.demo else (args.text or DEMO_TEXTS)
    for text in texts:
        print(format_prediction(predictor.predict(text)))
        print("-" * 70)


if __name__ == "__main__":
    main()
