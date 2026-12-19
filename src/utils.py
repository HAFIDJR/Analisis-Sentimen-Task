"""Utilitas umum proyek: konfigurasi label, seed, dan validasi submission.

Modul ini tidak bergantung pada TensorFlow/PyTorch secara langsung agar
tetap dapat diimpor di lingkungan CPU ringan. Seed untuk framework deep
learning diterapkan secara oportunistik apabila library tersebut terpasang.
"""

from __future__ import annotations

import gc
import json
import os
import random
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Konfigurasi label (KONSISTEN di seluruh proyek)
# Negatif = 0, Netral = 1, Positif = 2
# Urutan ini dipakai untuk confusion matrix dan classification report.
# ---------------------------------------------------------------------------
LABEL_TO_SENTIMENT: Dict[int, str] = {0: "Negatif", 1: "Netral", 2: "Positif"}
SENTIMENT_TO_LABEL: Dict[str, int] = {v: k for k, v in LABEL_TO_SENTIMENT.items()}
LABEL_NAMES: List[str] = [LABEL_TO_SENTIMENT[i] for i in sorted(LABEL_TO_SENTIMENT)]
LABEL_COLORS: Dict[str, str] = {
    "Positif": "#2ECC71",
    "Netral": "#F39C12",
    "Negatif": "#E74C3C",
}
DEFAULT_SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def set_seed(seed: int = DEFAULT_SEED) -> None:
    """Tetapkan seed global untuk reproduktibilitas.

    Menerapkan seed pada Python ``random``, NumPy, dan, apabila tersedia,
    TensorFlow dan PyTorch. Catatan: beberapa operasi GPU (misalnya algoritma
    atomik pada CUDA) tidak sepenuhnya deterministik meskipun seed tetap;
    lihat dokumentasi masing-masing framework.

    Parameters
    ----------
    seed : int
        Nilai seed yang digunakan di seluruh proyek (default 42).
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:  # TensorFlow bersifat opsional pada modul utilitas ini.
        import tensorflow as tf

        tf.random.set_seed(seed)
    except Exception:  # pragma: no cover - dependensi opsional
        pass

    try:  # PyTorch bersifat opsional pada modul utilitas ini.
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:  # pragma: no cover - dependensi opsional
        pass


def ensure_directories(base_path: Optional[Path] = None) -> Dict[str, Path]:
    """Buat struktur folder proyek apabila belum ada.

    Returns
    -------
    dict[str, Path]
        Pemetaan nama folder logis ke path absolutnya.
    """
    root = Path(base_path) if base_path is not None else PROJECT_ROOT
    dirs = {
        "raw": root / "data" / "raw",
        "processed": root / "data" / "processed",
        "models": root / "models",
        "indobert": root / "models" / "indobert",
        "figures": root / "reports" / "figures",
        "classification_reports": root / "reports" / "classification_reports",
        "reports": root / "reports",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def save_json(data: dict, path) -> Path:
    """Simpan dictionary ke file JSON (membuat folder induk bila perlu)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)
    return path


def load_json(path) -> dict:
    """Muat dictionary dari file JSON."""
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def get_device_info() -> Dict[str, str]:
    """Kembalikan informasi perangkat (CPU/GPU) yang tersedia.

    TensorFlow dan PyTorch bersifat opsional; fungsi ini tidak gagal apabila
    salah satu library belum terpasang.
    """
    info: Dict[str, str] = {"tensorflow": "tidak terpasang", "pytorch": "tidak terpasang"}
    try:
        import tensorflow as tf

        gpus = tf.config.list_physical_devices("GPU")
        info["tensorflow"] = (
            f"{len(gpus)} GPU: {[g.name for g in gpus]}" if gpus else "CPU only"
        )
    except Exception:
        pass
    try:
        import torch

        info["pytorch"] = (
            f"cuda: {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else "CPU only"
        )
    except Exception:
        pass
    return info


def cleanup_memory() -> None:
    """Bersihkan memori antar-pelatihan model berat (best-effort)."""
    gc.collect()
    try:
        import tensorflow as tf

        tf.keras.backend.clear_session()
    except Exception:  # pragma: no cover - dependensi opsional
        pass
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # pragma: no cover - dependensi opsional
        pass


def find_project_root(start: Optional[Path] = None) -> Path:
    """Cari root proyek berdasarkan keberadaan folder ``src/preprocessing.py``.

    Membantu notebook berjalan baik di Google Colab (cwd berbeda) maupun lokal.
    """
    current = Path(start).resolve() if start else Path.cwd().resolve()
    for parent in [current, *current.parents]:
        if (parent / "src" / "preprocessing.py").exists():
            return parent
    return PROJECT_ROOT


def check_text_overlap(
    train_texts: Sequence[str], test_texts: Sequence[str]
) -> Dict[str, object]:
    """Periksa tumpang-tindih teks identik antara train dan test.

    Teks diasumsikan sudah dalam bentuk ternormalisasi (lowercase, spasi
    tunggal) agar perbandingan adil. Kembalikan jumlah dan contoh overlap.
    """
    train_set = set(train_texts)
    test_set = set(test_texts)
    overlap = train_set.intersection(test_set)
    return {
        "n_train_unique": len(train_set),
        "n_test_unique": len(test_set),
        "n_overlap": len(overlap),
        "overlap_examples": sorted(overlap)[:5],
        "has_leakage": len(overlap) > 0,
    }


def validate_submission(
    root: Optional[Path] = None,
    comparison_csv: Optional[Path] = None,
) -> pd.DataFrame:
    """Validasi otomatis kesiapan submission berdasarkan artefak di disk.

    Status yang digunakan: ``PASS``, ``FAIL``, dan ``NOT VERIFIED``.
    Item hanya dinyatakan ``PASS`` apabila artefak/bukti benar-benar ada.
    Apabila artefak belum ada, statusnya ``NOT VERIFIED`` (bukan PASS) agar
    tidak ada klaim yang belum terbukti. Ambang akurasi dibaca dari
    ``reports/model_comparison.csv`` apabila tersedia.
    """
    root = Path(root) if root is not None else find_project_root()
    raw_csv = root / "data" / "raw" / "shopee_reviews_raw.csv"
    clean_csv = root / "data" / "processed" / "shopee_reviews_clean.csv"
    comparison = Path(comparison_csv) if comparison_csv else root / "reports" / "model_comparison.csv"

    rows: List[Tuple[str, str, str, str]] = []

    def add(kategori: str, kriteria: str, status: str, keterangan: str) -> None:
        rows.append((kategori, kriteria, status, keterangan))

    # --- Artefak dasar -----------------------------------------------------
    add("Wajib", "Kode scraping tersedia (scraping.py)", 
        "PASS" if (root / "scraping.py").exists() else "FAIL",
        "scraping.py di root proyek")
    add("Wajib", "Notebook utama tersedia",
        "PASS" if (root / "sentiment_analysis.ipynb").exists() else "FAIL",
        "sentiment_analysis.ipynb")
    add("Wajib", "requirements.txt tersedia",
        "PASS" if (root / "requirements.txt").exists() else "FAIL", "")
    add("Wajib", "README.md tersedia",
        "PASS" if (root / "README.md").exists() and (root / "README.md").stat().st_size > 200 else "FAIL", "")

    # --- Dataset -----------------------------------------------------------
    n_raw = n_clean = None
    if raw_csv.exists():
        try:
            n_raw = int(pd.read_csv(raw_csv, usecols=["reviewId"]).shape[0])
        except Exception:
            try:
                n_raw = int(sum(1 for _ in open(raw_csv, encoding="utf-8")) - 1)
            except Exception:
                n_raw = None
    add("Wajib", "Dataset hasil scraping (CSV) tersedia", 
        "PASS" if n_raw is not None else "NOT VERIFIED",
        f"data/raw/shopee_reviews_raw.csv ({n_raw} baris)" if n_raw is not None else "jalankan scraping.py")
    add("Wajib", "Dataset mentah minimal 3.000 sampel",
        "PASS" if (n_raw or 0) >= 3000 else ("FAIL" if n_raw is not None else "NOT VERIFIED"),
        f"n={n_raw}" if n_raw is not None else "belum ada data")

    n_classes = None
    if clean_csv.exists():
        try:
            clean = pd.read_csv(clean_csv)
            n_clean = len(clean)
            if "label" in clean.columns:
                n_classes = int(clean["label"].nunique())
                # Kriteria ini khusus label: kolom tambahan hasil notebook
                # (mis. metrik EDA yang hanya ada di training set) boleh kosong.
                miss = int(clean["label"].isna().sum())
        except Exception:
            n_clean, miss = None, None
    else:
        miss = None
    add("Wajib", "Dataset bersih minimal 10.000 sampel (target bintang 5)",
        "PASS" if (n_clean or 0) >= 10000 else ("FAIL" if n_clean is not None else "NOT VERIFIED"),
        f"n={n_clean}" if n_clean is not None else "jalankan notebook")
    add("Wajib", "Dataset bersih minimal 3.000 sampel (kriteria minimum)",
        "PASS" if (n_clean or 0) >= 3000 else ("FAIL" if n_clean is not None else "NOT VERIFIED"),
        f"n={n_clean}" if n_clean is not None else "belum ada data bersih")
    add("Wajib", "Minimal tiga kelas sentimen",
        "PASS" if (n_classes or 0) >= 3 else ("FAIL" if n_classes is not None else "NOT VERIFIED"),
        f"kelas={n_classes}" if n_classes is not None else "")
    add("Wajib", "Tidak ada missing value pada label dataset bersih",
        "PASS" if miss == 0 else ("FAIL" if miss else "NOT VERIFIED"),
        f"missing={miss}" if miss is not None else "")

    # --- Model & evaluasi ----------------------------------------------------
    model_files = {
        "Linear SVM (joblib)": root / "models" / "svm_pipeline.joblib",
        "Logistic Regression (joblib)": root / "models" / "logistic_regression_pipeline.joblib",
        "BiLSTM (keras)": root / "models" / "bilstm_model.keras",
        "IndoBERT (folder model)": root / "models" / "indobert" / "config.json",
    }
    n_models_saved = 0
    for name, path in model_files.items():
        ok = path.exists()
        n_models_saved += int(ok)
        add("Wajib/Maksimal", f"Model tersimpan: {name}", "PASS" if ok else "NOT VERIFIED", str(path.relative_to(root)))

    add("Wajib", "Kode inference tersedia (inference.py)",
        "PASS" if (root / "inference.py").exists() else "FAIL", "")
    add("Wajib", "Classification report tersedia",
        "PASS" if list((root / "reports" / "classification_reports").glob("*.txt")) else "NOT VERIFIED", "")
    add("Wajib", "Confusion matrix tersedia (figure)",
        "PASS" if list((root / "reports" / "figures").glob("*confusion*")) else "NOT VERIFIED", "")

    # --- Metrik dari model_comparison.csv ----------------------------------
    metrics_status = "NOT VERIFIED"
    n_schemes = n_ge85 = n_all_ge85 = n_gt92 = 0
    detail = "jalankan eksperimen hingga reports/model_comparison.csv terbentuk"
    if comparison.exists():
        try:
            comp = pd.read_csv(comparison)
            metrics_status = "PASS"
            n_schemes = len(comp)
            test_col = next((c for c in comp.columns if "Test Accuracy" in c), None)
            train_col = next((c for c in comp.columns if "Train Accuracy" in c), None)
            if test_col:
                n_ge85 = int((comp[test_col] >= 0.85).sum())
                n_all_ge85 = int(bool((comp[test_col] >= 0.85).all()))
                if train_col:
                    n_gt92 = int(((comp[test_col] > 0.92) & (comp[train_col] > 0.92)).sum())
                detail = (f"{n_schemes} skema; {n_ge85} skema test>=85%; "
                          f"semua>=85%: {bool(n_all_ge85)}; train&test>92%: {n_gt92} skema")
        except Exception as exc:  # pragma: no cover
            detail = f"gagal membaca {comparison}: {exc}"
    add("Wajib", "Minimal 3 skema pelatihan dieksekusi",
        "PASS" if n_schemes >= 3 else ("FAIL" if metrics_status == "PASS" else "NOT VERIFIED"), detail)
    add("Maksimal", "Minimal 3 skema test accuracy >= 85%",
        "PASS" if n_ge85 >= 3 else ("FAIL" if metrics_status == "PASS" else "NOT VERIFIED"), detail)
    add("Maksimal", "Seluruh skema test accuracy >= 85%",
        "PASS" if n_all_ge85 and n_schemes >= 3 else ("FAIL" if metrics_status == "PASS" else "NOT VERIFIED"), detail)
    add("Maksimal", "Minimal 1 skema train & test accuracy > 92%",
        "PASS" if n_gt92 >= 1 else ("FAIL" if metrics_status == "PASS" else "NOT VERIFIED"), detail)
    add("Maksimal", "Algoritma Deep Learning digunakan (BiLSTM/IndoBERT)",
        "PASS" if (model_files["BiLSTM (keras)"].exists() or model_files["IndoBERT (folder model)"].exists())
        else "NOT VERIFIED", "lihat model tersimpan di atas")

    # Output notebook dieksekusi tidak dapat diverifikasi dari filesystem
    # secara andal sehingga dinyatakan NOT VERIFIED apa adanya.
    add("Wajib", "Notebook memiliki output hasil eksekusi",
        "NOT VERIFIED", "periksa langsung/trust notebook setelah dijalankan penuh")

    df = pd.DataFrame(rows, columns=["Kategori", "Kriteria", "Status", "Keterangan"])
    return df


def print_submission_checklist(df: pd.DataFrame) -> None:
    """Cetak checklist validasi dalam format yang mudah dibaca di notebook."""
    for _, row in df.iterrows():
        marker = {"PASS": "✅ PASS", "FAIL": "❌ FAIL", "NOT VERIFIED": "⚪ NOT VERIFIED"}[row["Status"]]
        print(f"[{marker}] ({row['Kategori']}) {row['Kriteria']} — {row['Keterangan']}")
