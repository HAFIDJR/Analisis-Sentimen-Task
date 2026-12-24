"""Validasi & pembuatan ZIP submission Dicoding (1 folder terkompresi).

Memeriksa kriteria berkas submission:
  1. Notebook pelatihan model       : sentiment_analysis.ipynb
  2. Kode scraping .py atau .ipynb  : scraping.py dan/atau scraping.ipynb
  3. requirements.txt
  4. Dataset hasil scraping .csv   : data/raw/*.csv (minimal 3.000 baris data)
  5. (Opsional) Cell inference di notebook pelatihan
  6. Notebook sudah dijalankan sehingga output sel kode tersedia
     (reviewer tidak perlu menjalankan ulang untuk melihat hasil).

Skrip hanya membuat ZIP apabila seluruh kriteria utama terpenuhi; apabila
ada yang kurang, skrip mencetak daftar yang belum lengkap dan keluar dengan
kode 1 tanpa membuat arsip. Dengan demikian tidak ada berkas yang terlewat
saat pengiriman.

Penggunaan:
    python package_submission.py                 # validasi + buat ZIP
    python package_submission.py --check         # validasi saja, tanpa ZIP
    python package_submission.py --force
        # buat ZIP meski validasi gagal (ZIP TIDAK LENGKAP — hanya untuk
        # pratinjau struktur; jangan diunggah sebagai submission final)
    python package_submission.py --include-indobert
        # ikutkan folder models/indobert/ (ukuran ratusan MB; mode default
        # mengecualikannya karena melebihi batas ukuran berkas umum)

Hasil: submission-analisis-sentimen-shopee.zip berisi satu folder
``submission-analisis-sentimen-shopee/`` yang siap diunggah.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import zipfile
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent
ZIP_NAME = "submission-analisis-sentimen-shopee.zip"
ZIP_FOLDER = "submission-analisis-sentimen-shopee"
MIN_DATASET_ROWS = 3000

# Berkas/folder yang selalu disertakan bila ada
ALWAYS_INCLUDE = [
    "sentiment_analysis.ipynb",
    "scraping.py",
    "scraping.ipynb",
    "requirements.txt",
    "inference.py",
    "README.md",
    "CARA_MENJALANKAN_DI_COLAB.md",
    "package_submission.py",
]
ALWAYS_INCLUDE_DIRS = ["src"]


def check_notebook_outputs(nb_path: Path) -> Dict[str, object]:
    """Periksa apakah notebook sudah dieksekusi (output sel tersedia)."""
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
    executed = sum(1 for c in code_cells if c.get("execution_count") is not None)
    with_outputs = sum(1 for c in code_cells if c.get("outputs"))
    return {
        "n_code_cells": len(code_cells),
        "n_executed": executed,
        "n_with_outputs": with_outputs,
        "fully_executed": executed == len(code_cells) and len(code_cells) > 0,
    }


def count_csv_rows(csv_path: Path) -> int:
    """Hitung baris data CSV (tanpa header) secara efisien."""
    with open(csv_path, newline="", encoding="utf-8", errors="ignore") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if header is None:
            return 0
        return sum(1 for _ in reader)


def find_dataset(root: Path) -> "Path | None":
    """Temukan dataset scraping: utamakan data/raw/*.csv, lalu *.csv lain."""
    candidates = sorted((root / "data" / "raw").glob("*.csv"))
    if candidates:
        return candidates[0]
    printable = [
        p for p in root.rglob("*.csv")
        if ".git" not in p.parts and "reports" not in p.parts
    ]
    return printable[0] if printable else None


def check_submission_files(root: Path = ROOT) -> List[Dict[str, str]]:
    """Kembalikan daftar hasil pemeriksaan untuk setiap kriteria berkas."""
    results: List[Dict[str, str]] = []

    def add(kriteria: str, status: str, keterangan: str) -> None:
        results.append({"Kriteria": kriteria, "Status": status, "Keterangan": keterangan})

    # 1) Notebook pelatihan
    training_nb = root / "sentiment_analysis.ipynb"
    nb_ok = training_nb.exists()
    add("Notebook pelatihan model (.ipynb)", "PASS" if nb_ok else "FAIL",
        "sentiment_analysis.ipynb" if nb_ok else "berkas tidak ditemukan")

    # 2) Kode scraping
    scraping_ok = (root / "scraping.py").exists() or (root / "scraping.ipynb").exists()
    add("Kode scraping (.py/.ipynb)", "PASS" if scraping_ok else "FAIL",
        "scraping.py + scraping.ipynb tersedia" if scraping_ok else "tidak ada kode scraping")

    # 3) requirements.txt
    req_ok = (root / "requirements.txt").exists()
    add("requirements.txt", "PASS" if req_ok else "FAIL",
        "" if req_ok else "berkas tidak ditemukan")

    # 4) Dataset hasil scraping
    dataset = find_dataset(root)
    if dataset is None:
        add("Dataset hasil scraping (.csv)", "FAIL",
            "tidak ditemukan — jalankan scraping.py / scraping.ipynb terlebih dahulu")
    else:
        n_rows = count_csv_rows(dataset)
        add("Dataset hasil scraping (.csv)",
            "PASS" if n_rows >= MIN_DATASET_ROWS else "FAIL",
            f"{dataset.relative_to(root)} ({n_rows:,} baris data, minimum {MIN_DATASET_ROWS:,})")

    # 5) Inference cell (opsional, saran ke-6)
    inference_ok = False
    if nb_ok:
        nb_text = training_nb.read_text(encoding="utf-8", errors="ignore").lower()
        inference_ok = "model inference" in nb_text and "predict_sentiment" in nb_text
    add("Cell inference pada notebook pelatihan (opsional)",
        "PASS" if inference_ok else "FAIL",
        "Bagian 26 Model Inference + predict_sentiment()" if inference_ok
        else "tidak ditemukan pada sentiment_analysis.ipynb")

    # 6) Output eksekusi notebook
    if nb_ok:
        info = check_notebook_outputs(training_nb)
        fully = info["fully_executed"]
        add("Notebook telah dijalankan (output tersedia)",
            "PASS" if fully else "FAIL",
            f"{info['n_executed']}/{info['n_code_cells']} sel kode dieksekusi, "
            f"{info['n_with_outputs']} sel beroutput"
            + ("" if fully else " — jalankan Runtime → Run all di Colab lalu simpan notebook-nya"))
    else:
        add("Notebook telah dijalankan (output tersedia)", "FAIL", "notebook tidak ada")

    return results


def print_checklist(results: List[Dict[str, str]]) -> bool:
    """Cetak checklist; kembalikan True bila seluruh kriteria utama PASS."""
    main_ok = True
    for row in results:
        marker = {"PASS": "✅ PASS", "FAIL": "❌ FAIL"}[row["Status"]]
        print(f"[{marker}] {row['Kriteria']} — {row['Keterangan']}")
        if row["Status"] != "PASS" and "opsional" not in row["Kriteria"]:
            main_ok = False
    return main_ok


def collect_files(root: Path, include_indobert: bool = False) -> List[Path]:
    """Kumpulkan berkas yang akan masuk ke ZIP submission."""
    files: List[Path] = []
    for name in ALWAYS_INCLUDE:
        path = root / name
        if path.exists():
            files.append(path)
    for dirname in ALWAYS_INCLUDE_DIRS:
        directory = root / dirname
        if directory.exists():
            files.extend(p for p in directory.rglob("*") if p.is_file()
                         and "__pycache__" not in p.parts)
    # Dataset mentah + dataset bersih (bila ada)
    files.extend(sorted((root / "data" / "raw").glob("*.csv")))
    clean_csv = root / "data" / "processed" / "shopee_reviews_clean.csv"
    if clean_csv.exists():
        files.append(clean_csv)
    # Laporan ringkasan + figur (bila ada)
    comparison = root / "reports" / "model_comparison.csv"
    if comparison.exists():
        files.append(comparison)
    figures_dir = root / "reports" / "figures"
    if figures_dir.exists():
        files.extend(p for p in figures_dir.glob("*.png"))
    # Model non-IndoBERT (pipeline sklearn, BiLSTM, json konfigurasi/label)
    models_dir = root / "models"
    if models_dir.exists():
        for pattern in ("*.joblib", "*.keras", "label_mapping.json", "model_config.json"):
            files.extend(sorted(models_dir.glob(pattern)))
    if include_indobert and (models_dir / "indobert").exists():
        files.extend(p for p in (models_dir / "indobert").rglob("*") if p.is_file())
    # Hindari duplikasi sambil mempertahankan urutan
    seen, unique = set(), []
    for path in files:
        key = str(path)
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return unique


def create_zip(root: Path, include_indobert: bool = False) -> Path:
    """Buat ZIP satu folder submission dan kembalikan path arsipnya."""
    zip_path = root / ZIP_NAME
    files = collect_files(root, include_indobert=include_indobert)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in files:
            arcname = Path(ZIP_FOLDER) / path.relative_to(root)
            zf.write(path, arcname)
    return zip_path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validasi berkas submission dan buat ZIP 1 folder.")
    parser.add_argument("--check", action="store_true",
                        help="Hanya validasi, tidak membuat ZIP")
    parser.add_argument("--force", action="store_true",
                        help="Buat ZIP meski ada kriteria FAIL (ZIP tidak lengkap; "
                             "jangan diunggah sebagai submission final)")
    parser.add_argument("--include-indobert", action="store_true",
                        help="Ikutkan folder models/indobert/ (ratusan MB)")
    args = parser.parse_args()

    print("=== Validasi berkas submission ===")
    results = check_submission_files(ROOT)
    main_ok = print_checklist(results)

    if args.check:
        print("\nMode --check: ZIP tidak dibuat.")
        return 0 if main_ok else 1

    if not main_ok and not args.force:
        print("\n❌ Belum semua kriteria utama terpenuhi — ZIP tidak dibuat. "
              "Lengkapi item FAIL di atas (jalankan scraping dan "
              "Runtime → Run all pada notebook di Colab), lalu jalankan lagi.")
        return 1
    if not main_ok and args.force:
        print("\n⚠️  MODE --force: validasi GAGAL pada item di atas, tetapi ZIP "
              "tetap dibuat sesuai permintaan. ZIP ini TIDAK LENGKAP dan "
              "JANGAN diunggah sebagai submission final sebelum dataset CSV "
              "dan output eksekusi notebook dilengkapi.")

    zip_path = create_zip(ROOT, include_indobert=args.include_indobert)
    size_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"\n✅ ZIP dibuat: {zip_path.name} ({size_mb:.1f} MB)")
    print(f"   Berisi satu folder: {ZIP_FOLDER}/")
    if main_ok:
        print("   Unggah berkas ZIP ini sebagai berkas submission Anda.")
    else:
        print("   ⚠️ ZIP pratinjau TIDAK LENGKAP (mode --force) — lengkapi item FAIL "
              "lalu jalankan ulang tanpa --force sebelum mengunggahnya.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
