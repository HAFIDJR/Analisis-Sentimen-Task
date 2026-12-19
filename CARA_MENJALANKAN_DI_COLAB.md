# Cara Menjalankan Proyek di Google Colab

Panduan langkah demi langkah menjalankan proyek ini di Google Colab, mulai dari
membuka notebook sampai seluruh pipeline (scraping → pelatihan 4 model → inference)
selesai dan artefaknya aman tersimpan.

## Prasyarat

- Akun Google (untuk membuka Colab dan, bila ingin menyimpan permanen, Google Drive).
- Koneksi internet — Colab memilikinya secara bawaan, termasuk untuk mengunduh
  model IndoBERT dari Hugging Face pada Bagian 20 notebook.

## Langkah 1 — Atur runtime (GPU untuk IndoBERT)

1. Buka [colab.research.google.com](https://colab.research.google.com).
2. Menu **Runtime → Change runtime type**.
3. Pilih **T4 GPU** (atau GPU apa pun yang tersedia), lalu **Save**.

> Scraping dan model Machine Learning klasik (SVM, Logistic Regression) dan BiLSTM
> sebenarnya bisa berjalan di CPU, tetapi fine-tuning IndoBERT di CPU murni dapat
> memakan waktu berjam-jam. Dengan GPU T4, seluruh notebook umumnya selesai jauh lebih
> cepat. Notebook mendeteksi GPU secara otomatis dan menyesuaikan batch size.

## Langkah 2 — Ambil kode proyek ke Colab

Ada dua cara. **Cara A (disarankan)** menaruh proyek di Google Drive agar semua hasil
(scraping, model, laporan) **tidak hilang** saat runtime Colab mati/terputus.

### Cara A — Clone ke Google Drive (persisten)

Buat notebook kosong baru, lalu jalankan sel berikut:

```python
from google.colab import drive
drive.mount("/content/drive")
```

```bash
git clone -b arena/2b8ebfbb-analisis-sentimen-task https://github.com/HAFIDJR/Analisis-Sentimen-Task.git /content/drive/MyDrive/Analisis-Sentimen-Task
```

```python
%cd /content/drive/MyDrive/Analisis-Sentimen-Task
```

Catatan:

- Setelah pull request digabungkan ke `main` dan branch fitur dihapus, hapus opsi
  `-b arena/2b8ebfbb-analisis-sentimen-task` dari perintah `git clone`.
- Folder di Drive sedikit lebih lambat daripada `/content`, tetapi hasilnya permanen.
  Ini pilihan yang tepat karena scraping dan pelatihan IndoBERT berjalan lama.

### Cara B — Clone langsung di runtime (lebih cepat, tidak persisten)

```bash
git clone -b arena/2b8ebfbb-analisis-sentimen-task https://github.com/HAFIDJR/Analisis-Sentimen-Task.git
```

```python
%cd Analisis-Sentimen-Task
```

> Cara B cocok untuk uji coba cepat. Semua berkas di `/content` akan hilang ketika
> runtime berhenti, jadi unduh `data/`, `models/`, dan `reports/` secara manual
> sebelum sesi berakhir bila diperlukan.

## Langkah 3 — Jalankan scraping (sekali saja)

Buka `scraping.ipynb` dari folder proyek (panel Files di kiri, atau menu
**File → Open notebook** lalu pilih berkasnya), lalu **Runtime → Run all**.

Untuk uji coba cepat, ubah dulu `TARGET_REVIEWS = 40000` menjadi misalnya `3000`.
Scraping 40.000 ulasan dapat memakan waktu puluhan menit; biarkan runtime tetap
menyala. Checkpoint disimpan setiap 10 batch ke `data/raw/shopee_reviews_raw.csv`.

Alternatif lewat terminal/sel Colab:

```bash
python scraping.py --target 40000 --output data/raw/shopee_reviews_raw.csv
```

## Langkah 4 — Jalankan notebook utama sampai selesai

Buka `sentiment_analysis.ipynb`, lalu **Runtime → Run all** (atau `Ctrl+F9`).

Hal-hal yang akan terjadi otomatis:

- Bagian 04 memasang paket ringan yang belum tersedia (`google-play-scraper`,
  `Sastrawi`, `emoji`, `wordcloud`). TensorFlow, PyTorch, dan Transformers sudah
  tersedia dari runtime Colab — **jangan** menjalankan `pip install -r requirements.txt`
  di Colab karena dapat menurunkan versi paket bawaan dan memicu konflik (file
  `requirements.txt` diperuntukkan bagi instalasi lokal di virtual environment).
- Dataset dibersihkan, dilabeli, di-split 72/8/20, dan EDA dibuat.
- Empat skema dilatih berurutan. GridSearch SVM adalah bagian yang paling lama di
  sisi CPU (dapat mencapai beberapa menit); IndoBERT mengunduh model
  `indobenchmark/indobert-base-p1` pada penggunaan pertama.
- Seluruh artefak tersimpan otomatis: dataset bersih, pipeline sklearn
  (`models/*.joblib`), BiLSTM (`models/bilstm_model.keras` + tokenizer), IndoBERT
  (`models/indobert/`), `reports/model_comparison.csv`, classification report,
  dan figur.

## Langkah 5 — Periksa hasil akhir

1. Gulir ke **Bagian 28 (Submission Checklist)** — status `PASS` hanya muncul untuk
   kriteria yang artefaknya benar-benar ada.
2. Baca `reports/model_comparison.csv` untuk angka akurasi/f1 aktual keempat model.
3. Uji inference cepat dari terminal Colab:

```bash
python inference.py --model-type indobert --demo
```

> Model IndoBERT berukuran ratusan MB — melebihi batas ukuran berkas GitHub (100 MB).
> Simpan folder `models/indobert/` di Google Drive (sudah otomatis bila Anda memakai
> Cara A), jangan dipaksakan di-commit ke GitHub.

## Troubleshooting

| Gejala | Penyebab & solusi |
|---|---|
| `FileNotFoundError: Dataset mentah tidak ditemukan` | Scraping belum dijalankan. Selesaikan Langkah 3, lalu jalankan ulang sel Bagian 07 notebook. |
| `ModuleNotFoundError: Sastrawi/emoji/wordcloud` | Runtime baru saja dibuat ulang. Jalankan sel instalasi Bagian 04, lalu *Runtime → Restart and run all*. |
| IndoBERT berjalan sangat lambat | Runtime masih CPU. Ulangi Langkah 1 (pilih GPU), lalu jalankan ulang dari Bagian 20. |
| CUDA out of memory pada IndoBERT | Pada GPU kecil, ubah di Bagian 20: `batch_size_indobert = 8` dan `gradient_accum = 2` (batch efektif tetap 16). |
| Sesi Colab terputus di tengah scraping | Checkpoint CSV terakhir tetap ada (khususnya bila memakai Cara A). Jalankan ulang scraping; proses dimulai dari awal dan menimpa checkpoint lama — pastikan targetnya sama agar tidak membingungkan. |
| Hasil hilang setelah runtime mati | Anda memakai Cara B (`/content`). Lain kali gunakan Cara A (clone ke Drive), atau unduh folder `data/`, `models/`, `reports/` sebelum sesi berakhir. |

## Estimasi waktu (indikasi kasar)

- Scraping 40.000 ulasan: puluhan menit (tergantung jaringan dan batas layanan Play Store).
- SVM GridSearch + Logistic Regression hybrid: beberapa menit hingga belasan menit di CPU.
- BiLSTM: beberapa menit di GPU.
- Fine-tuning IndoBERT (4 epoch): puluhan menit di GPU T4, jauh lebih lama di CPU.
