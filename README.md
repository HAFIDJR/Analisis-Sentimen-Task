# Analisis Sentimen Ulasan Pengguna Aplikasi Shopee Indonesia di Google Play Store

[![Buka di Colab-style](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HAFIDJR/Analisis-Sentimen-Task/blob/arena/2b8ebfbb-analisis-sentimen-task/sentiment_analysis.ipynb) [![Scraping di Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HAFIDJR/Analisis-Sentimen-Task/blob/arena/2b8ebfbb-analisis-sentimen-task/scraping.ipynb)

Klasifikasi sentimen multikelas (Positif / Netral / Negatif) untuk ulasan pengguna
aplikasi Shopee Indonesia menggunakan Machine Learning klasik dan Deep Learning —
dari scraping mandiri hingga inference — sebagai proyek submission analisis sentimen
berbahasa Indonesia.

Dokumen pendamping: [`BUSINESS_CASE.md`](BUSINESS_CASE.md) memetakan proyek ini ke masalah bisnis nyata tingkat industri (monitoring pasca-rilis, prioritas CS & churn, prioritas fitur, efektivitas kampanye, ASO/reputasi Play Store, dan peringatan krisis).

## Deskripsi Proyek

Proyek ini membangun pipeline end-to-end yang sepenuhnya dapat dijalankan ulang:

1. **Pengumpulan data mandiri** — ulasan aplikasi Shopee Indonesia di Google Play Store
   di-scraping sendiri dengan `google-play-scraper`.
2. **Pembersihan & preprocessing** — deduplikasi, pemrosesan teks dua jalur
   (klasik untuk TF-IDF, minimal untuk deep learning/transformer), normalisasi
   slang bahasa Indonesia, dan stemming Sastrawi.
3. **Pelabelan** — weak supervision dari rating bintang: 1–2 = Negatif, 3 = Netral,
   4–5 = Positif. Rating tidak pernah digunakan sebagai fitur.
4. **Empat skema pelatihan** dengan variasi pada dua dimensi (algoritma × ekstraksi fitur).
5. **Evaluasi & seleksi model** berbasis validation set, laporan akhir pada test set,
   analisis kesalahan, dan inference teks baru.

## Tujuan

- Mengklasifikasikan ulasan Shopee Indonesia menjadi Positif, Netral, dan Negatif.
- Membandingkan Linear SVM, Logistic Regression, BiLSTM, dan fine-tuning IndoBERT
  secara adil (test set yang sama; tuning hanya pada validation/CV).
- Menyediakan model terbaik yang siap dipakai untuk memprediksi sentimen teks baru.
- Memenuhi kriteria wajib submission dan menargetkan kriteria tambahan bintang 5
  (≥ 10.000 sampel bersih, akurasi train & test > 92% pada minimal satu skema) —
  **berdasarkan hasil eksekusi aktual**, tanpa manipulasi data atau evaluasi.

## Sumber Dataset

| Aspek | Keterangan |
|---|---|
| Sumber | Google Play Store, aplikasi Shopee Indonesia |
| Package ID | `com.shopee.id` |
| Bahasa / Negara | `id` / `id` |
| Metode | Scraping mandiri dengan `google-play-scraper` (pagination + continuation token) |
| Target mentah | 30.000–50.000 ulasan unik |
| Kolom | `reviewId`, `content`, `score`, `thumbsUpCount`, `reviewCreatedVersion`, `at` |

Informasi pribadi (nama pengguna, foto profil) **tidak** dikumpulkan. Patuhi ketentuan
platform dan batas akses yang berlaku. Dataset tidak diambil dari Kaggle atau sumber
siap pakai lain.

### Jumlah dataset aktual

> Diisi setelah scraping dijalankan: jumlah baris pada
> `data/raw/shopee_reviews_raw.csv` dan
> `data/processed/shopee_reviews_clean.csv`.
> Pada repositori ini saat pertama dibuat, dataset **belum** dihasilkan — jalankan
> Bagian "Cara Menjalankan" untuk membangkitkannya. Jumlah akhir tercantum juga pada
> Bagian 27 notebook dan pada `reports/split_indices.csv`.

Distribusi kelas aktual dicetak oleh notebook (Bagian 11) dan tersimpan dalam CSV
hasil cleaning.

## Metode Scraping

`scraping.py` (CLI) dan `scraping.ipynb` (notebook) berbagi logika yang sama:

- Pagination bertahap menggunakan continuation token.
- Progress bar (`tqdm`), retry terbatas dengan backoff, dan jeda antar-batch.
- Checkpoint CSV berkala setiap 10 batch ke `data/raw/shopee_reviews_raw.csv`.
- Deduplikasi berdasarkan `reviewId`.
- Pengaman anti infinite-loop (target tercapai / token habis / batch tanpa ulasan baru).
- Validasi akhir: jumlah data, duplikasi, distribusi rating, rentang tanggal.

## Tahapan Preprocessing

Modul `src/preprocessing.py` menyediakan tiga jalur:

- **Klasik (ML)** — Unicode NFC, emoji → teks bermakna, case folding, hapus
  URL/HTML/mention, ringkas karakter berulang, hapus tanda baca, normalisasi slang
  Indonesia (`gk` → `tidak`, `apk` → `aplikasi`, `ongkir` → `ongkos kirim`, `cod` →
  `bayar di tempat`, dst.), tokenisasi, stopword removal selektif, stemming Sastrawi.
- **Deep learning (BiLSTM)** — cleaning ringan, slang selektif, tanpa stemming dan
  tanpa stopword removal; konteks kalimat dipertahankan.
- **Transformer (IndoBERT)** — cleaning minimal; tanda baca, kapitalisasi, dan negasi
  dipertahankan sesuai tokenizer pretrained.

Kata negasi (`tidak`, `bukan`, `belum`, `jangan`, `kurang`, `gagal`, `sangat`,
`terlalu`, `kecewa`, dll.) tidak pernah dihapus pada jalur mana pun.

## Metode Pelabelan

| Rating | Sentimen | Label |
|---|---|---|
| 1, 2 | Negatif | 0 |
| 3 | Netral | 1 |
| 4, 5 | Positif | 2 |

Keterbatasan weak supervision ini (rating dapat tidak selaras dengan isi teks)
dibahas terbuka pada notebook, termasuk template audit manual terstratifikasi
(`data/processed/audit_label_manual.csv` — dihasilkan kosong untuk dianotasi manusia;
proyek ini tidak mengklaim anotasi manual telah dilakukan sebelum benar-benar dikerjakan).

## Ekstraksi Fitur & Arsitektur Model

| Skema | Algoritma | Ekstraksi Fitur | Keterangan konfigurasi |
|---|---|---|---|
| 1 | Linear SVM (`LinearSVC`) | TF-IDF word 1–2 gram | GridSearchCV (C × class_weight × ngram) pada training set |
| 2 | Logistic Regression | Hybrid TF-IDF word + `char_wb` 3–5 gram | Tuning C & class_weight pada validation set |
| 3 | BiLSTM | Embedding trainable (128) | SpatialDropout → BiLSTM 64 → GlobalMaxPooling → Dense; EarlyStopping + checkpoint validation |
| 4 | IndoBERT (`indobenchmark/indobert-base-p1`) | Contextual embedding pretrained | Fine-tuning Trainer, lr 2e-5, evaluasi per epoch, best checkpoint = macro F1 validation tertinggi |

Pembagian data: **Train 72% / Validation 8% / Test 20%**, stratified, seed 42.
Deduplikasi teks ternormalisasi dilakukan sebelum splitting. TF-IDF dan tokenizer
hanya di-fit pada training set.

## Hasil Evaluasi

> **Belum ada angka hasil yang ditulis di README ini** — dan memang tidak boleh ada
> sebelum notebook benar-benar dijalankan pada dataset hasil scraping Anda.
> Setelah eksekusi penuh, `reports/model_comparison.csv` (dibangkitkan otomatis oleh
> notebook) berisi tabel berikut dengan nilai aktual:

| Model | Feature Extraction | Split | Train Accuracy | Validation Accuracy | Test Accuracy | Precision Macro | Recall Macro | F1 Macro | F1 Weighted | Training Time |
|---|---|---|---|---|---|---|---|---|---|---|
| Linear SVM | TF-IDF Word | 72:8:20 | *aktual* | *aktual* | *aktual* | *aktual* | *aktual* | *aktual* | *aktual* | *aktual* |
| Logistic Regression | Hybrid TF-IDF | 72:8:20 | *aktual* | *aktual* | *aktual* | *aktual* | *aktual* | *aktual* | *aktual* | *aktual* |
| BiLSTM | Word Embedding | 72:8:20 | *aktual* | *aktual* | *aktual* | *aktual* | *aktual* | *aktual* | *aktual* | *aktual* |
| IndoBERT | Contextual Embedding | 72:8:20 | *aktual* | *aktual* | *aktual* | *aktual* | *aktual* | *aktual* | *aktual* | *aktual* |

Status terhadap ambang 85% (wajib) dan 92% (target tambahan) dihitung otomatis di
Bagian 23 & 28 notebook (`correctness_flags` dan `validate_submission`).

## Struktur Folder

```
.
├── README.md
├── requirements.txt
├── scraping.py
├── scraping.ipynb
├── sentiment_analysis.ipynb
├── inference.py
├── data/
│   ├── raw/                  # shopee_reviews_raw.csv (hasil scraping.py)
│   └── processed/            # shopee_reviews_clean.csv (+ template audit_label_manual.csv)
├── models/                   # svm_pipeline.joblib, logistic_regression_pipeline.joblib,
│                             # bilstm_model.keras (+ tokenizer/config), indobert/,
│                             # label_mapping.json, model_config.json
├── reports/
│   ├── model_comparison.csv
│   ├── split_indices.csv
│   ├── classification_reports/
│   └── figures/
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── evaluation.py
│   └── utils.py
└── tests/
    └── test_modules.py
```

## Cara Instalasi Dependency

**Google Colab (disarankan untuk IndoBERT — butuh GPU):** buka notebook dengan runtime
GPU; sel instalasi notebook hanya memasang paket ringan yang belum tersedia bawaan
(`google-play-scraper`, `Sastrawi`, `emoji`, `wordcloud`), karena TensorFlow, PyTorch,
dan Transformers sudah tersedia dari runtime Colab.

**Lokal:**

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Cara Menjalankan

> **Google Colab:** ikuti panduan langkah demi langkah di [`CARA_MENJALANKAN_DI_COLAB.md`](CARA_MENJALANKAN_DI_COLAB.md) (pengaturan runtime GPU, clone ke Drive agar hasil persisten, urutan scraping → notebook → inference, dan troubleshooting).

### 1. Scraping (mandiri)

```bash
python scraping.py --target 40000 --output data/raw/shopee_reviews_raw.csv
```

atau buka dan jalankan `scraping.ipynb`. Target 30.000–50.000 ulasan mentah dimaksudkan
agar ≥ 10.000 ulasan bersih unik tersisa setelah cleaning & deduplikasi.

### 2. Notebook utama

```bash
jupyter notebook sentiment_analysis.ipynb
```

atau unggah/clone repo ini di Google Colab lalu jalankan dari atas ke bawah
(*Runtime → Run all*). Notebook mendeteksi root proyek secara otomatis di Colab maupun
lokal. Seluruh output (dataset bersih, model, laporan, figur) tersimpan otomatis.

### 3. Inference teks baru

```bash
python inference.py --model-type svm --text "Aplikasinya bagus banget, pengiriman cepat"
python inference.py --model-type indobert --demo
```

Pilihan `--model-type`: `svm`, `logistic_regression`, `bilstm`, `indobert`
(juga dapat menunjuk path model kustom dengan `--model`).

### Menyiapkan berkas submission (ZIP 1 folder)

Setelah scraping dan notebook selesai dijalankan (termasuk **Run all** di Colab
sehingga output sel tersimpan di `sentiment_analysis.ipynb`), validasi dan buat
ZIP submission dengan satu perintah:

```bash
python package_submission.py           # validasi + buat ZIP bila semua kriteria utama PASS
python package_submission.py --check   # validasi saja
```

Skrip memeriksa: notebook pelatihan, kode scraping (`.py`/`.ipynb`),
`requirements.txt`, dataset CSV hasil scraping (minimal 3.000 baris),
cell inference (opsional), dan keberadaan output eksekusi notebook.
ZIP hanya dibuat bila seluruh kriteria utama terpenuhi (opsi `--force` tersedia hanya untuk membuat pratinjau ZIP yang tidak lengkap — jangan diunggah); isinya satu folder
`submission-analisis-sentimen-shopee/` yang siap diunggah.

## Kebutuhan Hardware

- **Scraping & ML klasik:** CPU biasa cukup (RAM 4–8 GB disarankan).
- **BiLSTM:** CPU dapat berjalan tetapi lambat; GPU sangat membantu.
- **IndoBERT:** GPU dengan VRAM cukup direkomendasikan (Colab GPU). Pada CPU murni
  fine-tuning dapat memakan waktu berjam-jam untuk belasan ribu dokumen.

## Keterbatasan Proyek

- Rating adalah proksi sentimen yang bising — sebagian "kesalahan" model adalah
  ketidaksetujuan rating–teks.
- Deduplikasi menangkap teks identik/ternormalisasi, bukan near-duplicate persuasif.
- Kelas Netral (rating 3) umumnya minoritas dan paling ambigu.
- Data berasal dari satu aplikasi dalam satu rentang waktu; drift versi aplikasi
  memerlukan pelatihan ulang berkala.

## Kesimpulan

Kesimpulan berbasis hasil aktual ditulis oleh notebook pada Bagian 27 dari variabel
hasil eksekusi (jumlah data, distribusi kelas, metrik model terpilih). Ringkasnya:
proyek ini membandingkan empat skema dengan dua dimensi variasi secara metodologis
bersih — test set tidak disentuh untuk tuning, metrik macro menjaga kelas minoritas,
dan model terpilih ditentukan oleh validation set.

## Referensi

- Dokumentasi `google-play-scraper`: <https://github.com/JustAnotherArchivist/google-play-scraper>
- Model pretrained IndoBERT: `indobenchmark/indobert-base-p1` (Hugging Face)
- Dokumentasi scikit-learn, TensorFlow/Keras, PyTorch, dan Hugging Face Transformers
- Sastrawi — stemmer Bahasa Indonesia: <https://github.com/har07/PySastrawi>

## Checklist Submission

Bagian 28 notebook menjalankan `validate_submission()` yang memeriksa seluruh kriteria
wajib dan target tambahan berdasarkan artefak nyata, dengan status
`PASS` / `FAIL` / `NOT VERIFIED`. Jangan menandai PASS untuk hal yang belum diverifikasi.

Kamus normalisasi slang, daftar stopword selektif, dan pemetaan emoji–sentimen Bahasa Indonesia terimplementasi lengkap di `src/preprocessing.py`.
