# Business Case — Masalah Bisnis Nyata yang Diselesaikan Proyek Ini

Dokumen ini memetakan kemampuan proyek Analisis Sentimen Ulasan Shopee Indonesia
(`sentiment_analysis.ipynb`) ke masalah bisnis nyata di tingkat industri e-commerce,
pemangku kepentingan yang berkepentingan, keputusan yang dapat diambil dari
keluarannya, dan KPI yang terpengaruh.

## 1. Konteks Industri

Industri e-commerce Indonesia adalah pasar yang sangat kompetitif: Shopee,
Tokopedia (termasuk TikTok Shop), Lazada, dan Blibli bersaing melalui perang
promo, gratis ongkir, kecepatan pengiriman, dan kualitas aplikasi. Aplikasi
seluler adalah kanal transaksi utama, sehingga **kualitas aplikasi dan pengalaman
pengguna (UX) secara langsung memengaruhi konversi, retensi, dan reputasi merek**.

Di sisi lain, Google Play Store menampung ribuan hingga jutaan ulasan pengguna.
Ulasan tersebut adalah data suara pelanggan (*voice of customer*) yang kaya —
berisi laporan bug, keluhan layanan, pujian, dan usulan fitur — tetapi dalam
bentuk teks mentah bervolume besar, berbahasa informal, dan berubah setiap hari.

## 2. Masalah Bisnis Inti

> **Perusahaan tidak dapat membaca, memilah, dan menindaklanjuti ulasan pengguna
> secara manual dalam skala ribuan ulasan per hari, sehingga sinyal penting
> (bug setelah rilis, keluhan layanan, kegagalan kampanye) terlambat terdeteksi
> dan keputusan produk diambil tanpa bukti yang memadai.**

Masalah inti ini pecah menjadi enam masalah bisnis konkret berikut.

### Masalah 1 — Deteksi dini kerusakan kualitas aplikasi setelah rilis

- **Pemangku kepentingan:** tim produk, engineering/QA, release manager.
- **Situasi nyata:** Setelah pembaruan aplikasi dirilis, muncul lonjakan ulasan
  "error", "tidak bisa login", "lemot", atau "setelah update aplikasi rusak".
  Tanpa pemantauan otomatis, lonjakan ini baru diketahui berhari-hari kemudian
  — setelah pengguna beralih ke kompetitor atau rating turun.
- **Cara proyek membantu:** Klasifikasi sentimen + tren ulasan berdasarkan
  waktu (EDA Bagian 13) memungkinkan tim memantau proporsi ulasan negatif dari
  waktu ke waktu dan menautkannya dengan tanggal rilis. Analisis kesalahan dan
  kata teratas per kelas menunjukkan *tema* kerusakan yang paling sering disebut.
- **Keputusan:** rollback rilis, rilis perbaikan darurat (*hotfix*), atau
  penundaan peluncuran bertahap.
- **KPI terdampak:** waktu deteksi insiden, rating Play Store, tingkat uninstall,
  biaya krisis reputasi.

### Masalah 2 — Prioritas penanganan keluhan dan risiko churn pelanggan

- **Pemangku kepentingan:** tim customer experience (CX), customer service (CS),
  CRM/retensi.
- **Situasi nyata:** Keluhan serius (pesanan dibatalkan, refund gagal, CS tidak
  merespons) tenggelam di antara ribuan ulasan netral dan pujian. Tim CS tidak
  tahu keluhan mana yang paling mendesak dan berisiko membuat pelanggan pindah.
- **Cara proyek membantu:** Model memilah ulasan menjadi Negatif/Netral/Positif
  secara massal; kelas Negatif dengan recall tinggi menjadi antrean prioritas
  peninjauan manusia. Bigram dan kata teratas kelas negatif (mis. frasa terkait
  pengiriman, pembayaran, atau CS) menunjukkan akar masalah yang paling sering.
- **Keputusan:** penugasan agen CS ke tema keluhan terbesar, peninjauan manual
  sampel ulasan negatif terparah, perbaikan prosedur refund/CS.
- **KPI terdampak:** waktu respons pertama, resolusi keluhan, retensi pelanggan,
  biaya akuisisi ulang (churn jauh lebih mahal daripada retensi).

### Masalah 3 — Prioritas fitur dan perbaikan UX berbasis bukti

- **Pemangku kepentingan:** product manager, desainer UX, tim engineering.
- **Situasi nyata:** Roadmap produk sering ditentukan oleh intuisi atau keluhan
  pengguna yang paling vokal, bukan pola yang paling sering terjadi.
- **Cara proyek membantu:** Frekuensi kata, bigram, dan word cloud per kelas
  sentimen (Bagian 13) mengubah ribuan teks menjadi daftar pain point terukur —
  misalnya keluhan yang berpusat pada proses checkout, ongkos kirim, atau
  kegagalan pembayaran. Negasi ("tidak bisa", "tidak sampai") dipertahankan
  selama preprocessing agar makna keluhan tidak terbalik.
- **Keputusan:** urutan prioritas backlog (fitur diperbaiki berdasarkan dampak
  terukur, bukan sekadar yang paling keras suaranya).
- **KPI terdampak:** kepuasan pengguna per fitur, efektivitas sprint/release,
  penurunan keluhan berulang pada tema yang sama.

### Masalah 4 — Evaluasi efektivitas kampanye pemasaran dan promo

- **Pemangku kepentingan:** tim marketing, growth, campaign manager.
- **Situasi nyata:** Kampanye besar (gajian sale, tanggal cantik 9.9/11.11/12.12,
  gratis ongkir) menghabiskan anggaran besar, tetapi tim tidak memiliki cara
  murah untuk mengetahui apakah persepsi pengguna membaik atau justru memburuk
  karena server kewalahan/error saat promo.
- **Cara proyek membantu:** Dengan dimensi waktu pada data ulasan, proporsi
  sentimen dapat dibandingkan sebelum–selama–sesudah periode kampanye. Lonjakan
  positif menunjukkan kampanye diterima; lonjakan negatif dengan kata terkait
  error menunjukkan masalah kapasitas/teknis saat promo.
- **Keputusan:** melanjutkan/menghentikan pola kampanye tertentu, menambah
  kapasitas teknis saat promo berikutnya, menyesuaikan pesan kampanye.
- **KPI terdampak:** return on marketing spend, persepsi merek, biaya insiden
  saat kampanye.

### Masalah 5 — Menjaga reputasi dan visibilitas di Play Store (ASO)

- **Pemangku kepentingan:** tim growth/ASO (App Store Optimization), marketing.
- **Situasi nyata:** Rating dan jumlah ulasan Play Store memengaruhi peringkat
  pencarian aplikasi dan keputusan calon pengguna untuk menginstal. Rating yang
  turun karena gelombang ulasan negatif menurunkan instalasi organik — kanal
  akuisisi termurah.
- **Cara proyek membantu:** Pemantauan berkelanjutan atas distribusi sentimen
  memberi peringatan dini sebelum rating agregat jatuh, sekaligus mengidentifikasi
  penyebabnya agar bisa diperbaiki dan dikomunikasikan (mis. membalas ulasan
  dengan tindak lanjut nyata).
- **Keputusan:** prioritas perbaikan menjelang periode akuisisi besar, strategi
  membalas ulasan negatif, penentuan waktu rilis fitur baru.
- **KPI terdampak:** rating rata-rata Play Store, peringkat pencarian, instalasi
  organik, biaya akuisisi berbayar (CPI).

### Masalah 6 — Peringatan dini krisis dan benchmarking kompetitor

- **Pemangku kepentingan:** manajemen produk, PR/communications, competitive
  intelligence.
- **Situasi nyata:** Perubahan kebijakan (kenaikan biaya layanan, perubahan
  metode pembayaran) atau insiden layanan dapat memicu gelombang ulasan negatif
  yang menyebar cepat dan menjadi krisis reputasi. Selain itu, manajemen perlu
  tahu posisi relatif terhadap kompetitor.
- **Cara proyek membantu:** Klasifikasi massal memungkinkan alerta berbasis
  ambang (mis. proporsi negatif harian melewati batas). Metode yang sama dapat
  diperluas ke aplikasi kompetitor (Tokopedia, Lazada) untuk benchmarking
  distribusi sentimen dan tema keluhan antar-platform.
- **Keputusan:** eskalasi ke manajemen/PR, peninjauan kebijakan yang memicu
  reaksi, reposisi produk terhadap kompetitor.
- **KPI terdampak:** waktu respons krisis, pangsa persepsi positif, keputusan
  strategis berbasis data pesaing.

## 3. Pemetaan Ringkas: Masalah → Keluaran Proyek → Keputusan

| Masalah bisnis | Keluaran proyek yang dipakai | Keputusan bisnis | KPI utama |
|---|---|---|---|
| Kerusakan app pasca-rilis terlambat diketahui | Klasifikasi + tren waktu + kata teratas negatif | Rollback/hotfix, penahanan rilis | Waktu deteksi insiden, rating |
| Keluhan serius tenggelam, churn | Antrean ulasan Negatif + tema keluhan (bigram) | Prioritas CS & perbaikan refund/layanan | Retensi, waktu respons CS |
| Roadmap produk berbasis intuisi | Pain point terukur per kelas sentimen | Urutan backlog berbasis bukti | Kepuasan per fitur |
| Efektivitas kampanye tidak terukur | Proporsi sentimen sebelum/selama/sesudah kampanye | Lanjut/berhenti pola kampanye, kapasitas saat promo | ROMI, persepsi merek |
| Rating Play Store turun → instalasi turun | Monitoring distribusi sentimen berkelanjutan | Perbaikan & balasan ulasan sebelum krisis | Rating, instalasi organik, CPI |
| Krisis reputasi & posisi vs kompetitor | Alert lonjakan negatif; benchmarking antar-aplikasi | Eskalasi PR/kebijakan, reposisi strategis | Waktu respons krisis |

## 4. Nilai Komparasi Model bagi Keputusan Bisnis

Perbandingan empat skema dalam proyek ini juga merupakan keputusan bisnis
teknis yang nyata, bukan sekadar eksperimen:

- **SVM / Logistic Regression (CPU, murah, cepat):** cocok untuk pemantauan
  massal harian dengan biaya infrastruktur rendah. Logistic Regression memberi
  probabilitas (confidence) untuk memprioritaskan antrean peninjauan manusia —
  misalnya hanya ulasan dengan probabilitas negatif tinggi yang dieskalasikan.
- **IndoBERT (GPU, lebih mahal, umumnya lebih akurat):** cocok bila biaya
  kesalahan klasifikasi tinggi (mis. antrean krisis) dan konteks bahasa
  (negasi, sarkasme) menentukan. Keputusan memilihnya adalah trade-off
  akurasi vs biaya compute dan waktu pelatihan ulang.
- **BiLSTM:** titik tengah pembelajaran konteks dari data sendiri, berguna
  sebagai baseline deep learning ketika model pretrained tidak dapat dipakai.

Di tingkat industri, pilihan model selalu dibingkai pertanyaan: *berapa biaya
satu ulasan negatif yang terlewat dibandingkan biaya menjalankan model yang
lebih besar?* — kerangka yang ditunjukkan oleh tabel `model_comparison.csv`
proyek ini (akurasi, macro-F1, overfitting gap, waktu pelatihan).

## 5. Keterbatasan yang Harus Diakui di Tingkat Industri

1. **Label berbasis rating bersifat bising:** bintang diberikan pengguna tidak
   selalu selaras dengan isi teks (bintang 5 berisi keluhan, sarkasme, dst.).
   Di lingkungan produksi, ini diatasi dengan anotasi manusia terbatas
   (*human-in-the-loop*) — proyek ini menyediakan template auditnya.
2. **Bias penutur ekstrem:** pengguna yang sangat puas/sangat kecewa cenderung
   lebih sering menulis; proporsi sentimen ulasan bukan estimasi langsung
   kepuasan seluruh basis pengguna.
3. **Kelas Netral paling ambigu:** ulasan deskriptif tanpa kata sentimen kuat
   mudah salah kelas — karena itu proyek mengevaluasi macro-F1 dan F1 per kelas,
   bukan akurasi semata.
4. **Drift:** aplikasi berubah setiap rilis; model perlu dilatih ulang berkala
   dan dipantau kinerjanya (MLOps), bukan dilatih sekali.
5. **Privasi & ketentuan platform:** scraping harus menghormati ketentuan
   platform dan hanya mengambil data publik yang diperlukan — proyek ini tidak
   mengumpulkan nama pengguna atau foto profil.

## 6. Pernyataan Masalah Siap Pakai untuk Laporan

> Industri e-commerce Indonesia menjalankan bisnisnya melalui aplikasi seluler
> yang rating dan ulasannya di Google Play Store memengaruhi keputusan jutaan
> calon pengguna. Setiap hari timbul ribuan ulasan baru berbahasa Indonesia yang
> informal dan beragam, jauh melampaui kemampuan tinjauan manual. Akibatnya,
> perusahaan berisiko terlambat mendeteksi kerusakan aplikasi pasca-rilis,
> kehilangan pelanggan yang keluhannya tenggelam tanpa tindak lanjut, dan
> mengambil keputusan produk serta kampanye tanpa bukti kuantitatif dari suara
> pengguna. Proyek ini menyelesaikan masalah tersebut dengan membangun sistem
> klasifikasi sentimen multikelas (Positif, Netral, Negatif) yang dapat
> memproses ulasan Shopee Indonesia secara massal dari data hasil scraping
> mandiri, membandingkan pendekatan Machine Learning klasik dan Deep Learning
> (termasuk transformer IndoBERT) secara adil berbasis validation set, dan
> menyediakan model inference yang dapat dipakai untuk pemantauan berkelanjutan
> oleh tim produk, customer experience, dan pemasaran.

## 7. Arah Pengembangan ke Level Produksi Industri

1. Penjadwalan scraping berkala dan inference batch harian ke gudang data.
2. Dashboard monitoring (proporsi sentimen, tema keluhan teratas, alert lonjakan).
3. Anotasi manusia terbatas untuk sampel berprobabilitas rendah/ambigu (terutama kelas Netral), dipakai sebagai data latih berkualitas.
4. Pelatihan ulang berkala dan pemantauan drift kinerja model per versi aplikasi.
5. Integrasi dengan sistem tiket CS: ulasan negatif terpilih menjadi tiket
   peninjauan, bukan dibaca manual satu per satu.
