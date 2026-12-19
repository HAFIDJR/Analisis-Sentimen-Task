"""Scraping mandiri ulasan Shopee Indonesia dari Google Play Store.

Sumber data: Google Play Store melalui library ``google-play-scraper``
(package ID ``com.shopee.id``, bahasa ``id``, negara ``id``). Hanya kolom
yang diperlukan untuk analisis sentimen yang diambil (teks ulasan, rating,
jumlah like, versi aplikasi, dan tanggal). Informasi pribadi seperti nama
pengguna dan foto profil TIDAK dikumpulkan.

Penggunaan:
    python scraping.py --target 40000 --output data/raw/shopee_reviews_raw.csv

Proses berjalan bertahap dengan pagination (continuation token), progress
bar (tqdm), retry terbatas dengan jeda, checkpoint berkala, dan
deduplikasi berdasarkan ``reviewId``. Selalu patuhi ketentuan platform dan
batas akses yang berlaku; library ini mengakses endpoint publik yang sama
seperti aplikasi klien Play Store.
"""

from __future__ import annotations

import argparse
import random
import time
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import pandas as pd
from tqdm import tqdm

COLUMNS = ["reviewId", "content", "score", "thumbsUpCount", "reviewCreatedVersion", "at"]


def fetch_reviews_batch(
    app_id: str = "com.shopee.id",
    lang: str = "id",
    country: str = "id",
    count: int = 200,
    continuation_token: Optional[str] = None,
    max_retries: int = 3,
    base_delay: float = 1.0,
) -> Tuple[List[dict], Optional[str]]:
    """Ambil satu batch ulasan menggunakan pagination/continuation token.

    Retry terbatas dengan jeda yang meningkat (backoff) untuk kegagalan
    sementara. Mengembalikan (daftar ulasan mentah, continuation token baru).
    """
    from google_play_scraper import reviews as play_reviews

    last_error: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        try:
            result, new_token = play_reviews(
                app_id,
                lang=lang,
                country=country,
                count=count,
                continuation_token=continuation_token,
            )
            return result, new_token
        except Exception as exc:  # kegagalan jaringan/rate-limit bersifat sementara
            last_error = exc
            if attempt == max_retries:
                raise
            delay = base_delay * (2 ** (attempt - 1)) + random.uniform(0, 0.5)
            print(f"  [retry {attempt}/{max_retries}] {type(exc).__name__}: {exc} "
                  f"(jeda {delay:.1f} dtk)")
            time.sleep(delay)
    raise RuntimeError(f"Batch gagal setelah {max_retries} percobaan: {last_error}")


def save_checkpoint(records: Sequence[dict], output_path: Path) -> Path:
    """Simpan checkpoint dataset (UTF-8) dan kembalikan path-nya."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(list(records), columns=COLUMNS)
    df.to_csv(output_path, index=False, encoding="utf-8")
    return output_path


def run_scraping(
    app_id: str = "com.shopee.id",
    lang: str = "id",
    country: str = "id",
    target: int = 40000,
    output_path: str = "data/raw/shopee_reviews_raw.csv",
    batch_size: int = 200,
    checkpoint_every: int = 10,
    max_batches: int = 500,
    delay_seconds: float = 0.5,
    seed: int = 42,
) -> pd.DataFrame:
    """Jalankan scraping bertahap hingga mencapai target ulasan unik.

    Mencegah infinite loop melalui tiga pengaman: target tercapai,
    continuation token habis, atau batch tidak menghasilkan ulasan baru
    (``max_batches`` dan deteksi batch kosong). Checkpoint disimpan setiap
    ``checkpoint_every`` batch sehingga proses yang terinterupsi tetap
    menyisakan data yang sudah diperoleh.
    """
    random.seed(seed)
    output_path = Path(output_path)
    seen_ids: Set[str] = set()
    records: List[dict] = []
    token: Optional[str] = None
    batches_without_new = 0

    print(f"Memulai scraping {app_id} (lang={lang}, country={country}), "
          f"target={target:,} ulasan unik, tanggal={date.today().isoformat()}")

    with tqdm(total=target, desc="Ulasan unik terkumpul", unit="ulasan") as progress:
        for batch_no in range(1, max_batches + 1):
            try:
                batch, token = fetch_reviews_batch(
                    app_id=app_id, lang=lang, country=country,
                    count=batch_size, continuation_token=token,
                )
            except Exception as exc:
                print(f"Batch {batch_no} gagal total: {exc}. "
                      f"Menyimpan checkpoint dengan {len(records):,} ulasan.")
                break

            new_in_batch = 0
            for item in batch:
                review_id = item.get("reviewId")
                if review_id is None or review_id in seen_ids:
                    continue
                seen_ids.add(review_id)
                records.append({col: item.get(col) for col in COLUMNS})
                new_in_batch += 1
            progress.update(new_in_batch)

            if batch_no % checkpoint_every == 0:
                save_checkpoint(records, output_path)
                print(f"  checkpoint batch {batch_no}: {len(records):,} ulasan -> {output_path}")

            if len(records) >= target:
                print(f"Target tercapai pada batch {batch_no}.")
                break
            if not batch or token is None:
                print(f"Continuation token habis pada batch {batch_no}.")
                break
            if new_in_batch == 0:
                batches_without_new += 1
                if batches_without_new >= 3:
                    print("Tiga batch berturut-turut tanpa ulasan baru; berhenti "
                          "(pengaman anti infinite-loop).")
                    break
            else:
                batches_without_new = 0

            if delay_seconds > 0:
                time.sleep(delay_seconds + random.uniform(0, delay_seconds))

    df = save_checkpoint(records, output_path)
    result = pd.read_csv(df)
    print(f"\nSelesai. Total ulasan unik: {len(result):,} -> {output_path}")
    return result


def summarize_dataset(df: pd.DataFrame) -> Dict[str, object]:
    """Ringkasan validasi dataset: jumlah, duplikasi, dan distribusi rating."""
    summary: Dict[str, object] = {
        "jumlah_data": int(len(df)),
        "jumlah_reviewId_unik": int(df["reviewId"].nunique()) if "reviewId" in df else None,
        "jumlah_duplikat_reviewId": int(df.duplicated(subset=["reviewId"]).sum())
        if "reviewId" in df else None,
        "distribusi_rating": df["score"].value_counts().sort_index().to_dict()
        if "score" in df else {},
        "rentang_tanggal": (
            f"{pd.to_datetime(df['at']).min()} s.d. {pd.to_datetime(df['at']).max()}"
            if "at" in df and len(df) else None
        ),
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Scraping ulasan Shopee Indonesia dari Google Play Store (mandiri)."
    )
    parser.add_argument("--app-id", default="com.shopee.id")
    parser.add_argument("--lang", default="id")
    parser.add_argument("--country", default="id")
    parser.add_argument("--target", type=int, default=40000,
                        help="Target jumlah ulasan unik (default 40000)")
    parser.add_argument("--batch-size", type=int, default=200)
    parser.add_argument("--checkpoint-every", type=int, default=10,
                        help="Simpan checkpoint setiap N batch")
    parser.add_argument("--output", default="data/raw/shopee_reviews_raw.csv")
    parser.add_argument("--delay", type=float, default=0.5,
                        help="Jeda antar-batch dalam detik")
    args = parser.parse_args()

    df = run_scraping(
        app_id=args.app_id, lang=args.lang, country=args.country,
        target=args.target, output_path=args.output,
        batch_size=args.batch_size, checkpoint_every=args.checkpoint_every,
        delay_seconds=args.delay,
    )
    print("\n--- Lima baris pertama ---")
    print(df.head())
    print("\n--- Ringkasan dataset ---")
    for key, value in summarize_dataset(df).items():
        print(f"{key}: {value}")
    if len(df) < 10000:
        print("\n[CATATAN] Jumlah data < 10.000 ulasan unik. "
              "Lanjutkan scraping (perbesar --target / jalankan ulang) — "
              "jangan menduplikasi data untuk memenuhi jumlah minimum.")


if __name__ == "__main__":
    main()
