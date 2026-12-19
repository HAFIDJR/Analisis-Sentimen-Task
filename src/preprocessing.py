"""Preprocessing teks ulasan Shopee berbahasa Indonesia.

Modul ini menyediakan dua jalur preprocessing yang disengaja berbeda:

A. **Klasik (Machine Learning)** — cleaning, case folding, normalisasi slang,
   tokenisasi, stopword removal selektif, dan stemming opsional (Sastrawi).
   Jalur ini dirancang untuk TF-IDF yang bekerja pada representasi kata.

B. **Deep Learning / Transformer** — cleaning minimal, normalisasi whitespace
   dan slang *selektif*, tanpa stemming agresif, dengan negasi dan konteks
   kalimat yang dipertahankan agar sesuai dengan tokenizer pretrained.

Kedua jalur mempertahankan kata negasi (tidak, bukan, belum, jangan, ...)
karena kata-kata tersebut menentukan sentimen. Emoji yang membawa informasi
sentimen diubah menjadi representasi teks, bukan dihapus begitu saja.

Seluruh fungsi bersifat row-wise (tidak mempelajari statistik dari data),
sehingga aman diterapkan sebelum pembagian train/val/test. Komponen yang
*melakukan fitting* (TF-IDF, tokenizer Keras) selalu di-fit pada data
training saja di dalam pipeline masing-masing model.
"""

from __future__ import annotations

import html
import re
import unicodedata
from functools import lru_cache
from typing import Dict, Iterable, List, Optional, Sequence, Set

import pandas as pd

try:  # ``emoji`` bersifat wajib untuk konversi sentimen emoji -> teks.
    import emoji as emoji_lib
except ImportError:  # pragma: no cover
    emoji_lib = None  # type: ignore[assignment]

# ---------------------------------------------------------------------------
# Kamus normalisasi slang Indonesia (ulasan e-commerce)
# Diperluas dari daftar contoh pada brief submission.
# ---------------------------------------------------------------------------
SLANG_NORMALIZATION: Dict[str, str] = {
    # Negasi
    "gk": "tidak", "ga": "tidak", "gak": "tidak", "nggak": "tidak",
    "enggak": "tidak", "ngga": "tidak", "tdk": "tidak", "tidaak": "tidak",
    "ndak": "tidak", "belom": "belum", "blm": "belum",
    # Kata penghubung / fungsi
    "yg": "yang", "dgn": "dengan", "dr": "dari", "krn": "karena",
    "karna": "karena", "klo": "kalau", "kalo": "kalau", "kl": "kalau",
    "tp": "tetapi", "trs": "terus", "trus": "terus", "jd": "jadi",
    "jdi": "jadi", "spy": "supaya", "biar": "agar",
    # Waktu dan aspek
    "udh": "sudah", "udah": "sudah", "dah": "sudah", "dh": "sudah",
    "msh": "masih", "masi": "masih", "skrg": "sekarang", "skr": "sekarang",
    "kmrn": "kemarin", "smlm": "semalam", "bsk": "besok",
    "bntr": "sebentar", "bentar": "sebentar", "abis": "habis",
    "lg": "lagi", "lgi": "lagi",
    # Kata ganti
    "gw": "saya", "gua": "saya", "sy": "saya", "ane": "saya",
    "km": "kamu", "lu": "kamu", "lo": "kamu",
    # Aplikasi & e-commerce
    "apk": "aplikasi", "app": "aplikasi", "apps": "aplikasi", "apl": "aplikasi",
    "tokped": "tokopedia", "brg": "barang", "sampe": "sampai",
    "nyampe": "sampai", "dtg": "datang", "dateng": "datang",
    "ongkir": "ongkos kirim", "cod": "bayar di tempat",
    "cs": "layanan pelanggan", "cust": "pelanggan",
    "ori": "asli",
    # Penilaian / kualitas layanan
    "bgt": "banget", "bngt": "banget", "bangett": "banget",
    "mantul": "mantap betul", "lemot": "lambat", "lelet": "lambat",
    "ngelag": "lambat", "cepet": "cepat", "cpt": "cepat",
    "eror": "error", "gmn": "bagaimana", "bner": "benar", "bener": "benar",
    "makasi": "terima kasih", "makasih": "terima kasih",
    "trimakasih": "terima kasih", "thx": "terima kasih",
    "thanks": "terima kasih",
}

# Subset slang yang dipakai untuk jalur deep learning / transformer: hanya
# pemetaan yang tidak ambigu dan tidak menghilangkan informasi gaya bahasa
# secara berlebihan. Negasi dinormalisasi karena sangat menentukan sentimen.
SELECTIVE_SLANG: Dict[str, str] = {
    k: SLANG_NORMALIZATION[k]
    for k in [
        "gk", "ga", "gak", "nggak", "enggak", "ngga", "tdk", "blm", "belom",
        "apk", "app", "apps", "apl", "bgt", "bngt", "udh", "udah", "yg",
        "dgn", "dr", "ongkir", "cod", "cs", "lemot", "mantul", "skrg", "msh",
    ]
}

# Stopword bahasa Indonesia SELEKTIF: hanya kata fungsi yang nyaris tidak
# membawa sentimen. Kata negasi dan kata yang memengaruhi sentimen sengaja
# TIDAK dimasukkan di sini (tidak, bukan, belum, jangan, kurang, tanpa,
# gagal, buruk, sangat, terlalu, kecewa, dll. tetap dipertahankan).
NEGATION_WORDS: Set[str] = {
    "tidak", "bukan", "belum", "jangan", "kurang", "tanpa", "gagal",
    "tak", "tiada", "belumnya", "sedang",  # 'sedang' dipertahankan sebagai aspek
}
STOPWORDS_ID: Set[str] = {
    "yang", "dan", "di", "ke", "dari", "untuk", "pada", "dengan", "ini",
    "itu", "adalah", "sebagai", "juga", "atau", "oleh", "dalam", "akan",
    "it", "the", "a", "an", "of", "to", "in", "is", "terus", "agar",
} - NEGATION_WORDS

# Emoji yang sangat membawa sentimen dipetakan manual ke frasa Bahasa Indonesia
# sebelum fallback generik ``emoji.demojize`` digunakan.
EMOJI_SENTIMENT_MAP: Dict[str, str] = {
    "😍": " senang sekali ", "😘": " senang ", "🥰": " senang sekali ",
    "😊": " senang ", "😀": " senang ", "😄": " senang ", "🤗": " senang ",
    "❤️": " suka ", "❤": " suka ", "😂": " lucu ", "🤣": " lucu ",
    "👍": " bagus ", "👌": " bagus ", "🙏": " terima kasih ",
    "😡": " marah ", "😠": " marah ", "🤬": " marah kecewa ",
    "👎": " buruk ", "😭": " sedih kecewa ", "😢": " sedih ",
    "😞": " kecewa ", "😔": " kecewa ", "🙄": " sebal ",
    "😩": " lelah kecewa ", "😤": " kesal ", "🔥": " bagus ",
    "⭐": " bagus ", "⚠️": " peringatan ",
}

URL_PATTERN = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
MENTION_PATTERN = re.compile(r"@\w+")
HASHTAG_PATTERN = re.compile(r"#(\w+)")
REPEATED_CHAR_PATTERN = re.compile(r"(.)\1{2,}")
NON_ALNUM_PATTERN = re.compile(r"[^a-z0-9\s]")


def normalize_unicode(text: str) -> str:
    """Normalisasi Unicode ke bentuk NFC dan bersihkan entity HTML."""
    text = html.unescape(str(text))
    return unicodedata.normalize("NFC", text)


def replace_emoji_with_text(text: str) -> str:
    """Ubah emoji menjadi representasi teks (bukan dihapus).

    Emoji yang membawa sentimen dipetakan ke frasa Bahasa Indonesia; emoji
    lain menggunakan ``emoji.demojize`` dan nama Inggrisnya dipakai sebagai
    token (mis. ":smiling_face:" -> "smiling face").
    """
    for emoji_char, replacement in EMOJI_SENTIMENT_MAP.items():
        text = text.replace(emoji_char, replacement)
    if emoji_lib is not None:
        demojized = emoji_lib.demojize(text, delimiters=(" ", " "))

        def _emoji_name_to_text(match: "re.Match[str]") -> str:
            return " " + match.group(1).replace("_", " ") + " "

        # Hanya ``:nama_emoji:`` yang diganti; titik dua pada URL (https://)
        # dan karakter lain tidak disentuh.
        text = re.sub(r":([A-Za-z0-9_ ]+):", _emoji_name_to_text, demojized)
    return text


def remove_url_html_mention(text: str) -> str:
    """Hapus URL, tag HTML, dan mention; pertahankan teks di dalam hashtag."""
    text = URL_PATTERN.sub(" ", text)
    text = HTML_TAG_PATTERN.sub(" ", text)
    text = MENTION_PATTERN.sub(" ", text)
    text = HASHTAG_PATTERN.sub(r"\1", text)
    return text


def collapse_repeated_characters(text: str) -> str:
    """Ringkas pengulangan karakter >= 3 menjadi 1 (mis. 'baguuus' -> 'bagus').

    Pengulangan tepat 2 huruf dipertahankan karena lazim dalam kata Indonesia
    (mis. 'sangat' tidak terpengaruh; 'assalamualaikum' tidak rusak).
    """
    return REPEATED_CHAR_PATTERN.sub(r"\1", text)


def normalize_whitespace(text: str) -> str:
    """Normalisasi semua whitespace menjadi spasi tunggal dan rapikan ujung."""
    return re.sub(r"\s+", " ", text).strip()


def _replace_slang_tokens(text: str, mapping: Dict[str, str]) -> str:
    """Ganti token slang berdasarkan kamus; mendukung ekspansi multi-kata."""
    return " ".join(mapping.get(token, token) for token in text.split())


_STEMMER = None


def _get_stemmer():
    """Kembalikan instance stemmer Sastrawi (singleton) atau None."""
    global _STEMMER
    if _STEMMER is None:
        try:
            from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

            _STEMMER = StemmerFactory().create_stemmer()
        except ImportError:  # pragma: no cover
            return None
    return _STEMMER


@lru_cache(maxsize=200_000)
def _stem_single_token(token: str) -> str:
    """Stemming satu token dengan cache pada level string token."""
    if len(token) <= 3 or token in NEGATION_WORDS:
        return token
    stemmer = _get_stemmer()
    if stemmer is None:
        return token
    try:
        stemmed = stemmer.stem(token)
        return stemmed if stemmed else token
    except Exception:  # pragma: no cover - stemmer defensif
        return token


def stem_text(text: str) -> str:
    """Stemming teks dengan Sastrawi per token (dengan cache).

    Apabila Sastrawi tidak terpasang, teks dikembalikan tanpa stemming.
    """
    if _get_stemmer() is None:  # pragma: no cover
        print("[PERINGATAN] Library Sastrawi tidak terpasang; stemming dilewati.")
        return text
    return " ".join(_stem_single_token(token) for token in text.split())


def preprocess_classical(
    text: str,
    use_stemming: bool = True,
    use_stopword_removal: bool = True,
    slang_map: Optional[Dict[str, str]] = None,
) -> str:
    """Preprocessing jalur klasik untuk TF-IDF + model Machine Learning.

    Urutan: Unicode -> emoji ke teks -> huruf kecil -> hapus URL/HTML/mention
    -> ringkas karakter berulang -> hapus tanda baca -> normalisasi slang ->
    tokenisasi -> stopword removal selektif -> stemming opsional.
    Kata negasi selalu dipertahankan.
    """
    if text is None:
        return ""
    slang_map = slang_map if slang_map is not None else SLANG_NORMALIZATION
    text = normalize_unicode(str(text))
    text = replace_emoji_with_text(text)
    text = text.lower()
    text = remove_url_html_mention(text)
    text = collapse_repeated_characters(text)
    text = NON_ALNUM_PATTERN.sub(" ", text)
    text = normalize_whitespace(text)
    text = _replace_slang_tokens(text, slang_map)
    tokens = text.split()
    if use_stopword_removal:
        tokens = [tok for tok in tokens if tok not in STOPWORDS_ID]
    text = " ".join(tokens)
    if use_stemming and text:
        text = stem_text(text)
    return normalize_whitespace(text)


def preprocess_deep(text: str, slang_map: Optional[Dict[str, str]] = None) -> str:
    """Preprocessing untuk BiLSTM: cleaning ringan tanpa stemming/stopword.

    Mempertahankan seluruh kata (termasuk kata fungsi dan negasi) karena
    urutan dan konteks kalimat penting bagi embedding + LSTM. Tanda baca
    dipisahkan karena Tokenizer Keras memperlakukannya sebagai pemisah.
    """
    if text is None:
        return ""
    slang_map = slang_map if slang_map is not None else SELECTIVE_SLANG
    text = normalize_unicode(str(text))
    text = replace_emoji_with_text(text)
    text = text.lower()
    text = remove_url_html_mention(text)
    text = collapse_repeated_characters(text)
    text = NON_ALNUM_PATTERN.sub(" ", text)
    text = _replace_slang_tokens(normalize_whitespace(text), slang_map)
    return normalize_whitespace(text)


def preprocess_transformer(text: str) -> str:
    """Preprocessing minimal untuk IndoBERT.

    Hanya: normalisasi Unicode, emoji -> teks, hapus URL/HTML/mention,
    normalisasi slang selektif (tidak ambigu), dan whitespace. Kasus huruf,
    tanda baca, kata fungsi, dan negasi dipertahankan agar konteks kalimat
    sesuai dengan yang dipelajari model pretrained.
    """
    if text is None:
        return ""
    text = normalize_unicode(str(text))
    text = replace_emoji_with_text(text)
    text = remove_url_html_mention(text)

    def _sub(match: "re.Match[str]") -> str:
        token = match.group(0).lower()
        return SELECTIVE_SLANG.get(token, match.group(0))

    text = re.sub(r"[A-Za-z]+", _sub, text)
    return normalize_whitespace(text)


def apply_preprocessing(texts: Iterable[str], method: str = "classical", **kwargs) -> List[str]:
    """Terapkan preprocessing ke banyak teks; method: classical|deep|transformer."""
    if method == "classical":
        func = lambda t: preprocess_classical(t, **kwargs)  # noqa: E731
    elif method == "deep":
        func = lambda t: preprocess_deep(t, **kwargs)  # noqa: E731
    elif method == "transformer":
        func = preprocess_transformer
    else:
        raise ValueError(f"method tidak dikenal: {method!r}. Pilih classical/deep/transformer.")
    return [func(t) for t in texts]


def dedup_key(text: str) -> str:
    """Kunci deduplikasi teks ternormalisasi (huruf kecil, alfanumerik saja)."""
    text = normalize_unicode(str(text)).lower()
    text = replace_emoji_with_text(text)
    text = NON_ALNUM_PATTERN.sub(" ", text)
    return normalize_whitespace(text)


def rating_to_label(score) -> Optional[int]:
    """Petakan rating bintang ke label sentimen.

    1-2 -> Negatif (0), 3 -> Netral (1), 4-5 -> Positif (2).
    Mengembalikan ``None`` untuk rating tidak valid.
    """
    try:
        score = int(score)
    except (TypeError, ValueError):
        return None
    if score in (1, 2):
        return 0
    if score == 3:
        return 1
    if score in (4, 5):
        return 2
    return None


def add_sentiment_labels(df: pd.DataFrame, score_col: str = "score") -> pd.DataFrame:
    """Tambahkan kolom ``label`` (int) dan ``sentiment`` (str) dari rating.

    Rating hanya dipakai untuk membuat label (weak supervision), tidak pernah
    dipakai sebagai fitur input model.
    """
    out = df.copy()
    out["label"] = out[score_col].apply(rating_to_label)
    label_to_name = {0: "Negatif", 1: "Netral", 2: "Positif"}
    out["sentiment"] = out["label"].map(label_to_name)
    return out


def clean_reviews_dataframe(
    df: pd.DataFrame,
    text_col: str = "content",
    score_col: str = "score",
    id_col: str = "reviewId",
) -> "tuple[pd.DataFrame, Dict[str, int]]":
    """Bersihkan DataFrame ulasan mentah dan laporkan jumlah pada tiap tahap.

    Tahapan: validasi rating 1-5, hapus missing, dropna teks, strip teks,
    hapus teks kosong/tanpa huruf, deduplikasi berdasarkan reviewId, teks
    persis, dan teks ternormalisasi (setelah spasi/huruf kecil diseragamkan).

    Returns
    -------
    (clean_df, report) di mana ``clean_df`` memiliki kolom ``text`` sebagai
    teks ulasan utama dan ``report`` berisi hitungan tiap tahap.
    """
    report: Dict[str, int] = {"awal": int(len(df))}
    work = df.copy()

    # 1) Rating valid dan kolom teks tersedia
    if text_col not in work.columns or score_col not in work.columns:
        raise ValueError(f"Kolom wajib {text_col!r} dan {score_col!r} harus ada.")
    work = work[work[score_col].apply(rating_to_label).notna()]
    report["setelah_validasi_rating"] = int(len(work))

    # 2) Missing value pada teks dan rating
    work = work.dropna(subset=[text_col, score_col])
    report["setelah_dropna"] = int(len(work))

    # 3) Teks sebagai string, normalisasi Unicode dasar, hapus yang kosong
    work["text"] = work[text_col].astype(str).map(normalize_unicode)
    work["text"] = work["text"].map(lambda t: t.strip())
    has_letter = work["text"].map(lambda t: any(ch.isalpha() for ch in t))
    work = work[work["text"].str.len() > 0]
    work = work[has_letter.loc[work.index]]
    report["setelah_hapus_kosong"] = int(len(work))

    # 4) Deduplikasi berdasarkan review ID
    if id_col in work.columns:
        work = work.drop_duplicates(subset=[id_col], keep="first")
    report["setelah_dedup_reviewId"] = int(len(work))

    # 5) Deduplikasi teks persis, lalu teks ternormalisasi
    work = work.drop_duplicates(subset=["text"], keep="first")
    report["setelah_dedup_teks_persis"] = int(len(work))
    work["_dedup_key"] = work["text"].map(dedup_key)
    work = work[work["_dedup_key"].str.len() > 0]
    work = work.drop_duplicates(subset=["_dedup_key"], keep="first")
    report["setelah_dedup_teks_ternormalisasi"] = int(len(work))
    work = work.drop(columns=["_dedup_key"])

    return work.reset_index(drop=True), report


def build_preprocessing_comparison(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Bangun tabel perbandingan teks asli vs hasil tiga jalur preprocessing."""
    sample = df.head(n).copy()
    text_series = sample["text"] if "text" in sample.columns else sample["content"]
    return pd.DataFrame(
        {
            "teks_asli": text_series.values,
            "klasik_ml": [preprocess_classical(t) for t in text_series],
            "deep_learning": [preprocess_deep(t) for t in text_series],
            "transformer": [preprocess_transformer(t) for t in text_series],
        }
    )


def get_word_counts(texts: Iterable[str]) -> Dict[str, int]:
    """Hitung frekuensi kata (token dibagi spasi) dari kumpulan teks."""
    counts: Dict[str, int] = {}
    for text in texts:
        for token in str(text).split():
            if token:
                counts[token] = counts.get(token, 0) + 1
    return counts


def get_top_words(texts: Iterable[str], top_n: int = 20) -> pd.DataFrame:
    """Kembalikan DataFrame kata teratas: kolom ``kata`` dan ``jumlah``."""
    counts = get_word_counts(texts)
    top = sorted(counts.items(), key=lambda x: x[1], reverse=True)[:top_n]
    return pd.DataFrame(top, columns=["kata", "jumlah"])


def get_top_bigrams(texts: Iterable[str], top_n: int = 20) -> pd.DataFrame:
    """Kembalikan bigram (pasangan kata berurutan) yang paling sering muncul."""
    counts: Dict[str, int] = {}
    for text in texts:
        tokens = str(text).split()
        for first, second in zip(tokens, tokens[1:]):
            bigram = f"{first} {second}"
            counts[bigram] = counts.get(bigram, 0) + 1
    top = sorted(counts.items(), key=lambda x: x[1], reverse=True)[:top_n]
    return pd.DataFrame(top, columns=["bigram", "jumlah"])
