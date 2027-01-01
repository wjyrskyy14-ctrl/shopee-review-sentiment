"""Utilitas preprocessing teks ulasan Shopee (selaras dengan 2.prediksi_sentimen.ipynb)."""

import re

KAMUS_SLANG = {
    "yg": "yang", "tp": "tapi", "tpi": "tapi",
    "ga": "tidak", "gak": "tidak", "gk": "tidak", "g": "tidak",
    "tdk": "tidak", "nggak": "tidak", "ngga": "tidak",
    "gabisa": "tidak bisa",
    "bgt": "banget", "udh": "sudah", "udah": "sudah", "dah": "sudah",
    "kalo": "kalau", "klo": "kalau", "karna": "karena",
    "sy": "saya", "gw": "saya", "gua": "saya", "gue": "saya",
    "jg": "juga", "dgn": "dengan", "pdhl": "padahal", "skrg": "sekarang",
    "apk": "aplikasi", "app": "aplikasi",
    "shope": "shopee", "shoppe": "shopee", "shoope": "shopee",
    "baguss": "bagus",
}


def clean_text(text: str) -> str:
    """Membersihkan teks review sebelum masuk ke model TF-IDF."""
    text = str(text).lower()
    text = re.sub(r"(.)\1{2,}", r"\1", text)
    text = re.sub(r"http\S+|@\w+|#\w+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    kata = [KAMUS_SLANG.get(k, k) for k in text.split()]
    return " ".join(kata)
