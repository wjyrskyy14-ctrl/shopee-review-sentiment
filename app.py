"""Aplikasi Streamlit untuk prediksi sentimen review aplikasi Shopee."""

import json
from pathlib import Path

import joblib
import streamlit as st

from text_utils import clean_text

MODEL_PATH = Path("models/sentiment_model.joblib")
METADATA_PATH = Path("models/model_metadata.json")

st.set_page_config(
    page_title="Analisis Sentimen Review Shopee",
    page_icon="🛒",
    layout="centered",
)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metadata():
    if METADATA_PATH.exists():
        return json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return {}


st.title("🛒 Analisis Sentimen Review Shopee")
st.write(
    "Masukkan teks ulasan berbahasa Indonesia untuk memprediksi apakah sentimennya "
    "**Positif** atau **Negatif** menggunakan model TF-IDF + Logistic Regression."
)

if not MODEL_PATH.exists():
    st.error(
        "File model `models/sentiment_model.joblib` belum ditemukan. "
        "Jalankan `2.prediksi_sentimen.ipynb` terlebih dahulu untuk melatih dan menyimpan model."
    )
    st.stop()

model = load_model()
metadata = load_metadata()

with st.sidebar:
    st.header("Info Model")
    if metadata:
        metrics = metadata.get("metrics_test", {})
        st.write(f"**Model:** {metadata.get('model_name', '-')}")
        st.write(
            f"**Rentang Data:** {metadata.get('date_range', {}).get('start', '-')} "
            f"s/d {metadata.get('date_range', {}).get('end', '-')}"
        )
        st.write(f"**Data Bersih:** {metadata.get('dataset_clean_rows', '-')} review")
        st.divider()
        st.metric("F1 Negatif (Test)", f"{metrics.get('f1_negatif', 0):.2%}")
        col1, col2 = st.columns(2)
        col1.metric("Precision", f"{metrics.get('precision_negatif', 0):.2%}")
        col2.metric("Recall", f"{metrics.get('recall_negatif', 0):.2%}")
        st.metric("Accuracy", f"{metrics.get('accuracy', 0):.2%}")
    else:
        st.info("Metadata model belum tersedia.")

st.subheader("Coba Contoh Cepat")
contoh_review = {
    "Keluhan iklan": "iklan nya maksa banget ganggu orang lagi main game",
    "Keluhan pengiriman": "paket udah seminggu lewat estimasi tapi belum sampai juga, cs ga membantu",
    "Negasi positif": "sangat tidak membantu saat transaksi, prosesnya lama banget",
    "Ulasan positif": "belanja di shopee murah, banyak gratis ongkir dan pengiriman cepat",
}

if "review_input" not in st.session_state:
    st.session_state["review_input"] = ""

cols = st.columns(len(contoh_review))
for col, (label, teks) in zip(cols, contoh_review.items()):
    if col.button(label, use_container_width=True):
        st.session_state["review_input"] = teks

user_input = st.text_area(
    "Tulis atau tempel review Shopee di sini:",
    key="review_input",
    height=120,
    placeholder="Contoh: pengiriman cepat banget dan barang sesuai pesanan!",
)

if st.button("Prediksi Sentimen", type="primary", use_container_width=True):
    teks_bersih = clean_text(user_input)
    if not teks_bersih:
        st.warning("Teks kosong atau tidak mengandung huruf setelah dibersihkan. Coba tulis kalimat lain.")
    else:
        prediksi = int(model.predict([teks_bersih])[0])
        proba = model.predict_proba([teks_bersih])[0]
        prob_pos, prob_neg = float(proba[0]), float(proba[1])

        st.divider()
        if prediksi == 1:
            st.error(f"### Hasil: **Negatif** ({prob_neg:.1%})")
        else:
            st.success(f"### Hasil: **Positif** ({prob_pos:.1%})")

        col_a, col_b = st.columns(2)
        col_a.progress(prob_pos, text=f"Positif: {prob_pos:.1%}")
        col_b.progress(prob_neg, text=f"Negatif: {prob_neg:.1%}")

        with st.expander("Lihat hasil preprocessing teks"):
            st.code(teks_bersih, language="text")
