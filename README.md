# Analisis Sentimen Review Aplikasi Shopee (Google Play Store)

Project klasifikasi sentimen ulasan aplikasi **Shopee Indonesia (`com.shopee.id`)** berbahasa Indonesia yang diambil sendiri dari Google Play Store menggunakan `google-play-scraper`, mulai dari pengumpulan data, pembersihan teks, EDA, perbandingan model baseline berbasis TF-IDF, error analysis, hingga aplikasi demo Streamlit.

## Struktur Project

```text
sentimen-playstore/
├── data/
│   ├── shopee_raw.csv          # Data mentah hasil scraping (10.000 review, 3 kolom)
│   └── shopee_clean.csv        # Data bersih siap latih (7.031 review)
├── models/
│   ├── sentiment_model.joblib  # Pipeline TF-IDF (1,2) + Logistic Regression
│   └── model_metadata.json     # Metadata & metrik evaluasi model final
├── 1.Scrape.ipynb              # Pengambilan data review dari Google Play Store
├── 2.prediksi_sentimen.ipynb   # Cleaning, EDA, modeling, error analysis, simpan model
├── text_utils.py               # Fungsi preprocessing teks bersama (untuk Streamlit)
├── app.py                      # Aplikasi web interaktif Streamlit
├── requirements.txt            # Daftar dependency Python
└── .gitignore
```

## Dataset

- **Sumber:** Google Play Store (`com.shopee.id`, `lang="id"`, `country="id"`, `sort=Sort.NEWEST`).
- **Jumlah mentah:** `10.000` ulasan (`2026-11-24` s/d `2026-12-27`).
- **Privasi & anti-leakage:** hanya menyimpan `content`, `score`, dan `at`. Kolom `userName`, `userImage`, `reviewId`, serta balasan CS (`replyContent`) dibuang.
- **Label:** bintang `1–2` = **Negatif (`1`)**, bintang `4–5` = **Positif (`0`)**, bintang `3` dibuang.
- **Hasil cleaning & deduplikasi:** `9.581` (tanpa bintang 3) → `9.488` (buang teks kosong) → **`7.031`** review unik (`55,2%` Positif / `3.881`, `44,8%` Negatif / `3.150`).

## Temuan Utama EDA

1. **Deduplikasi menyeimbangkan data:** sebelum dedup proporsi Positif `65,7%` vs Negatif `34,3%`; setelah dedup menjadi `55,2%` vs `44,8%` karena mayoritas duplikat adalah review positif pendek (`bagus`, `mantap`, `ok`).
2. **Review negatif hampir 3× lebih panjang:** median **16 kata** (negatif) vs **6 kata** (positif).
3. **Keluhan dominan:** kata `iklan` muncul **1.078×** di review negatif; kata negasi `tidak` muncul tinggi di negatif (`2.371×`) maupun positif (`586×`), sehingga tidak boleh dihapus sebagai stopword.
4. **Anomali tanggal akhir:** volume review stabil di akhir Nov – 9 Des 2026 (~400–500/hari), lalu turun tajam pada 10–27 Des 2026 (kemungkinan jeda/filter indexing Play Store).

## Hasil Perbandingan Model

Split **80/20** dengan `stratify=y` dan `random_state=42` (`5.624` train / `1.407` test). Seluruh vektorisasi dibungkus di dalam `Pipeline` untuk mencegah *data leakage*.

### Baseline TF-IDF Unigram `(1, 1)` pada Test Set

| Model | Precision (Negatif) | Recall (Negatif) | F1 (Negatif) | Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| Logistic Regression | **0.87** | 0.89 | **0.88** | **0.89** |
| Multinomial Naive Bayes | 0.84 | **0.93** | **0.88** | **0.89** |
| Linear SVM (`LinearSVC`) | 0.85 | 0.86 | 0.86 | 0.87 |

### Eksperimen N-gram (5-fold CV pada Train Set — Logistic Regression)

- `(1, 1)`: F1 = **`0.8651`**
- `(1, 2)`: F1 = **`0.8742`** *(+0.0091)*

### Model Final: `TfidfVectorizer(ngram_range=(1, 2))` + `LogisticRegression(max_iter=1000)`

| Metrik (Test Set) | Nilai |
| :--- | :---: |
| **F1 Negatif** | **0.8819** |
| **Recall Negatif** | **0.9127** |
| **Precision Negatif** | **0.8531** |
| **Accuracy** | **0.8905** |

## Insight Error Analysis

- **Label noise:** dari 15 sampel "salah tebak" Logistic Regression, minimal 6 review justru tebakan modelnya tepat (misal bintang rendah padahal memuji, atau bintang 4–5 padahal berisi komplain kurir/video blank/ongkir).
- **Peran bigram:** tanpa bigram, review seperti `"sangat tidak membantu"` gagal terdeteksi negatif karena bobot positif kuat pada `sangat` dan `membantu`.
- **Limitasi:** beberapa slang pendek (`jlk`, `gaje`) belum ada di `kamus_slang`, ulasan *mixed sentiment* masih menantang bagi model linear TF-IDF, dan data hanya mencakup rentang waktu sekitar 1 bulan.

## Cara Menjalankan

```bash
# 1. Install dependency
pip install -r requirements.txt

# 2. (Opsional) Jalankan ulang notebook scraping / training
jupyter notebook

# 3. Jalankan aplikasi Streamlit
streamlit run app.py
```

> Catatan: `models/sentiment_model.joblib` dan `models/model_metadata.json` sudah tersedia, jadi `app.py` dapat langsung dijalankan setelah `streamlit` terinstall.
