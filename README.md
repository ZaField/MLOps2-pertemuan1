# Kasus A — Deteksi Fraud Pembukaan Rekening Bank (BAF)

## Tujuan
Score setiap pendaftaran rekening baru berdasarkan kemungkinan fraud (`fraud_bool`).
Maksimalkan **TPR** (fraud terdeteksi) dengan batas **FPR <= 5%** (nasabah jujur yang salah ditandai).
Metrik utama: **TPR @ FPR 5%** pada final validation (bulan 3).

## Metode
Model utama: LightGBM (binary classifier). Referensi: Logistic Regression. Semua preprocessing difit pada train hanya sekali dan digunakan ulang pada inference (tidak ada yang difit pada tune atau bulan 3).

## Preprocessing
Kolom yang nilainya negatif berarti missing (`prev_address_months_count`, `current_address_months_count`, `bank_months_count`, `session_length_in_minutes`, `device_distinct_emails_8w`, `intended_balcon_amount`) diubah ke NaN dan diberi indikator biner `<col>_missing`. Aturan missing diputuskan per kolom: `intended_balcon_amount` menggunakan "< 0" (71.76% nilai negatif, bukan -1), siswa lainnya pakai "== -1". Difit pada train hanya. Kolom kategorikal (`payment_type`, `employment_status`, `housing_status`, `source`, `device_os`) dicast ke `category` dan ditangani secara native LightGBM. Kolom konstan (`device_fraud_count`) dan `month` di-drop. Numerik di-downcast ke float32/int32.

## Split temporal (3-way)
Train: bulan 0,1 (260.060 baris, fraud 1.04%). Tune: bulan 2 (136.979 baris, fraud 0.87%). Final validation: bulan 3 (150.936 baris, fraud 0.92%).
Alasan: di produksi model menilai aplikasi masa depan, jadi validasi harus setelah pelatihan dalam waktu. Split acak membocorkan pola waktu. `month` hanya untuk split, bukan fitur. Hanya tune set (bulan 2) yang dipakai untuk early stopping, pemilihan `scale_pos_weight`, dan pemilihan ambang batas. Bulan 3 di-skor sekali saja di akhir, tidak pernah di-tune.

## Hasil pada bulan 3 (final validation)
| Model | ROC-AUC | TPR @ FPR 5% (resmi, ROC milik bulan 3) | 95% CI |
|---|---|---|---|
| LightGBM | 0.9114 | 0.5661 | [0.5391, 0.5911] |
| Logistic Regression | 0.9026 | 0.5359 | [0.5136, 0.5621] |

LightGBM dipilih (TPR@5%FPR lebih tinggi pada tune set: 0.5359 vs baseline 0.4950; `scale_pos_weight` dicoba tapi tidak dipilih). Ambang batas disimpan: 0.03098 (dipilih pada tune/bulan 2).

Angka realistis (ambang bulan 2 dipadankan pada bulan 3): LightGBM FPR=0.08593, TPR=0.6889, confusion (TN=136693, FP=12851, FN=433, TP=959) → 959 fraud tertangkap, 433 terlewat, 12.851 nasabah jujur salah flag. Catatan: ambang yang dipilih pada bulan 2 bisa menghasilkan FPR sedikit berbeda (di sini di atas 5%) pada bulan 3 — ini batasan dari hanya menggunakan satu bulan final.

Bootstrap (200 resample, seed 42): selisih TPR (LightGBM − baseline) = 0.0283, 95% CI [0.0073, 0.0496] → keuntungan jelas lebih besar dari noise.

## Mengapa LightGBM
Data tabular, menangani missing value dan kategorikal secara native, kuat pada data tidak seimbang (fraud ~1%), dan cepat di CPU.

## Keterbatasan
Hanya 1 bulan final validation (bulan 3), risiko drift distribusi, ambang dari bulan 2 bisa menghasilkan FPR yang sedikit berbeda pada bulan 3, dan fitur sensitif seperti usia, income, dan housing_status perlu dipantau dari segi fairness.

## File
`models/model.txt` (booster LightGBM), `models/threshold.json` (ambang batas + daftar fitur), `notebook.ipynb`, `features.py` (preprocessing pipeline).
Tempatkan `data/Base.csv` sendiri — file data **tidak di-commit** (lihat `.gitignore`).

## Cara menjalankan
1. Letakkan `data/Base.csv`.
2. `pip install -r requirements.txt`
3. Jalankan `notebook.ipynb` atas ke bawah (Restart & Run All). Semua path relatif.
