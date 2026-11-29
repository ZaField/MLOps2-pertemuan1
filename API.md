# Fraud Prediction API — /predict (MLOps2-pertemuan1)

## Purpose
Kasus A — Deteksi Fraud Pembukaan Rekening Bank (BAF). Scoring kemungkinan fraud (`fraud_bool`) pada setiap pendaftaran rekening baru.
Maksimalkan **TPR** dengan batas **FPR <= 5%**. Diekspos sebagai REST API dengan satu endpoint terlindungi:
`POST /predict` -> `{model_name, model_version, fraud_score, is_fraud, threshold}` (bentuk sesuai contoh dosen, adjustable).

## Model yang diekspor
- File: `models/fraud-lgbm.joblib` (satu `sklearn.Pipeline` yang menerima **29 fitur mentah** sebagai DataFrame: menambah indikator missing `<col>_missing` dengan aturan dari train, cast kategorikal, lalu klasifier `LGBMClassifier`). Dimuat hanya dengan `joblib.load()`.
- Mengapa LGBMClassifier, bukan HistGradientBoosting: HGB tunne TPR@5%FPR = 0.4942, di bawah baseline 0.4950 dan jauh di bawah LightGBM referensi 0.5661 → HGB "clearly worse", jadi dipakai LGBMClassifier di dalam Pipeline yang sama (lightgbm tetap di requirements).
- `models/metadata.json`: model_name, threshold (dipilih pada **tune/bulan 2 dari model ini sendiri**, 0.030399907948830806 — **tidak pernah** digunakan threshold LightGBM untuk model lain), target_fpr 0.05, raw_feature_list (29 nama), categorical (5 nama), missing_value_rule, dan metrik month-3.
- model_version = 12 karakter pertama sha256 berkas .joblib = `6dbe61c3f17f`.

## Cara menjalankan

### A. Tanpa Docker (venv)
1. Letakkan `data/Base.csv`.
2. `python -m venv .venv && .venv\Scripts\activate` (Windows) atau `source .venv/bin/activate`.
3. `pip install -r requirements.txt` (runtime). Untuk notebook: `pip install -r requirements-dev.txt`.
4. `uvicorn app:app --host 127.0.0.1 --port 8000`
5. Buka `http://127.0.0.1:8000/docs` untuk Swagger UI ("Try it out").

### B. Docker
1. `docker build -t fraud-api:mlops2 .`
2. `docker run -d -p 8000:8000 -e API_KEY=dev-api-key-123 fraud-api:mlops2` (API key dilewatkan runtime lewat `-e`, **tidak pernah dimasukkan ke image**).
3. API tersedia di `http://127.0.0.1:8000`.

## Keamanan
Setiap request ke `POST /predict` perlu header:
```
X-API-Key: <api_key>
```
Nilai default `dev-api-key-123`, bisa di-override via environment variable `API_KEY`.
- Key salah atau tidak ada -> `401 Unauthorized` JSON.
- `GET /health` tidak perlu key.

## Endpoint table

| Endpoint | Method | Auth | Request | Response |
|---|---|---|---|---|
| /health | GET | tidak | — | `{ "status": "ok" }` (200) |
| /predict | POST | X-API-Key | 29 raw features (semua wajib) | `{ model_name, model_version, fraud_score, is_fraud, threshold }` (200) |

- `fraud_score`: probabilitas fraud (0-1).
- `is_fraud`: `true` jika `fraud_score >= threshold`, else `false`.
- `threshold`: ambang dari tune set (bulan 2) model yang sama.
- Fitur yang hilang (`-1` / negatif untuk `intended_balcon_amount`) dan 6 kolom `*_missing` diturunkan sendiri oleh server; klien hanya kirim 29 fitur mentah.
- Feature yang kurang -> `422` (Pydantic validation).

## Request example (Swagger "Try it out" / Postman)
```http
POST http://127.0.0.1:8000/predict
X-API-Key: dev-api-key-123
Content-Type: application/json

{
  "income": 0.3,
  "name_email_similarity": 0.986506310633034,
  "prev_address_months_count": -1,
  "current_address_months_count": 25,
  "customer_age": 40,
  "days_since_request": 0.0067353870811739,
  "intended_balcon_amount": 102.45371092469456,
  "payment_type": "AA",
  "zip_count_4w": 1059,
  "velocity_6h": 13096.035018400871,
  "velocity_24h": 7850.955007125409,
  "velocity_4w": 6742.080561007602,
  "bank_branch_count_8w": 5,
  "date_of_birth_distinct_emails_4w": 5,
  "employment_status": "CB",
  "credit_risk_score": 163,
  "email_is_free": 1,
  "housing_status": "BC",
  "phone_home_valid": 0,
  "phone_mobile_valid": 1,
  "bank_months_count": 9,
  "has_other_cards": 0,
  "proposed_credit_limit": 1500.0,
  "foreign_request": 0,
  "source": "INTERNET",
  "session_length_in_minutes": 16.224843433978073,
  "device_os": "linux",
  "keep_alive_session": 1,
  "device_distinct_emails_8w": 1
}
```

## Response example
```json
{
  "model_name": "fraud-lgbm",
  "model_version": "6dbe61c3f17f",
  "fraud_score": 0.0018534795549989317,
  "is_fraud": false,
  "threshold": 0.030399907948830806
}
```
Baris fraud nyata (contoh lain): `fraud_score: 0.4028583310241792, is_fraud: true`.

## Error codes
| Code | Artinya | Penyebab |
|---|---|---|
| 200 | OK | Berhasil |
| 401 | Unauthorized | Header `X-API-Key` hilang atau salah |
| 422 | Unprocessable Entity | Body JSON tidak valid atau fitur wajib kurang |

## Cara menguji
1. **Swagger:** buka `http://127.0.0.1:8000/docs`, pilih POST /predict -> "Try it out", tempel request contoh di atas, Execute. Lihat response 200.
2. **Postman:** impor `postman_collection.json` (variabel `base_url` = `http://127.0.0.1:8000`, `api_key` = `dev-api-key-123`). Jalankan: health, predict valid key (fraud + non-fraud row), predict wrong key (401), predict missing key (401), predict missing feature (422). Setiap request sudah sertakan header `X-API-Key: {{api_key}}` dan example response.
3. **verify_inference.py:** `python verify_inference.py` — memuat .joblib dengan joblib, membandingkan skor month-3 dengan notebook (np.allclose TRUE), serta mencetak JSON format dosen untuk 3 baris nyata dari Base.csv (non-fraud, fraud, random).

## File
- `app.py` — FastAPI service.
- `verify_inference.py` — standalone .joblib inference check.
- `features.py` — preprocessing + `RawToModelTransformer` (dipakai notebook dan API).
- `models/fraud-lgbm.joblib`, `models/metadata.json` — model yang diekspor.
- `postman_collection.json` — koleksi Postman (5 request, example responses).
- `requirements.txt` — runtime (flask dihapus); `requirements-dev.txt` — notebook.
- `Dockerfile`, `.dockerignore` — build Docker (bonus).
