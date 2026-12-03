"""Backend service exposing POST /predict for the exported fraud .joblib model.

Endpoints:
  GET  /health      -> service health (no auth required)
  POST /predict     -> fraud scoring (protected by static X-API-Key)

Input  (JSON body): the 29 RAW features, typed, all required. The server derives
the 6 *_missing flags itself via the exported pipeline (features.RawToModelTransformer).
Output (JSON): {model_name, model_version, fraud_score, is_fraud, threshold}
  fraud_score = predicted probability of fraud; is_fraud = fraud_score >= threshold.

Security: static API key passed in header `x-api-key`. Defaults to
dev-api-key-123; override with the API_KEY environment variable. Wrong or missing
key -> 401 JSON.

Run: uvicorn app:app --host 127.0.0.1 --port 8000
"""
import hashlib
import json
import os
import secrets
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, Header, HTTPException, Security
from fastapi.security import APIKeyHeader
from pydantic import BaseModel

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / 'models' / 'fraud-lgbm.joblib'
META_PATH = APP_DIR / 'models' / 'metadata.json'

with open(META_PATH) as f:
    META = json.load(f)

MODEL_NAME = META['model_name']
THRESHOLD = float(META['threshold'])
RAW_FEATURES = list(META['raw_feature_list'])

# Load the joblib and metadata ONCE at startup.
pipe = joblib.load(MODEL_PATH)
MODEL_VERSION = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()[:12]

API_KEY = os.environ.get('API_KEY', 'dev-api-key-123')
api_key_header = APIKeyHeader(name='x-api-key', auto_error=False)


def _unauthorized():
    raise HTTPException(
        status_code=401,
        detail={'error': 'unauthorized', 'message': 'invalid or missing x-api-key header'},
    )


def _check_key(x_api_key):
    if not x_api_key or not secrets.compare_digest(x_api_key, API_KEY):
        _unauthorized()


class PredictRequest(BaseModel):
    income: float
    name_email_similarity: float
    prev_address_months_count: float
    current_address_months_count: float
    customer_age: float
    days_since_request: float
    intended_balcon_amount: float
    payment_type: str
    zip_count_4w: float
    velocity_6h: float
    velocity_24h: float
    velocity_4w: float
    bank_branch_count_8w: float
    date_of_birth_distinct_emails_4w: float
    employment_status: str
    credit_risk_score: float
    email_is_free: float
    housing_status: str
    phone_home_valid: float
    phone_mobile_valid: float
    bank_months_count: float
    has_other_cards: float
    proposed_credit_limit: float
    foreign_request: float
    source: str
    session_length_in_minutes: float
    device_os: str
    keep_alive_session: float
    device_distinct_emails_8w: float

    model_config = {
        'json_schema_extra': {
            'example': {
                'income': 0.3,
                'name_email_similarity': 0.986506310633034,
                'prev_address_months_count': -1,
                'current_address_months_count': 25,
                'customer_age': 40,
                'days_since_request': 0.0067353870811739,
                'intended_balcon_amount': 102.45371092469456,
                'payment_type': 'AA',
                'zip_count_4w': 1059,
                'velocity_6h': 13096.035018400871,
                'velocity_24h': 7850.955007125409,
                'velocity_4w': 6742.080561007602,
                'bank_branch_count_8w': 5,
                'date_of_birth_distinct_emails_4w': 5,
                'employment_status': 'CB',
                'credit_risk_score': 163,
                'email_is_free': 1,
                'housing_status': 'BC',
                'phone_home_valid': 0,
                'phone_mobile_valid': 1,
                'bank_months_count': 9,
                'has_other_cards': 0,
                'proposed_credit_limit': 1500.0,
                'foreign_request': 0,
                'source': 'INTERNET',
                'session_length_in_minutes': 16.224843433978073,
                'device_os': 'linux',
                'keep_alive_session': 1,
                'device_distinct_emails_8w': 1,
            }
        }
    }


class PredictResponse(BaseModel):
    model_name: str
    model_version: str
    fraud_score: float
    is_fraud: bool
    threshold: float


app = FastAPI(title='Fraud Prediction API', version=MODEL_VERSION)


@app.get('/health')
def health():
    return {'status': 'ok'}


@app.post('/predict', response_model=PredictResponse)
def predict(
    req: PredictRequest,
    x_api_key: str | None = Security(api_key_header),
):
    _check_key(x_api_key)
    # Server derives the *_missing flags itself; client sends only the 29 raw features.
    df = pd.DataFrame([req.model_dump()])[RAW_FEATURES]
    score = float(pipe.predict_proba(df)[:, 1][0])
    return PredictResponse(
        model_name=MODEL_NAME,
        model_version=MODEL_VERSION,
        fraud_score=score,
        is_fraud=bool(score >= THRESHOLD),
        threshold=THRESHOLD,
    )
