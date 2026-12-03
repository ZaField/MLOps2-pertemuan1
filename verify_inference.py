"""Verify inference from the exported .joblib model (replaces the old baseline-only script).

Loads models/fraud-lgbm.joblib with joblib only, runs real rows from data/Base.csv,
and proves the loaded pipeline reproduces the notebook's month-3 scores.
"""
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / 'models' / 'fraud-lgbm.joblib'
META_PATH = APP_DIR / 'models' / 'metadata.json'
SCORES_PATH = APP_DIR / 'models' / 'val3_scores_lgbm.npy'
DATA_PATH = APP_DIR / 'data' / 'Base.csv'
TARGET_FPR = 0.05

meta = json.load(open(META_PATH))
MODEL_NAME = meta['model_name']
THRESHOLD = float(meta['threshold'])
RAW_FEATURES = meta['raw_feature_list']

# model_version = first 12 chars of sha256 of the joblib file
MODEL_VERSION = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()[:12]

pipe = joblib.load(MODEL_PATH)  # joblib only; no pickle / booster loading here


def tpr_at_fpr(y_true, y_score, target=TARGET_FPR):
    fpr, tpr, thr = roc_curve(y_true, y_score)
    idx = (fpr <= target).sum() - 1
    return float(tpr[idx]), float(thr[idx])


def lecturer_json(score):
    return {
        'model_name': MODEL_NAME,
        'model_version': MODEL_VERSION,
        'fraud_score': round(float(score), 6),
        'is_fraud': bool(float(score) >= THRESHOLD),
        'threshold': THRESHOLD,
    }


def main():
    df = pd.read_csv(DATA_PATH)
    val3 = df[df['month'] == 3].copy()

    # ---- correctness proof: loaded pipeline == notebook month-3 scores ----
    X_val3 = val3[RAW_FEATURES]
    scores = pipe.predict_proba(X_val3)[:, 1]
    saved = np.load(SCORES_PATH)
    ok_allclose = bool(np.allclose(scores, saved, atol=1e-6))

    auc = float(roc_auc_score(val3['fraud_bool'], scores))
    tpr_own, thr_own = tpr_at_fpr(val3['fraud_bool'], scores)
    pred = (scores >= THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(val3['fraud_bool'], pred).ravel()
    fpr_at = fp / (fp + tn)
    tpr_at = tp / (tp + fn)

    m3 = meta['month3']
    print("=== Correctness: loaded pipeline vs notebook month-3 ===")
    print("model_name     :", MODEL_NAME)
    print("model_version  :", MODEL_VERSION)
    print("threshold      :", THRESHOLD, "(from THIS model's tune set, metadata.json)")
    print("np.allclose(scores, notebook scores, atol=1e-6):", ok_allclose)
    print("AUC            : %.4f  (metadata %.4f)" % (auc, m3['auc']))
    print("TPR@5%%FPR own  : %.4f  (metadata %.4f)" % (tpr_own, m3['tpr_at_5fpr_own_roc']))
    print("thr own ROC    : %.6f  (metadata %.6f)" % (thr_own, m3['threshold_own_roc']))
    print("at saved thr   : FPR=%.5f TPR=%.4f  (metadata FPR=%.5f TPR=%.4f)"
          % (fpr_at, tpr_at, m3['fpr_at_saved_threshold'], m3['tpr_at_saved_threshold']))
    print("confusion      : tn=%d fp=%d fn=%d tp=%d  (metadata %s)"
          % (tn, fp, fn, tp, m3['confusion']))
    assert ok_allclose, "loaded pipeline scores differ from notebook scores!"
    assert abs(auc - m3['auc']) < 1e-6
    assert abs(tpr_own - m3['tpr_at_5fpr_own_roc']) < 1e-6
    assert abs(fpr_at - m3['fpr_at_saved_threshold']) < 1e-9
    assert abs(tpr_at - m3['tpr_at_saved_threshold']) < 1e-9
    print("ALL CORRECTNESS ASSERTIONS PASSED")

    # ---- three REAL rows: one non-fraud, one fraud, one random ----
    non_fraud = val3[val3['fraud_bool'] == 0].iloc[0]
    fraud = val3[val3['fraud_bool'] == 1].iloc[0]
    random_row = val3.sample(random_state=42).iloc[0]

    print("\n=== Lecturer-format JSON on 3 real rows from Base.csv (month 3) ===")
    for label, row in [('non-fraud', non_fraud), ('fraud', fraud), ('random', random_row)]:
        one = pd.DataFrame([row[RAW_FEATURES].to_dict()])[RAW_FEATURES]
        score = float(pipe.predict_proba(one)[:, 1][0])
        print(label + ":", json.dumps(lecturer_json(score)))


if __name__ == '__main__':
    main()
