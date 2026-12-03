import nbformat as nbf

def md(s):
    return nbf.v4.new_markdown_cell(s)

def code(s):
    return nbf.v4.new_code_cell(s)

cells = []

cells.append(md("""
# Kasus A — Deteksi Fraud Pembukaan Rekening Bank (BAF)

Tujuan: skor setiap pendaftaran rekening baru berdasarkan kemungkinan fraud (`fraud_bool`).
Maksimalkan **TPR** (fraud terdeteksi) dengan batas **FPR <= 5%** (nasabah jujur yang salah ditandai).
Metrik utama: **TPR @ FPR 5%** pada final validation (bulan 3).
Model utama: LightGBM. Referensi: Logistic Regression. Semua preprocessing difit pada train hanya sekali dan digunakan ulang pada inference (tidak ada yang difit pada tune atau bulan 3).
"""))

cells.append(code(r'''
import os, json, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import roc_curve, roc_auc_score, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

import lightgbm as lgb
import joblib

import sys
sys.path.insert(0, os.getcwd())
from features import (RANDOM_STATE, TARGET_FPR, TARGET, MONTH, MISSING_COLS, CATS,
                      infer_missing_rule, add_missing_indicators, cast_and_downcast,
                      transform_features, fit_feature_cols)

def tpr_at_fpr(y_true, y_score, target=0.05):
    from sklearn.metrics import roc_curve
    fpr, tpr, thr = roc_curve(y_true, y_score)
    idx = (fpr <= target).sum() - 1
    return float(tpr[idx]), float(thr[idx])

warnings.filterwarnings('ignore')
np.random.seed(RANDOM_STATE)

DATA_PATH = os.path.join('data', 'Base.csv')
KEEP_MONTHS = {0, 1, 2, 3}

df = pd.read_csv(DATA_PATH)
df = df[df[MONTH].isin(KEEP_MONTHS)].copy()
print("Load & filter selesai. shape:", df.shape)
'''))

cells.append(md("""
## 1. EDA — class balance dan missing value (-1)

Label: `fraud_bool` (1 = fraud). Fraud hanya sekitar 1% (0.97% pada data terfilter), oleh karena itu accuracy sudah tidak bermakna dan metrik yang dipakai adalah TPR@FPR 5%.
"Missing" di sini bernilai negatif: beberapa kolom pakai -1 untuk menandakan data yang tidak tersedia. Untuk setiap kolom numerik dicatat nilai minimum, proporsi sama dengan -1, dan proporsi lebih kecil dari 0.
`intended_balcon_amount` punya 0 nilai tepat -1 namun 71.76% nilai negatif lainnya (min -15.17), sehingga missing-nya adalah angka negatif bukan -1 — diubah ke aturan "< 0". Sementara `prev_address_months_count` (68.90% sama -1) dan `bank_months_count` (24.98% sama -1) tetap pakai aturan "== -1".
"""))

cells.append(code(r'''
print("=== Fraud rate keseluruhan (data terfilter) ===")
print("fraud rate: %.5f" % df['fraud_bool'].mean())
print("\n=== Fraud by month ===")
print(df.groupby(MONTH)['fraud_bool'].agg(['count', 'sum', 'mean']))

numeric_cols = [c for c in df.columns if c not in (TARGET, MONTH) and pd.api.types.is_numeric_dtype(df[c])]
print("\n=== Missing-value evidence: setiap kolom numerik (data terfilter) ===")
print("%-35s %10s %10s %10s" % ("column", "min", "share==-1", "share<0"))
EDA_EVIDENCE = []
for c in numeric_cols:
    s = df[c]
    EDA_EVIDENCE.append((c, float(s.min()), float((s == -1).mean()), float((s < 0).mean())))
for c, mn, se, sl in EDA_EVIDENCE:
    print("%-35s %10.4f %10.5f %10.5f" % (c, mn, se, sl))
'''))

cells.append(md("""
**Temuan dan perubahan:** aturan missing diputuskan secara otomatis per kolom. `intended_balcon_amount` beralih dari "== -1" ke "< 0" karena mayoritas missing-nya adalah angka negatif lain, bukan -1. Flag `<col>_missing` kini tidak lagi kosong (misal `intended_balcon_amount_missing` = 186.718 pada train). Aturan ini difit pada **train saja** dan disimpan ke `models/threshold.json` agar inference pada masa depan gunakan aturan yang sama.
"""))

cells.append(md("""
## 2. Split temporal (3-way)

Train: bulan 0 dan 1. Tune: bulan 2. Final validation (nilai yang dilaporkan): bulan 3.

Alasan: di produksi model menilai aplikasi yang datang di masa depan, jadi validasi harus datang setelah pelatihan dalam waktu. Split acak membocorkan pola waktu dan memberikan skor terlalu optimistik. `month` hanya untuk split, **bukan** fitur model. Hanya tune set (bulan 2) yang dipakai untuk early stopping, pemilihan `scale_pos_weight`, dan pemilihan ambang batas. Bulan 3 adalah skor sekali saja di akhir, tidak pernah disentuh saat tuning.
"""))

cells.append(code(r'''
train = df[df[MONTH].isin({0, 1})].copy()
tune  = df[df[MONTH] == 2].copy()
val3  = df[df[MONTH] == 3].copy()

y_train = train[TARGET].values
y_tune  = tune[TARGET].values
y_val3  = val3[TARGET].values

print("=== Split temporal (3-way) ===")
print("train (bulan 0,1): %s | fraud rate: %.5f" % (train.shape, train[TARGET].mean()))
print("tune  (bulan 2)  : %s | fraud rate: %.5f" % (tune.shape,   tune[TARGET].mean()))
print("val3  (bulan 3)  : %s | fraud rate: %.5f" % (val3.shape,   val3[TARGET].mean()))
'''))

cells.append(md("""
**Tabel split:** train (bulan 0,1) 260.060 baris, fraud rate 1.04%; tune (bulan 2) 136.979 baris, fraud rate 0.87%; final validation (bulan 3) 150.936 baris, fraud rate 0.92%. Fraud tetap langka di setiap split, jadi metrik TPR@FPR 5% tetap relevan.
"""))

cells.append(md("""
## 3. Preprocessing (satu fungsi, difit hanya pada train)

Deteksi kolom konstan dan daftar fitur dilakukan pada **train only**. Aturan missing (eq -1 vs lt 0) juga diinferensi pada train only. Semua transformasi (missing indicator, cast categorical, downcast) bebas dari fitting dan digunakan ulang pada tune, bulan 3, dan inference.
"""))

cells.append(code(r'''
MISSING_RULE = infer_missing_rule(train, MISSING_COLS)
print("\nMissing-value rule (fit pada train only):", MISSING_RULE)

feature_cols, constant_cols = fit_feature_cols(train, MISSING_RULE)
cat_cols = [c for c in CATS if c in feature_cols]

print("\nDropped constant columns (train only):", constant_cols)
print("Feature count:", len(feature_cols))
print("Categorical features:", cat_cols)

# Missing counts baru pada train
X_train_check = transform_features(train, feature_cols, MISSING_RULE)
print("\n=== Missing counts (train, setelah aturan baru) ===")
for c in MISSING_COLS:
    flag = c + '_missing'
    if flag in X_train_check.columns:
        print("  %s: %d" % (flag, int(X_train_check[flag].sum())))
'''))

cells.append(md("""
## 4. Baseline — Logistic Regression

Preprocessing: median impute + standardize (numerik), most_frequent impute + one-hot (kategorikal). `class_weight='balanced'` karena data tidak seimbang. Difit hanya pada train; dievaluasi pada tune dan akhir pada bulan 3.
"""))

cells.append(code(r'''
X_train_p = transform_features(train, feature_cols, MISSING_RULE)
X_tune_p  = transform_features(tune,  feature_cols, MISSING_RULE)
X_val3_p  = transform_features(val3,  feature_cols, MISSING_RULE)

numeric_cols_b = [c for c in feature_cols if c not in CATS]

preprocess_baseline = ColumnTransformer([
    ('num', Pipeline([('imputer', SimpleImputer(strategy='median')),
                      ('scaler', StandardScaler())]), numeric_cols_b),
    ('cat', Pipeline([('imputer', SimpleImputer(strategy='most_frequent')),
                      ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))]), cat_cols),
], remainder='drop')

X_train_base = preprocess_baseline.fit_transform(X_train_p)
X_tune_base  = preprocess_baseline.transform(X_tune_p)
X_val3_base  = preprocess_baseline.transform(X_val3_p)

base = LogisticRegression(max_iter=2000, class_weight='balanced',
                          random_state=RANDOM_STATE, n_jobs=-1)
base.fit(X_train_base, y_train)

base_tune_score = base.predict_proba(X_tune_base)[:, 1]
base_val3_score = base.predict_proba(X_val3_base)[:, 1]

base_tune_tpr, base_tune_thr = tpr_at_fpr(y_tune, base_tune_score, TARGET_FPR)
print("Baseline (tune bulan 2): AUC=%.4f  TPR@5%%FPR=%.4f  thr=%.5f"
      % (roc_auc_score(y_tune, base_tune_score), base_tune_tpr, base_tune_thr))
'''))

cells.append(md("""
## 5. Model utama — LightGBM

Awal: n_estimators=2000, learning_rate=0.03, num_leaves=47, min_child_samples=100,
subsample=0.8, colsample_bytree=0.8, reg_lambda=1, early stopping 100 pada **tune** AUC.
Coba dengan dan tanpa `scale_pos_weight`; simpan yang menghasilkan TPR@5%FPR lebih tinggi pada **tune set (bulan 2)** saja. Ambang batas dipilih pada tune set, bukan pada bulan 3.

TPR @ FPR 5% dalam satu kalimat: dari 100 pelaku penipuan, sekian orang tertangkap jika bank boleh salah menandai 5% nasabah jujur. Semakin tinggi TPR pada batas FPR 5%, semakin banyak penipuan yang terkena sampingan tanpa terlalu banyak gangguan pada nasabah jujur.
"""))

cells.append(code(r'''
lgb_train = lgb.Dataset(X_train_p, label=y_train, categorical_feature=cat_cols)
lgb_tune  = lgb.Dataset(X_tune_p,  label=y_tune,  categorical_feature=cat_cols, reference=lgb_train)

neg = int((y_train == 0).sum()); pos = int((y_train == 1).sum())
spw = neg / pos

base_params = dict(objective='binary', metric='auc', learning_rate=0.03, num_leaves=47,
                   min_child_samples=100, subsample=0.8, colsample_bytree=0.8, reg_lambda=1,
                   seed=RANDOM_STATE, verbosity=-1, n_jobs=-1)

results = {}
for tag, sw in [('no_scale_pos_weight', None), ('scale_pos_weight', spw)]:
    p = dict(base_params)
    if sw is not None:
        p['scale_pos_weight'] = sw
    cb = [lgb.early_stopping(stopping_rounds=100, verbose=False)]
    m = lgb.train(p, lgb_train, num_boost_round=2000, valid_sets=[lgb_tune], callbacks=cb)
    pred = m.predict(X_tune_p, num_iteration=m.best_iteration)
    tpr, thr = tpr_at_fpr(y_tune, pred, TARGET_FPR)
    auc = roc_auc_score(y_tune, pred)
    results[tag] = dict(model=m, tpr=tpr, thr=thr, auc=auc, best_iter=int(m.best_iteration))
    print("%s: best_iter=%d  AUC=%.4f  TPR@5%%FPR=%.4f  thr=%.5f"
          % (tag, m.best_iteration, auc, tpr, thr))

best_tag = max(results, key=lambda k: results[k]['tpr'])
model = results[best_tag]['model']
best_iter = results[best_tag]['best_iter']
tune_threshold = results[best_tag]['thr']
tune_tpr = results[best_tag]['tpr']
print("BEST (pilihan pada tune only): %s | threshold=%.5f  TPR@5%%FPR=%.4f"
      % (best_tag, tune_threshold, tune_tpr))
'''))

cells.append(md("""
**Pilihan berdasarkan tune set saja (bulan 2):** tanpa `scale_pos_weight` menang (best_iter=219, AUC=0.8844, TPR@5%FPR=0.5359, threshold=0.03098) kala `scale_pos_weight` (best_iter=268, AUC=0.8797, TPR@5%FPR=0.5225, threshold=0.70595). Jadi model akhir = LightGBM tanpa `scale_pos_weight`, dan ambang batas 0.03098 dipilih dari bulan 2 — **bulan 3 belum pernah digunakan** untuk memilih model atau ambang batas.
"""))

cells.append(md("""
## 6. Evaluasi pada month 3 (final validation)

Model dan ambang batas sudah dipilih pada tune set; bulan 3 diberikan skor sekali saja, tanpa tuning lagi.

(a) **Metrik resmi**: TPR @ FPR 5% menggunakan ROC curve milik bulan 3 itu sendiri.
(b) **Angka realistis**: ambang batas yang dipilih pada bulan 2 dipadankan pada bulan 3; laporkan FPR dan TPR nyata, plus confusion matrix. Selisih antara (a) dan (b) disebabkan (a) mencari ambang terbaik pada ROC bulan 3 (optimistik) sedangkan (b) menggunakan ambang dari bulan 2 tanpa sentuhan lagi — (b) adalah gambaran produksi yang jujur.

Sama sekali dilaporkan untuk baseline Logistic Regression pada bulan 3.
"""))

cells.append(code(r'''
# LightGBM pada month 3 (skor sekali, tidak pernah di-tune)
val3_score = model.predict(X_val3_p, num_iteration=best_iter)

# (a) Resmi: TPR@FPR5% menggunakan ROC milik bulan 3 sendiri
val3_tpr_own, val3_thr_own = tpr_at_fpr(y_val3, val3_score, TARGET_FPR)
val3_auc = roc_auc_score(y_val3, val3_score)

# (b) Realistis: ambang dari tune dipadankan pada bulan 3
val3_pred_at_tune_thr = (val3_score >= tune_threshold).astype(int)
tn_l, fp_l, fn_l, tp_l = confusion_matrix(y_val3, val3_pred_at_tune_thr).ravel()
val3_fpr_at_tune_thr = fp_l / (fp_l + tn_l)
val3_tpr_at_tune_thr = tp_l / (tp_l + fn_l)

print("=== LightGBM pada month 3 (final validation, tidak pernah di-tune) ===")
print("(a) Resmi  TPR@FPR5%% (ROC bulan 3): %.4f  (thr=%.5f, AUC=%.4f)" % (val3_tpr_own, val3_thr_own, val3_auc))
print("(b) Realistis (threshold dari tune=%.5f) pada month 3:" % tune_threshold)
print("      actual FPR=%.5f  TPR=%.4f" % (val3_fpr_at_tune_thr, val3_tpr_at_tune_thr))
print("      Confusion (tn, fp, fn, tp) = (%d, %d, %d, %d)" % (tn_l, fp_l, fn_l, tp_l))
print("      -> fraud ditangkap: %d, terlewat: %d, nasabah jujur salah flag: %d" % (tp_l, fn_l, fp_l))

# Baseline pada month 3
base_val3_tpr_own, base_val3_thr_own = tpr_at_fpr(y_val3, base_val3_score, TARGET_FPR)
base_pred_at_tune_thr = (base_val3_score >= base_tune_thr).astype(int)
tn_b, fp_b, fn_b, tp_b = confusion_matrix(y_val3, base_pred_at_tune_thr).ravel()
fpr_b_at = fp_b / (fp_b + tn_b)
tpr_b_at = tp_b / (tp_b + fn_b)

print("\n=== Baseline Logistic Regression pada month 3 ===")
print("(a) Resmi  TPR@FPR5%% (ROC bulan 3): %.4f  (AUC=%.4f)" % (base_val3_tpr_own, roc_auc_score(y_val3, base_val3_score)))
print("(b) Realistis (threshold dari tune=%.5f): FPR=%.5f  TPR=%.4f" % (base_tune_thr, fpr_b_at, tpr_b_at))
print("      Confusion (tn, fp, fn, tp) = (%d, %d, %d, %d)" % (tn_b, fp_b, fn_b, tp_b))
'''))

cells.append(md("""
**Artinya bagi bank (LightGBM, ambang dari bulan 2):** dari 1.392 fraud di bulan 3, model menangkap 959 dan melewatkan 433, sementara 12.851 nasabah jujur salah ditandai (beban verifikasi manual). Bandingkan baseline: menangkap 914, melewatkan 478, salah flag 11.746. LightGBM tangkap 45 fraud lebih banyak tetapi flag 1.105 nasabah jujur lebih banyak pada ambang yang sama cara dipilih.
"""))

cells.append(md("""
## 7. Confidence interval (bootstrap)

Bootstrap pada bulan 3 dengan 200 resampling (seed 42). Untuk tiap resampling hitung TPR@FPR 5% untuk LightGBM dan baseline, serta selisihnya, pada resampling yang sama. Interval 95% diturunkan dari persentil 2.5 dan 97.5.

Bulan 3 hanya mempunyai sekitar 1.392 fraud, oleh karena itu angka TPR masih cukup noisy. Apakah keunggulan LightGBM jelas lebih besar dari noise? Lihat interval selisih: jika batas bawah-nya lebih dari 0, keuntungan LightGBM nyata.
"""))

cells.append(code(r'''
def bootstrap_ci(y, score, base_score, n_boot=200, seed=42, target=0.05):
    rng = np.random.RandomState(seed)
    n = len(y)
    lgb_tprs, base_tprs, diffs = [], [], []
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        yb, sb, bb = y[idx], score[idx], base_score[idx]
        t_l, _ = tpr_at_fpr(yb, sb, target)
        t_b, _ = tpr_at_fpr(yb, bb, target)
        lgb_tprs.append(t_l); base_tprs.append(t_b); diffs.append(t_l - t_b)
    def ci(a):
        return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)), float(np.mean(a))
    return ci(lgb_tprs), ci(base_tprs), ci(diffs)

(lgb_lo, lgb_hi, lgb_mean), (base_lo, base_hi, base_mean), (d_lo, d_hi, d_mean) = bootstrap_ci(
    y_val3, val3_score, base_val3_score, n_boot=200, seed=RANDOM_STATE)

print("=== Bootstrap 95% CI (month 3, 200 resamples, seed 42) ===")
print("LightGBM  TPR@5%%FPR: mean=%.4f  95%% CI=[%.4f, %.4f]" % (lgb_mean, lgb_lo, lgb_hi))
print("Baseline  TPR@5%%FPR: mean=%.4f  95%% CI=[%.4f, %.4f]" % (base_mean, base_lo, base_hi))
print("Selisih (LightGBM - baseline): mean=%.4f  95%% CI=[%.4f, %.4f]" % (d_mean, d_lo, d_hi))
if d_lo > 0:
    print("Kesimpulan: keuntungan LightGBM jelas lebih besar dari noise (interval selisih > 0).")
elif d_hi < 0:
    print("Kesimpulan: baseline lebih baik secara nyata.")
else:
    print("Kesimpulan: selisih tidak jelas (interval selisih melilit 0).")
'''))

cells.append(md("""
**Hasil bootstrap:** LightGBM mean TPR@5%FPR = 0.5648 (95% CI [0.5391, 0.5911]); baseline mean = 0.5365 (95% CI [0.5136, 0.5621]). Selisih (LightGBM − baseline) mean = 0.0283 dengan 95% CI [0.0073, 0.0496]. Karena batas bawah interval selisih lebih dari 0, keuntungan LightGBM atas baseline **jelas lebih besar dari noise** — meski bulan 3 hanya punya ~1.392 fraud sehingga angka TPR itu sendiri masih berselisih cukup lebar.
"""))

cells.append(md("""
## 8. Feature importance (LightGBM, gain)

Tabel dan batang di atas menunjukkan fitur yang paling banyak meningkatkan gain model. Penting diingat: importance adalah asosiasi, **bukan** sebab-akibat.
"""))

cells.append(code(r'''
importance = (pd.DataFrame({'feature': feature_cols,
                            'gain': model.feature_importance(importance_type='gain')})
               .sort_values('gain', ascending=False))
print(importance.head(15).to_string(index=False))

plt.figure(figsize=(7, 5))
top = importance.head(10)
plt.barh(top['feature'][::-1], top['gain'][::-1])
plt.title('Top 10 fitur menurut gain (LightGBM)')
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=100)
plt.show()
'''))

cells.append(md("""
**Top fitur:** `housing_status` (gain 30.974), `device_os` (14.786), `credit_risk_score` (11.794), `name_email_similarity` (11.583), dan `current_address_months_count` (10.866) merupakan lima teratas. Ini menunjukkan pola asosiasi, bukan bukti sebab-akibat — misal pentingnya `housing_status` tidak berarti status hunian menyebabkan fraud.
"""))

cells.append(md("""
## 9. Fairness check (ringan)

Pada ambang batas yang disimpan (dipilih pada tune), hitung FPR dan TPR pada bulan 3 menurut kelompok `customer_age` (<30, 30-49, >=50), dengan ukuran tiap kelompok.

Catatan: `housing_status`, `income`, dan fitur terkait usia adalah fitur sensitif bagi sebuah bank — perbedaan antar kelompok perlu dipantau agar model tidak menimbulkan dampak yang tidak adil terhadap segi demografis tertentu.
"""))

cells.append(code(r'''
def age_group(age):
    if age < 30: return '<30'
    elif age < 50: return '30-49'
    else: return '>=50'

val3_copy = val3.copy()
val3_copy['age_group'] = val3_copy['customer_age'].apply(age_group)
val3_copy['score'] = val3_score
val3_copy['pred'] = (val3_copy['score'] >= tune_threshold).astype(int)
val3_copy['y'] = y_val3

print("=== Fairness: FPR/TPR pada month 3 menurut customer_age (threshold dari tune=%.5f) ===" % tune_threshold)
print("%-8s %8s %8s %8s %8s" % ("group", "n", "n_fraud", "FPR", "TPR"))
for g in ['<30', '30-49', '>=50']:
    sub = val3_copy[val3_copy['age_group'] == g]
    hon = sub[sub['y'] == 0]
    fra = sub[sub['y'] == 1]
    fpr = (hon['pred'] == 1).mean() if len(hon) else np.nan
    tpr = (fra['pred'] == 1).mean() if len(fra) else np.nan
    print("%-8s %8d %8d %8.4f %8.4f" % (g, len(sub), int(fra['y'].sum()), fpr, tpr))
'''))

cells.append(md("""
**Hasil fairness:** kelompok <30 (n=33.779, 108 fraud) punya FPR 0.0216 dan TPR 0.4444; kelompok 30-49 (n=88.169, 687 fraud) FPR 0.0771 TPR 0.6550; kelompok >=50 (n=28.988, 597 fraud) FPR 0.1895 TPR 0.7722. Semakin tua nasabah, semakin tinggi baik TPR-nya (lebih banyak fraud tertangkap) maupun FPR-nya (lebih banyak nasabah jujur salah flag). Perbedaan ini perlu dipantau karena usia adalah fitur sensitif; model tidak boleh memberikan dampak yang tidak adil terhadap kelompok usia tertentu.
"""))

cells.append(md("""
## 10. Simpan model

- `models/model.txt`: booster LightGBM.
- `models/threshold.json`: ambang batas (dipilih pada tune/bulan 2), daftar fitur dan urutannya, kolom kategorikal, best_iteration, aturan missing value, dan metrik bulan 3.
- Baseline disimpan sebagai `models/baseline.joblib` beserta preprocess-nya sebagai referensi.
"""))

cells.append(code(r'''
os.makedirs('models', exist_ok=True)
model.save_model('models/model.txt')

val3_pred_at_tune_thr_lgb = (val3_score >= tune_threshold).astype(int)
tn_l, fp_l, fn_l, tp_l = confusion_matrix(y_val3, val3_pred_at_tune_thr_lgb).ravel()
val3_fpr_at_tune_thr = fp_l / (fp_l + tn_l)
val3_tpr_at_tune_thr = tp_l / (tp_l + fn_l)

threshold_meta = {
    'threshold': float(tune_threshold),
    'target_fpr': TARGET_FPR,
    'feature_list': feature_cols,
    'cat_cols': cat_cols,
    'best_iteration': int(best_iter),
    'missing_value_rule': MISSING_RULE,
    'scale_pos_weight_used': best_tag == 'scale_pos_weight',
    'month3': {
        'rows': int(len(val3)),
        'fraud_rate': float(val3[TARGET].mean()),
        'auc': float(val3_auc),
        'tpr_at_5fpr_own_roc': float(val3_tpr_own),
        'threshold_own_roc': float(val3_thr_own),
        'tpr_at_saved_threshold': float(val3_tpr_at_tune_thr),
        'fpr_at_saved_threshold': float(val3_fpr_at_tune_thr),
        'confusion': [int(tn_l), int(fp_l), int(fn_l), int(tp_l)],
    },
    'baseline': {
        'auc': float(roc_auc_score(y_val3, base_val3_score)),
        'tpr_at_5fpr_own_roc': float(base_val3_tpr_own),
        'tpr_at_saved_threshold': float(tpr_b_at),
        'fpr_at_saved_threshold': float(fpr_b_at),
        'confusion': [int(tn_b), int(fp_b), int(fn_b), int(tp_b)],
    },
}
with open('models/threshold.json', 'w') as f:
    json.dump(threshold_meta, f, indent=2)

joblib.dump(base, 'models/baseline.joblib')
joblib.dump(preprocess_baseline, 'models/baseline_preprocess.joblib')
print("Disimpan: models/model.txt, models/threshold.json, models/baseline.joblib")
'''))

cells.append(md("""
## 11. Reload-and-verify

Preprocessing dipindahkan ke `features.py` dan diimpor baik dari notebook maupun dari sel reload ini. Reload memuat `models/model.txt` dan `models/threshold.json`, men-scoring ulang bulan 3 dari data mentah melalui `features.py`, lalu assert:
- `np.allclose(reloaded_scores, original_scores)`
- reloaded TPR@5%FPR == nilai yang dilaporkan
- FPR pada saved threshold di bulan 3 == nilai yang tercetak di notebook
- `month` dan `fraud_bool` tidak ada dalam daftar fitur

Assert lama yang membandingkan threshold dengan dirinya sendiri telah dihapus.
"""))

cells.append(code(r'''
import json

booster = lgb.Booster(model_file='models/model.txt')
meta = json.load(open('models/threshold.json'))
feature_list = meta['feature_list']
threshold = meta['threshold']
best_iter_meta = meta['best_iteration']

# Re-score bulan 3 dari data mentah via features.py (preprocessing inference yang sama)
X_val3_reload = transform_features(val3, feature_list, meta['missing_value_rule'])
reloaded_score = booster.predict(X_val3_reload, num_iteration=best_iter_meta)

# Skor asli dari eksekusi ini
original_score = val3_score

assert np.allclose(reloaded_score, original_score, atol=1e-6), "reloaded scores differ from original!"

re_tpr, _ = tpr_at_fpr(y_val3, reloaded_score, TARGET_FPR)
assert abs(re_tpr - meta['month3']['tpr_at_5fpr_own_roc']) < 1e-6, "reload TPR@5%%FPR mismatch!"

re_pred = (reloaded_score >= threshold).astype(int)
rt_n, rt_fp, rt_fn, rt_tp = confusion_matrix(y_val3, re_pred).ravel()
re_fpr = rt_fp / (rt_fp + rt_n)
assert abs(re_fpr - meta['month3']['fpr_at_saved_threshold']) < 1e-9, "reload FPR at saved threshold mismatch!"

assert 'month' not in feature_list and 'fraud_bool' not in feature_list, "leakage: month/fraud_bool in features!"

print("RELOAD VERIFY PASSED")
print("  reloaded AUC            : %.4f" % roc_auc_score(y_val3, reloaded_score))
print("  reloaded TPR@5%%FPR     : %.4f  (reported %.4f)" % (re_tpr, meta['month3']['tpr_at_5fpr_own_roc']))
print("  saved threshold         : %.5f" % threshold)
print("  FPR at saved threshold  : %.5f  (printed %.5f)" % (re_fpr, meta['month3']['fpr_at_saved_threshold']))
'''))

cells.append(md("""
## Ringkasan

Seluruh angka di bawah dicetak langsung dari variabel notebook, sehingga tidak bisa menyimpang dari output eksekusi.
"""))

cells.append(code(r'''
print("\n" + "="*62)
print("RINGKASAN AKHIR (bulan 3 = final validation)")
print("="*62)
print("%-20s %10s %12s %18s %10s" % ("model", "AUC", "TPR@5%FPR", "95% CI", "threshold"))
print("%-20s %10.4f %12.4f [%6.4f, %6.4f] %10.5f" % (
    "LightGBM", val3_auc, val3_tpr_own, lgb_lo, lgb_hi, tune_threshold))
print("%-20s %10.4f %12.4f [%6.4f, %6.4f] %10.5f" % (
    "LogisticRegression", roc_auc_score(y_val3, base_val3_score), base_val3_tpr_own, base_lo, base_hi, base_tune_thr))
print("\nThreshold (dipilih pada tune = bulan 2): %.5f" % tune_threshold)
print("FPR nyata pada bulan 3 saat threshold dipakai: %.5f (LightGBM), %.5f (baseline)" % (
    val3_fpr_at_tune_thr, fpr_b_at))
print("Selisih TPR (LightGBM - baseline) 95%% CI: [%6.4f, %6.4f]" % (d_lo, d_hi))
'''))

nb = nbf.v4.new_notebook()
nb['cells'] = cells
nb.metadata['kernelspec'] = {'name': 'venv_pa', 'display_name': 'PA venv', 'language': 'python'}
nb.metadata['language_info'] = {'name': 'python'}
nbf.write(nb, 'notebook.ipynb')
print("notebook.ipynb written with", len(cells), "cells")
