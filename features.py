"""Preprocessing pipeline for Kasus A (BAF bank account opening fraud detection).

All preprocessing is fit on the training split only and reused at inference time.
Nothing is fit on the tune or final-validation splits.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

RANDOM_STATE = 42
TARGET_FPR = 0.05

TARGET = 'fraud_bool'
MONTH = 'month'

# Columns where a negative value means "missing".
MISSING_COLS = [
    'prev_address_months_count',
    'current_address_months_count',
    'bank_months_count',
    'session_length_in_minutes',
    'device_distinct_emails_8w',
    'intended_balcon_amount',
]

# Categorical columns handled natively by LightGBM.
CATS = ['payment_type', 'employment_status', 'housing_status', 'source', 'device_os']


def infer_missing_rule(d, cols, threshold=0.005):
    """Decide, per column, whether missing is encoded as == -1 or as < 0.

    Decision rule: if a column has a non-trivial share of negative values that
    are not exactly -1, treat "< 0" as missing for that column; otherwise keep
    "== -1". Returns a dict {col: 'eq_minus1' | 'lt_zero'} and prints evidence.
    """
    rule = {}
    for c in cols:
        s = d[c]
        share_eq_m1 = float((s == -1).mean())
        share_lt0_not_m1 = float(((s < 0) & (s != -1)).mean())
        use_lt0 = (share_lt0_not_m1 > threshold) and (share_lt0_not_m1 > share_eq_m1)
        rule[c] = 'lt_zero' if use_lt0 else 'eq_minus1'
        print("  %-35s ==-1: %.5f   <0&!=-1: %.5f   -> %s"
              % (c, share_eq_m1, share_lt0_not_m1, rule[c]))
    return rule


def add_missing_indicators(d, rule):
    """Convert missing values to NaN and add a binary <col>_missing indicator."""
    d = d.copy()
    for c, r in rule.items():
        d[c] = d[c].astype('float64')  # avoid int64 <- NaN assignment warning
        if r == 'lt_zero':
            missing = d[c] < 0
            d.loc[:, c] = d[c].where(~(d[c] < 0), np.nan)
        else:  # 'eq_minus1'
            missing = d[c] == -1
            d.loc[:, c] = d[c].replace(-1, np.nan)
        d.loc[:, c + '_missing'] = missing.astype('uint8')
    return d


def cast_and_downcast(d):
    """Cast categoricals to 'category' and downcast numerics to save RAM."""
    d = d.copy()
    for c in CATS:
        if c in d.columns:
            d[c] = d[c].astype('category')
    for c in d.columns:
        if c in CATS or c.endswith('_missing') or c in (TARGET, MONTH):
            continue
        if d[c].dtype == np.float64:
            d[c] = d[c].astype('float32')
        elif d[c].dtype == np.int64:
            d[c] = d[c].astype('int32')
    return d


def transform_features(d, feature_cols, rule):
    """Apply the full preprocessing (fit-free) and return ordered feature frame."""
    d = add_missing_indicators(d, rule)
    d = cast_and_downcast(d)
    cols = [c for c in feature_cols if c in d.columns]
    return d[cols]


def fit_feature_cols(train_df, rule):
    """Derive the feature list (excluding target/month/constants) from train only."""
    d = cast_and_downcast(add_missing_indicators(train_df, rule))
    feature_cols = [c for c in d.columns if c not in (TARGET, MONTH)]
    constant = [c for c in feature_cols if d[c].nunique(dropna=False) <= 1]
    feature_cols = [c for c in feature_cols if c not in constant]
    return feature_cols, constant


class RawToModelTransformer(BaseEstimator, TransformerMixin):
    """Stateless (fit-free) transform used by the exported model pipeline.

    Given a DataFrame of the 29 raw features, it:
      1. converts negative encodings to NaN using the train-fitted missing rule
         and adds a binary <col>_missing indicator per column (same logic as
         add_missing_indicators / infer_missing_rule in this module),
      2. casts categorical columns to 'category',
      3. orders the columns exactly as the model was trained on.

    Nothing here is fit on tune- or month-3 data; the rule and column order
    come from training only. The API imports this class from features.py so
    training and inference share identical preprocessing.
    """

    def __init__(self, rule=None, feature_cols=None):
        self.rule = rule
        self.feature_cols = feature_cols

    def fit(self, X, y=None):
        # Fit-free: the rule and column order are supplied from training.
        return self

    def transform(self, X):
        X = add_missing_indicators(X, self.rule)
        X = cast_and_downcast(X)
        cols = list(self.feature_cols) if self.feature_cols is not None else list(X.columns)
        cols = [c for c in cols if c in X.columns]
        return X[cols]
