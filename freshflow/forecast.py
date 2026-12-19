"""Leakage-aware day-ahead features and quantile models."""
from __future__ import annotations
import math
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

FEATURES = ["dow_sin", "dow_cos", "city_id", "first_category_id", "profile_median",
            "profile_clean_days", "lag1", "lag2", "lag7", "lag14", "mean7", "mean14",
            "std7", "stockout_lag1", "stockout_mean7", "discount_lag1",
            "temp_lag1", "rain_lag1"]

def make_features(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    """All measured covariates shifted to yesterday; only calendar known on target day."""
    groups = df.groupby("series", sort=False)
    lagged = groups[target_col].shift(1)
    source = df[["date", "city_id", "first_category_id", "profile_median", "profile_clean_days"]].copy()
    dow = df.date.dt.dayofweek
    source["dow_sin"] = np.sin(dow * 2 * np.pi / 7)
    source["dow_cos"] = np.cos(dow * 2 * np.pi / 7)
    for lag in [1, 2, 7, 14]:
        source[f"lag{lag}"] = groups[target_col].shift(lag)
    for width in [7, 14]:
        source[f"mean{width}"] = lagged.groupby(df.series, sort=False).transform(lambda x: x.rolling(width, min_periods=width).mean())
    source["std7"] = lagged.groupby(df.series, sort=False).transform(lambda x: x.rolling(7, min_periods=7).std())
    source["stockout_lag1"] = groups.stockout_hours.shift(1)
    source["stockout_mean7"] = source.stockout_lag1.groupby(df.series, sort=False).transform(lambda x: x.rolling(7, min_periods=7).mean())
    for col, alias in [("discount", "discount_lag1"), ("avg_temperature", "temp_lag1"), ("precpt", "rain_lag1")]:
        source[alias] = groups[col].shift(1)
    return source[FEATURES]

def fit_quantile(x, y, q, seed=42):
    model = HistGradientBoostingRegressor(loss="quantile", quantile=q,
        max_iter=100, max_leaf_nodes=31, min_samples_leaf=35,
        learning_rate=.08, l2_regularization=.4, early_stopping=False, random_state=seed)
    return model.fit(x, y)

def ordered_quantiles(models, features):
    return np.sort(np.column_stack([np.maximum(model.predict(features), 0) for model in models]), axis=1)

def conformal_margin(y, lower, upper, alpha=.2):
    scores = np.maximum.reduce([lower-y, y-upper, np.zeros(len(y))])
    if not len(scores):
        raise ValueError("Calibration requires at least one observation")
    order = min(len(scores), math.ceil((len(scores)+1)*(1-alpha)))
    return float(np.sort(scores)[order-1])

def point_metrics(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    denom = float(np.abs(y).sum())
    return {"n": len(y), "mae": float(np.mean(np.abs(y-pred))),
            "wape": float(np.abs(y-pred).sum()/denom) if denom else None,
            "bias": float((pred-y).sum()/denom) if denom else None}

def pinball(y, pred, q):
    err = np.asarray(y) - np.asarray(pred)
    return float(np.mean(np.maximum(q*err, (q-1)*err)))
