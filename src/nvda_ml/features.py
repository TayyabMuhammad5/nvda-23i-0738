"""Strictly causal feature engineering and label construction."""

from __future__ import annotations

import numpy as np
import pandas as pd


FEATURE_COLUMNS = [
    "ret_1d",
    "ret_2d",
    "ret_5d",
    "ret_10d",
    "ret_20d",
    "vol_5d",
    "vol_10d",
    "vol_20d",
    "intraday_range",
    "close_open_ret",
    "sma_10_ratio",
    "sma_20_ratio",
    "volume_z_20d",
]


def compute_causal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal features using only information available through row t.

    Assumes df is sorted ascending by date and validated.
    """
    out = pd.DataFrame({"date": df["date"].values}, index=df.index)
    close = df["close"].astype(float)
    open_ = df["open"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    volume = df["volume"].astype(float)

    # Lagged returns (strictly backward-looking)
    out["ret_1d"] = close.pct_change(1)
    out["ret_2d"] = close.pct_change(2)
    out["ret_5d"] = close.pct_change(5)
    out["ret_10d"] = close.pct_change(10)
    out["ret_20d"] = close.pct_change(20)

    # Rolling return volatility (backward-looking)
    out["vol_5d"] = out["ret_1d"].rolling(window=5, min_periods=5).std(ddof=0)
    out["vol_10d"] = out["ret_1d"].rolling(window=10, min_periods=10).std(ddof=0)
    out["vol_20d"] = out["ret_1d"].rolling(window=20, min_periods=20).std(ddof=0)

    # Intraday structure
    out["intraday_range"] = (high - low) / close
    out["close_open_ret"] = (close - open_) / open_

    # Moving-average ratios
    sma_10 = close.rolling(window=10, min_periods=10).mean()
    sma_20 = close.rolling(window=20, min_periods=20).mean()
    out["sma_10_ratio"] = (close / sma_10) - 1.0
    out["sma_20_ratio"] = (close / sma_20) - 1.0

    # Volume z-score over 20-day trailing window (log1p stabilizes zero/skewed volume)
    log_vol = np.log1p(volume)
    vol_mean = log_vol.rolling(window=20, min_periods=20).mean()
    vol_std = log_vol.rolling(window=20, min_periods=20).std(ddof=0).replace(0.0, np.nan)
    out["volume_z_20d"] = ((log_vol - vol_mean) / vol_std).fillna(0.0)

    return out


def build_labeled_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Build causal feature matrix X, binary target y, and corresponding dates.

    Target at row t is 1 iff close[t+1] > close[t], else 0 (ties are 0).
    The final row has no next-session close and is strictly excluded.
    """
    features = compute_causal_features(df)
    next_close = df["close"].shift(-1)
    target = (next_close > df["close"]).astype(float)
    # Explicitly mask final row where next_close is NaN
    target.iloc[-1] = np.nan

    valid_mask = features[FEATURE_COLUMNS].notna().all(axis=1) & target.notna()
    X = features.loc[valid_mask, FEATURE_COLUMNS].reset_index(drop=True)
    y = target.loc[valid_mask].astype(int).reset_index(drop=True)
    dates = df.loc[valid_mask, "date"].reset_index(drop=True)
    return X, y, dates


def extract_latest_feature_row(df: pd.DataFrame) -> tuple[pd.DataFrame | None, str | None]:
    """Extract the causal feature row for the latest completed session (as_of)."""
    if len(df) < 21:
        return None, "Need at least 21 valid bars for 20-day causal rolling features"
    features = compute_causal_features(df)
    latest = features.iloc[[-1]][FEATURE_COLUMNS]
    if latest.isna().any(axis=None):
        return None, "Latest feature row contains NaN values"
    return latest, None
