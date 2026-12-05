#!/usr/bin/env python3
"""Extract and validate NVDA OHLCV rows from all_stocks_5yr.csv into data/nvda.csv."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = ["date", "open", "high", "low", "close", "volume"]


def validate_ohlcv_df(df: pd.DataFrame) -> None:
    """Enforce Section 4 OHLCV schema and invariants."""
    if list(df.columns) != REQUIRED_COLUMNS:
        raise ValueError(f"Expected columns {REQUIRED_COLUMNS}, got {list(df.columns)}")
    if df.empty:
        raise ValueError("Dataset is empty")

    # Date uniqueness and chronological order
    parsed_dates = pd.to_datetime(df["date"], format="%Y-%m-%d", errors="raise")
    if parsed_dates.duplicated().any():
        raise ValueError("Duplicate dates found")
    if not parsed_dates.is_monotonic_increasing:
        raise ValueError("Dates are not strictly ascending")

    # Numeric finite and positive prices
    for col in ["open", "high", "low", "close"]:
        vals = df[col].astype(float)
        if not np.isfinite(vals).all():
            raise ValueError(f"Non-finite values in {col}")
        if (vals <= 0).any():
            raise ValueError(f"Non-positive values in {col}")

    # OHLC consistency
    max_oc = np.maximum(df["open"], df["close"])
    min_oc = np.minimum(df["open"], df["close"])
    if (df["high"] < max_oc).any():
        raise ValueError("Found row(s) where high < max(open, close)")
    if (df["low"] > min_oc).any():
        raise ValueError("Found row(s) where low > min(open, close)")

    # Volume nonnegative integer
    if (df["volume"] < 0).any():
        raise ValueError("Negative volume found")
    if not np.issubdtype(df["volume"].dtype, np.integer):
        raise ValueError("Volume column must be integer dtype")


def prepare_nvda_csv(
    source_path: Path,
    output_path: Path,
    max_date: str | None = None,
) -> dict:
    """Extract NVDA rows, validate, write CSV, and return metadata."""
    df = pd.read_csv(source_path)
    if "Name" in df.columns:
        df = df[df["Name"] == "NVDA"].drop(columns=["Name"])

    df = df[REQUIRED_COLUMNS].copy()
    df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d").dt.strftime("%Y-%m-%d")
    df = df.sort_values("date", kind="mergesort").reset_index(drop=True)

    if max_date is not None:
        df = df[df["date"] <= max_date].reset_index(drop=True)

    for col in ["open", "high", "low", "close"]:
        df[col] = df[col].astype(float)
    df["volume"] = df["volume"].astype("int64")

    validate_ohlcv_df(df)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    sha256 = hashlib.sha256(output_path.read_bytes()).hexdigest()
    return {
        "output_path": str(output_path),
        "rows": int(len(df)),
        "min_date": str(df["date"].iloc[0]),
        "max_date": str(df["date"].iloc[-1]),
        "sha256": sha256,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare validated NVDA CSV.")
    parser.add_argument("--source", type=Path, default=Path("data/all_stocks_5yr.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/nvda.csv"))
    parser.add_argument("--max-date", type=str, default=None)
    args = parser.parse_args()

    meta = prepare_nvda_csv(args.source, args.output, max_date=args.max_date)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
