"""Data validation, canonical hashing, and authoritative snapshot merging."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd


REQUIRED_BAR_FIELDS = ("date", "open", "high", "low", "close", "volume")


@dataclass
class ValidationResult:
    valid: bool
    reason: str
    data_sha256: str | None
    df: pd.DataFrame | None = None
    issues: list[str] | None = None


def compute_canonical_bars_sha256(bars: list[dict[str, Any]]) -> str | None:
    """Compute SHA-256 of canonical raw bars JSON sorted stably by date.

    Uses exact reference serialization:
    json.dumps(bars, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)
    Returns None if serialization fails (e.g., NaN/Inf present).
    """
    try:
        sorted_bars = sorted(
            bars,
            key=lambda b: str(b.get("date", "")) if isinstance(b, dict) else "",
        )
        canonical = json.dumps(
            sorted_bars,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    except (TypeError, ValueError):
        return None


def _is_valid_iso_date(value: Any) -> bool:
    if not isinstance(value, str) or len(value) != 10:
        return False
    try:
        datetime.strptime(value, "%Y-%m-%d")
        return True
    except ValueError:
        return False


def _is_finite_number(value: Any) -> bool:
    if isinstance(value, bool) or value is None:
        return False
    if not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def _is_nonnegative_int(value: Any) -> bool:
    if isinstance(value, bool) or value is None:
        return False
    if isinstance(value, int):
        return value >= 0
    if isinstance(value, float):
        return math.isfinite(value) and value >= 0 and value.is_integer()
    return False


def validate_bars(bars: list[dict[str, Any]]) -> ValidationResult:
    """Validate raw bar dicts against Section 4 OHLCV rules without mutating raw input."""
    data_sha256 = compute_canonical_bars_sha256(bars)
    if data_sha256 is None:
        return ValidationResult(
            valid=False,
            reason="Canonical JSON serialization failed (NaN/Inf or invalid types)",
            data_sha256=None,
            issues=["canonical_serialization_failed"],
        )

    if not isinstance(bars, list) or len(bars) == 0:
        return ValidationResult(
            valid=False,
            reason="Bars list is empty or not a list",
            data_sha256=data_sha256,
            issues=["empty_bars"],
        )

    issues: list[str] = []
    seen_dates: set[str] = set()
    prev_date: str | None = None

    for idx, bar in enumerate(bars):
        if not isinstance(bar, dict):
            issues.append(f"row_{idx}: not a dict")
            continue

        missing = [k for k in REQUIRED_BAR_FIELDS if k not in bar]
        if missing:
            issues.append(f"row_{idx}: missing fields {missing}")
            continue

        d = bar["date"]
        if not _is_valid_iso_date(d):
            issues.append(f"row_{idx}: invalid ISO date {d!r}")
            continue

        if d in seen_dates:
            issues.append(f"row_{idx}: duplicate date {d}")
        seen_dates.add(d)

        if prev_date is not None and d < prev_date:
            issues.append(f"row_{idx}: non-chronological date {d} < {prev_date}")
        prev_date = d

        o, h, l, c, v = bar["open"], bar["high"], bar["low"], bar["close"], bar["volume"]
        if not all(_is_finite_number(x) for x in (o, h, l, c)):
            issues.append(f"row_{idx} ({d}): non-finite or non-numeric OHLC")
            continue

        o_f, h_f, l_f, c_f = float(o), float(h), float(l), float(c)
        if min(o_f, h_f, l_f, c_f) <= 0:
            issues.append(f"row_{idx} ({d}): non-positive OHLC price")

        if h_f < max(o_f, c_f) or h_f < l_f:
            issues.append(f"row_{idx} ({d}): high={h_f} inconsistent with O/L/C")
        if l_f > min(o_f, c_f) or l_f > h_f:
            issues.append(f"row_{idx} ({d}): low={l_f} inconsistent with O/H/C")

        if not _is_nonnegative_int(v):
            issues.append(f"row_{idx} ({d}): invalid volume {v!r}")

    if issues:
        return ValidationResult(
            valid=False,
            reason="; ".join(issues[:5]),
            data_sha256=data_sha256,
            issues=issues,
        )

    df = pd.DataFrame(bars, columns=list(REQUIRED_BAR_FIELDS))
    for col in ("open", "high", "low", "close"):
        df[col] = df[col].astype(float)
    df["volume"] = df["volume"].astype("int64")
    df = df.sort_values("date", kind="mergesort").reset_index(drop=True)

    return ValidationResult(
        valid=True,
        reason="OK",
        data_sha256=data_sha256,
        df=df,
        issues=[],
    )


def merge_authoritative_snapshot(
    historical_bars: list[dict[str, Any]],
    snapshot_bars: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Merge an authoritative API snapshot onto earlier valid history.

    The new snapshot is authoritative for all dates in its covered [min_date, max_date]
    window (so repaired bars overwrite earlier values, and removed dates inside the
    window are not resurrected). Earlier history strictly before min_date is preserved.
    """
    if not snapshot_bars:
        return list(historical_bars)

    snap_dates = [str(b["date"]) for b in snapshot_bars if isinstance(b, dict) and "date" in b]
    if not snap_dates:
        return list(historical_bars)

    snap_min_date = min(snap_dates)
    preserved_prior = [
        b
        for b in historical_bars
        if isinstance(b, dict) and str(b.get("date", "")) < snap_min_date
    ]
    merged = preserved_prior + list(snapshot_bars)
    return sorted(merged, key=lambda b: str(b.get("date", "")))
