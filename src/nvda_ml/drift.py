"""Data and prediction-performance drift detection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from nvda_ml.config import FROZEN_POLICY, FrozenPolicy
from nvda_ml.features import compute_causal_features


DRIFT_MONITORED_FEATURES = ["ret_1d", "vol_10d", "intraday_range", "volume_z_20d"]


@dataclass
class DriftReport:
    drift_detected: bool
    severe_drift: bool
    max_psi: float
    feature_psis: dict[str, float]
    matured_accuracy: float | None
    matured_brier: float | None
    matured_count: int
    reason: str

    def to_details(self, policy: FrozenPolicy = FROZEN_POLICY) -> dict[str, Any]:
        return {
            "max_psi": round(self.max_psi, 6),
            "psi_threshold": policy.drift_psi_threshold,
            "severe_psi_threshold": policy.severe_psi_abstention_threshold,
            "window": policy.drift_window,
            "feature_psis": {k: round(v, 6) for k, v in self.feature_psis.items()},
            "matured_accuracy": (
                round(self.matured_accuracy, 6) if self.matured_accuracy is not None else None
            ),
            "matured_brier": (
                round(self.matured_brier, 6) if self.matured_brier is not None else None
            ),
            "matured_count": self.matured_count,
            "acc_min_threshold": policy.drift_acc_min,
            "severe_drift": self.severe_drift,
            "reason": self.reason,
        }


def compute_psi(baseline: np.ndarray, recent: np.ndarray, bins: int = 5) -> float:
    """Compute Population Stability Index between baseline and recent 1D arrays."""
    baseline = baseline[np.isfinite(baseline)]
    recent = recent[np.isfinite(recent)]
    if len(baseline) < 10 or len(recent) < 5:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(baseline, quantiles))
    if len(edges) < 3:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf

    base_counts, _ = np.histogram(baseline, bins=edges)
    rec_counts, _ = np.histogram(recent, bins=edges)

    # Use 0.5 pseudocount (Jeffreys smoothing) to avoid log(0) blow-up on small windows
    n_bins = len(base_counts)
    base_pct = (base_counts + 0.5) / (len(baseline) + 0.5 * n_bins)
    rec_pct = (rec_counts + 0.5) / (len(recent) + 0.5 * n_bins)

    psi = float(np.sum((rec_pct - base_pct) * np.log(rec_pct / base_pct)))
    return max(0.0, psi)


def evaluate_drift(
    df: pd.DataFrame,
    matured_outcomes: list[dict[str, Any]] | None = None,
    policy: FrozenPolicy = FROZEN_POLICY,
) -> DriftReport:
    """Evaluate feature distribution PSI and matured prediction performance."""
    features = compute_causal_features(df).dropna().reset_index(drop=True)
    window = policy.drift_window

    feature_psis: dict[str, float] = {}
    max_psi = 0.0
    if len(features) >= policy.drift_min_baseline_rows + window:
        baseline_df = features.iloc[:-window]
        recent_df = features.iloc[-window:]
        for col in DRIFT_MONITORED_FEATURES:
            psi = compute_psi(baseline_df[col].to_numpy(), recent_df[col].to_numpy())
            feature_psis[col] = psi
            if psi > max_psi:
                max_psi = psi

    matured_count = 0
    matured_acc: float | None = None
    matured_brier: float | None = None
    if matured_outcomes:
        recent_outcomes = matured_outcomes[-window:]
        matured_count = len(recent_outcomes)
        if matured_count > 0:
            correct = [
                1.0 if o["predicted_direction"] == o["actual_direction"] else 0.0
                for o in recent_outcomes
            ]
            briers = [
                (float(o["probability_up"]) - float(o["actual_label"])) ** 2
                for o in recent_outcomes
            ]
            matured_acc = float(np.mean(correct))
            matured_brier = float(np.mean(briers))

    psi_triggered = max_psi >= policy.drift_psi_threshold
    perf_triggered = (
        matured_count >= policy.drift_min_matured_labels
        and matured_acc is not None
        and matured_acc < policy.drift_acc_min
    )
    drift_detected = psi_triggered or perf_triggered
    severe_drift = max_psi >= policy.severe_psi_abstention_threshold

    reasons = []
    if psi_triggered:
        reasons.append(f"PSI={max_psi:.3f}>={policy.drift_psi_threshold:.3f}")
    if perf_triggered:
        reasons.append(f"matured_acc={matured_acc:.3f}<{policy.drift_acc_min:.3f}")
    if not reasons:
        reasons.append("within_thresholds")

    return DriftReport(
        drift_detected=drift_detected,
        severe_drift=severe_drift,
        max_psi=max_psi,
        feature_psis=feature_psis,
        matured_accuracy=matured_acc,
        matured_brier=matured_brier,
        matured_count=matured_count,
        reason="; ".join(reasons),
    )
