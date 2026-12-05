"""Executable pytest suite for data quality, leakage, contract, duplicates, and promotion/fallback."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from nvda_ml.agent import OperationalAgent
from nvda_ml.api import create_app
from nvda_ml.config import Settings
from nvda_ml.features import FEATURE_COLUMNS, build_labeled_dataset, compute_causal_features
from nvda_ml.training import (
    evaluate_promotion_gate,
    rollback_to_previous_model,
    train_and_maybe_promote,
)
from nvda_ml.validation import (
    compute_canonical_bars_sha256,
    merge_authoritative_snapshot,
    validate_bars,
)


def _make_synthetic_bars(n: int = 320, start_price: float = 100.0) -> list[dict]:
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2022-01-03", periods=n).strftime("%Y-%m-%d").tolist()
    bars = []
    price = start_price
    for d in dates:
        ret = float(rng.normal(0.001, 0.02))
        open_p = round(price, 4)
        close_p = round(max(1.0, price * (1.0 + ret)), 4)
        high_p = round(max(open_p, close_p) * (1.0 + abs(float(rng.normal(0.0, 0.01)))), 4)
        low_p = round(min(open_p, close_p) * (1.0 - abs(float(rng.normal(0.0, 0.01)))), 4)
        vol = int(rng.integers(1_000_000, 50_000_000))
        bars.append(
            {
                "date": d,
                "open": open_p,
                "high": high_p,
                "low": low_p,
                "close": close_p,
                "volume": vol,
            }
        )
        price = close_p
    return bars


def test_data_quality_validation_and_canonical_hash() -> None:
    bars = _make_synthetic_bars(10)
    res = validate_bars(bars)
    assert res.valid is True
    assert res.df is not None
    expected_hash = hashlib.sha256(
        json.dumps(bars, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    ).hexdigest()
    assert res.data_sha256 == expected_hash

    # Negative volume
    bad_vol = [dict(b) for b in bars]
    bad_vol[3]["volume"] = -10
    assert validate_bars(bad_vol).valid is False

    # High < close
    bad_ohlc = [dict(b) for b in bars]
    bad_ohlc[2]["high"] = bad_ohlc[2]["close"] - 1.0
    assert validate_bars(bad_ohlc).valid is False

    # Duplicate date
    dup_date = [dict(b) for b in bars]
    dup_date[4]["date"] = dup_date[3]["date"]
    assert validate_bars(dup_date).valid is False

    # NaN fails canonical serialization -> data_sha256 is None
    nan_bar = [dict(b) for b in bars]
    nan_bar[0]["close"] = float("nan")
    nan_res = validate_bars(nan_bar)
    assert nan_res.valid is False
    assert nan_res.data_sha256 is None


def test_no_date_or_label_leakage() -> None:
    bars = _make_synthetic_bars(60)
    # Force a tie on index 30->31 to verify tie is encoded as 0 (DOWN)
    bars[31]["close"] = bars[30]["close"]
    val = validate_bars(bars)
    assert val.df is not None

    X, y, dates = build_labeled_dataset(val.df)
    # Final row must NEVER be in labeled dataset
    assert bars[-1]["date"] not in set(dates.tolist())
    assert len(X) == len(y) == len(dates)

    # Verify tie is DOWN (0)
    tie_idx = dates[dates == bars[30]["date"]].index[0]
    assert y.iloc[tie_idx] == 0

    # Verify causal features at t are invariant to future mutations at t+1..end
    feats_orig = compute_causal_features(val.df)
    mutated_df = val.df.copy()
    mutated_df.loc[40:, "close"] = mutated_df.loc[40:, "close"] * 3.5
    mutated_df.loc[40:, "high"] = mutated_df.loc[40:, "high"] * 3.5
    feats_mut = compute_causal_features(mutated_df)
    pd.testing.assert_frame_equal(
        feats_orig.iloc[:40][FEATURE_COLUMNS],
        feats_mut.iloc[:40][FEATURE_COLUMNS],
    )


def test_snapshot_repair_and_duplicate_handling() -> None:
    bars = _make_synthetic_bars(15)
    history = bars[:10]
    # Next snapshot covers dates 5..12 and repairs date 8's close
    repaired_snapshot = [dict(b) for b in bars[5:13]]
    repaired_snapshot[3]["close"] = repaired_snapshot[3]["open"]  # repair date index 8

    merged = merge_authoritative_snapshot(history, repaired_snapshot)
    assert len(merged) == 13
    dates = [b["date"] for b in merged]
    assert len(dates) == len(set(dates))
    assert merged[8]["close"] == repaired_snapshot[3]["close"]


def test_promotion_rejection_and_rollback(tmp_path: Path) -> None:
    bars = _make_synthetic_bars(320)
    val = validate_bars(bars)
    assert val.df is not None and val.data_sha256 is not None

    model_dir = tmp_path / "models"
    mlruns_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"

    # Bootstrap v1
    out1 = train_and_maybe_promote(
        df=val.df,
        data_sha256=val.data_sha256,
        model_dir=model_dir,
        mlflow_tracking_uri=mlruns_uri,
        force_promote_if_no_incumbent=True,
    )
    assert out1.success and out1.promoted and out1.model_version == "nvda-v1"

    # Bootstrap v2 (also promoted)
    out2 = train_and_maybe_promote(
        df=val.df,
        data_sha256=val.data_sha256,
        model_dir=model_dir,
        mlflow_tracking_uri=mlruns_uri,
        force_promote_if_no_incumbent=True,
    )
    assert out2.success and out2.promoted and out2.model_version == "nvda-v2"

    # Quality gate rejects poor candidate
    passed, details = evaluate_promotion_gate(
        candidate_metrics={"n_eval_samples": 100, "brier_score": 0.40, "balanced_accuracy": 0.42},
        incumbent_metrics={"brier_score": 0.25},
    )
    assert passed is False
    assert details["checks"]["max_brier_score"] is False
    assert details["checks"]["min_balanced_accuracy"] is False

    # Rollback restores nvda-v1
    restored = rollback_to_previous_model(model_dir)
    assert restored is not None
    assert restored["model_version"] == "nvda-v1"


def test_prediction_contract_and_api_endpoints(tmp_path: Path) -> None:
    bars = _make_synthetic_bars(320)
    val = validate_bars(bars)
    assert val.df is not None and val.data_sha256 is not None

    model_dir = tmp_path / "models"
    evidence_dir = tmp_path / "evidence"
    mlruns_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"

    cfg = Settings(
        ROLL_NO="23i-0738",
        DATA_MODE="offline",
        EVIDENCE_PATH=evidence_dir,
        MODEL_DIR=model_dir,
        MLFLOW_TRACKING_URI=mlruns_uri,
    )
    app = create_app(cfg)
    client = TestClient(app)

    assert client.get("/health").json() == {"status": "ok", "roll_no": "23i-0738"}
    assert client.get("/ready").status_code == 503
    assert client.get("/prediction/latest").status_code == 404

    # Train and reload model
    train_and_maybe_promote(
        df=val.df,
        data_sha256=val.data_sha256,
        model_dir=model_dir,
        mlflow_tracking_uri=mlruns_uri,
        force_promote_if_no_incumbent=True,
    )
    agent: OperationalAgent = app.state.agent
    assert agent.reload_model() is True
    assert client.get("/ready").status_code == 200

    # Valid event prediction contract
    pred = agent.decide_for_event(
        session_id="test-sess",
        event_id="evt-0001",
        as_of=bars[-1]["date"],
        target_date="2023-04-01",
        raw_bars=bars,
    )
    assert pred["roll_no"] == "23i-0738"
    assert pred["status"] == "PREDICTED"
    assert pred["direction"] == ("UP" if pred["probability_up"] > 0.5 else "DOWN")
    assert 0.0 <= pred["probability_up"] <= 1.0
    assert pred["reason_code"] == "OK"

    # Invalid data abstention contract
    bad_bars = [dict(b) for b in bars]
    bad_bars[-1]["volume"] = -5
    abstain = agent.decide_for_event(
        session_id="test-sess",
        event_id="evt-0002",
        as_of=bars[-1]["date"],
        target_date="2023-04-02",
        raw_bars=bad_bars,
    )
    assert abstain["status"] == "ABSTAINED"
    assert abstain["direction"] is None
    assert abstain["probability_up"] is None
    assert abstain["reason_code"] == "INVALID_DATA"

    # Metrics endpoint exposes all required metric names
    metrics_text = client.get("/metrics").text
    for metric_name in (
        "nvda_predictions_total",
        "nvda_data_validation_failures_total",
        "nvda_drift_detected",
        "nvda_model_retrains_total",
        "nvda_prediction_latency_seconds",
        "nvda_submission_failures_total",
    ):
        assert metric_name in metrics_text

    status_json = client.get("/agent/status").json()
    assert status_json["roll_no"] == "23i-0738"
    assert status_json["model_version"] == "nvda-v1"
