#!/usr/bin/env python3
"""Seed one valid offline prediction on container startup if none exists yet."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nvda_ml.agent import OperationalAgent
from nvda_ml.config import Settings


def main() -> None:
    cfg = Settings()
    if cfg.data_mode != "offline":
        return

    preds_log = cfg.evidence_path / "predictions.jsonl"
    if preds_log.exists() and preds_log.stat().st_size > 0:
        return

    dataset_path = cfg.dataset_path
    if not dataset_path.exists() and Path("/data/nvda.csv").exists():
        dataset_path = Path("/data/nvda.csv")
    if not dataset_path.exists():
        return

    df = pd.read_csv(dataset_path).tail(cfg.bars_limit)
    bars = df.to_dict(orient="records")
    if not bars:
        return

    as_of = str(bars[-1]["date"])
    next_bday = (pd.Timestamp(as_of) + pd.tseries.offsets.BDay(1)).strftime("%Y-%m-%d")

    agent = OperationalAgent(cfg)
    payload = agent.decide_for_event(
        session_id="offline-seed",
        event_id="evt-offline-0001",
        as_of=as_of,
        target_date=next_bday,
        raw_bars=bars,
    )
    with agent.state_lock:
        agent.state["last_prediction"] = payload
        agent.state["last_event_id"] = "evt-offline-0001"
        agent.store.save_state(agent.state)
    agent.store.log_prediction_attempt(
        roll_no=cfg.roll_no,
        session_id="offline-seed",
        event_id="evt-offline-0001",
        attempt_no=1,
        payload=payload,
        http_status=None,
        receipt={"receipt_id": "offline-seed", "status": "OFFLINE_SEEDED"},
        error=None,
    )


if __name__ == "__main__":
    main()
