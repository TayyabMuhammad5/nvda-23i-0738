"""End-to-end mock replay server and drift-triggered retraining tests."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import numpy as np

from nvda_ml.agent import OperationalAgent
from nvda_ml.config import Settings
from nvda_ml.training import train_and_maybe_promote
from nvda_ml.validation import validate_bars
from tests.test_pipeline import _make_synthetic_bars


class _MockState:
    def __init__(self, bars: list[dict[str, Any]]) -> None:
        self.bars = bars
        self.phase = "WAITING"
        self.event_id: str | None = None
        self.as_of: str | None = None
        self.next_session: str | None = None
        self.deadline_utc: str | None = None
        self.evidence_deadline_utc = "2099-01-01T00:00:00Z"
        self.predictions: dict[str, dict[str, Any]] = {}
        self.agent_events: dict[str, dict[str, Any]] = {}
        self.prediction_posts = 0


def _start_mock_server(state: _MockState) -> tuple[HTTPServer, str]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.headers.get("Authorization") != "Bearer test-token":
                self._send_json(401, {"error_code": "UNAUTHORIZED", "message": "bad token"})
                return
            if self.path.startswith("/v1/session"):
                self._send_json(
                    200,
                    {
                        "session_id": "mock-sess-01",
                        "symbol": "NVDA",
                        "mode": "REPLAY",
                        "phase": state.phase,
                        "as_of": state.as_of,
                        "next_session": state.next_session,
                        "event_id": state.event_id,
                        "deadline_utc": state.deadline_utc,
                        "evidence_deadline_utc": state.evidence_deadline_utc,
                        "poll_seconds": 1,
                    },
                )
            elif self.path.startswith("/v1/bars"):
                visible = state.bars[:-1] if state.phase != "FINISHED" else state.bars
                self._send_json(
                    200,
                    {
                        "session_id": "mock-sess-01",
                        "event_id": state.event_id,
                        "as_of": state.as_of,
                        "bars": visible,
                    },
                )
            else:
                self._send_json(404, {"error_code": "NOT_FOUND", "message": "not found"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            if self.path == "/v1/predictions":
                state.prediction_posts += 1
                eid = body["event_id"]
                if eid in state.predictions:
                    if state.predictions[eid]["payload"] == body:
                        self._send_json(200, state.predictions[eid]["receipt"])
                    else:
                        self._send_json(409, {"error_code": "CONFLICT", "message": "conflict"})
                    return
                receipt = {
                    "receipt_id": f"rcpt-{eid}",
                    "accepted_at": "2026-12-05T10:00:00Z",
                    "status": "ACCEPTED",
                }
                state.predictions[eid] = {"payload": body, "receipt": receipt}
                self._send_json(201, receipt)
            elif self.path == "/v1/agent-events":
                ev_id = body["evidence_id"]
                if ev_id in state.agent_events:
                    self._send_json(200, state.agent_events[ev_id]["receipt"])
                    return
                receipt = {
                    "receipt_id": f"evrcpt-{ev_id}",
                    "accepted_at": "2026-12-05T10:00:01Z",
                    "status": "ACCEPTED",
                }
                state.agent_events[ev_id] = {"payload": body, "receipt": receipt}
                self._send_json(201, receipt)

    server = HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{port}"


def test_replay_lifecycle_and_idempotence(tmp_path: Path) -> None:
    bars = _make_synthetic_bars(320)
    val = validate_bars(bars[:-1])
    assert val.df is not None and val.data_sha256 is not None

    model_dir = tmp_path / "models"
    evidence_dir = tmp_path / "evidence"
    mlflow_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    train_and_maybe_promote(
        df=val.df,
        data_sha256=val.data_sha256,
        model_dir=model_dir,
        mlflow_tracking_uri=mlflow_uri,
        force_promote_if_no_incumbent=True,
    )

    mock_state = _MockState(bars)
    server, base_url = _start_mock_server(mock_state)
    try:
        cfg = Settings(
            ROLL_NO="23i-0738",
            DATA_MODE="replay",
            MARKET_API_URL=base_url,
            MARKET_API_TOKEN="test-token",
            SESSION_ID="mock-sess-01",
            POLL_SECONDS=1,
            EVIDENCE_PATH=evidence_dir,
            MODEL_DIR=model_dir,
            MLFLOW_TRACKING_URI=mlflow_uri,
        )
        agent = OperationalAgent(cfg)
        agent.start()

        # Transition WAITING -> OPEN
        time.sleep(0.5)
        mock_state.phase = "OPEN"
        mock_state.event_id = "evt-0001"
        mock_state.as_of = bars[-2]["date"]
        mock_state.next_session = bars[-1]["date"]
        mock_state.deadline_utc = "2099-01-01T00:00:00Z"

        for _ in range(30):
            if "evt-0001" in mock_state.predictions and len(mock_state.agent_events) >= 3:
                break
            time.sleep(0.2)

        assert "evt-0001" in mock_state.predictions
        assert mock_state.prediction_posts == 1
        assert mock_state.predictions["evt-0001"]["payload"]["roll_no"] == "23i-0738"

        # Transition to FINISHED
        mock_state.phase = "FINISHED"
        mock_state.event_id = None
        mock_state.next_session = None
        mock_state.deadline_utc = None
        mock_state.as_of = bars[-1]["date"]

        for _ in range(20):
            if agent.agent_state == "FINISHED":
                break
            time.sleep(0.2)

        assert agent.agent_state == "FINISHED"
        assert (evidence_dir / "predictions.jsonl").exists()
        assert (evidence_dir / "agent_events.jsonl").exists()
        assert (evidence_dir / "agent_receipts.jsonl").exists()
        agent.stop()
    finally:
        server.shutdown()


def test_drift_triggers_automatic_retrain(tmp_path: Path) -> None:
    bars = _make_synthetic_bars(320)
    val = validate_bars(bars)
    assert val.df is not None and val.data_sha256 is not None

    model_dir = tmp_path / "models"
    evidence_dir = tmp_path / "evidence"
    mlflow_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    train_and_maybe_promote(
        df=val.df,
        data_sha256=val.data_sha256,
        model_dir=model_dir,
        mlflow_tracking_uri=mlflow_uri,
        force_promote_if_no_incumbent=True,
    )

    # Inject a strong volatility/return regime shift in the last 30 bars
    drifted = [dict(b) for b in bars]
    for i in range(len(drifted) - 30, len(drifted)):
        c = drifted[i]["close"]
        drifted[i]["high"] = round(c * 1.15, 4)
        drifted[i]["low"] = round(c * 0.85, 4)
        drifted[i]["volume"] = drifted[i]["volume"] * 12

    cfg = Settings(
        ROLL_NO="23i-0738",
        DATA_MODE="offline",
        EVIDENCE_PATH=evidence_dir,
        MODEL_DIR=model_dir,
        MLFLOW_TRACKING_URI=mlflow_uri,
    )
    agent = OperationalAgent(cfg)
    payload = agent.decide_for_event(
        session_id="drift-sess",
        event_id="evt-drift-1",
        as_of=drifted[-1]["date"],
        target_date="2023-04-01",
        raw_bars=drifted,
    )
    assert payload["drift_detected"] is True

    # Wait briefly for background retrain worker to log RETRAIN_REQUESTED/TRAIN/QUALITY_CHECK
    for _ in range(40):
        events_text = (evidence_dir / "agent_events.jsonl").read_text(encoding="utf-8")
        if "QUALITY_CHECK" in events_text:
            break
        time.sleep(0.25)

    events_text = (evidence_dir / "agent_events.jsonl").read_text(encoding="utf-8")
    assert "RETRAIN_REQUESTED" in events_text
    assert "QUALITY_CHECK" in events_text
