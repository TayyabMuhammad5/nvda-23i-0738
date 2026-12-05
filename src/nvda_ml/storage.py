"""Durable JSONL and state persistence under EVIDENCE_PATH."""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now_rfc3339() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class EvidenceStore:
    """Thread-safe durable store for predictions, agent events, receipts, and state."""

    def __init__(self, evidence_dir: Path) -> None:
        self.evidence_dir = evidence_dir
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        (self.evidence_dir / "snapshots").mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

        self.predictions_log = self.evidence_dir / "predictions.jsonl"
        self.agent_events_log = self.evidence_dir / "agent_events.jsonl"
        self.agent_receipts_log = self.evidence_dir / "agent_receipts.jsonl"
        self.state_file = self.evidence_dir / "runtime_state.json"

    def _append_jsonl(self, path: Path, record: dict[str, Any]) -> None:
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
        with self._lock:
            with path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
                f.flush()

    def log_prediction_attempt(
        self,
        roll_no: str,
        session_id: str,
        event_id: str,
        attempt_no: int,
        payload: dict[str, Any],
        http_status: int | None,
        receipt: dict[str, Any] | None,
        error: str | None,
    ) -> None:
        self._append_jsonl(
            self.predictions_log,
            {
                "timestamp_utc": utc_now_rfc3339(),
                "roll_no": roll_no,
                "session_id": session_id,
                "event_id": event_id,
                "attempt_no": attempt_no,
                "payload": payload,
                "http_status": http_status,
                "receipt": receipt,
                "error": error,
            },
        )

    def log_agent_event(
        self,
        roll_no: str,
        session_id: str,
        event_id: str | None,
        action: str,
        outcome: str,
        model_version: str | None,
        details: dict[str, Any],
        evidence_id: str | None = None,
    ) -> dict[str, Any]:
        record = {
            "schema_version": "1.0",
            "timestamp_utc": utc_now_rfc3339(),
            "roll_no": roll_no,
            "session_id": session_id,
            "event_id": event_id,
            "action": action,
            "outcome": outcome,
            "model_version": model_version,
            "details": details,
        }
        if evidence_id is not None:
            record["evidence_id"] = evidence_id
        self._append_jsonl(self.agent_events_log, record)
        return record

    def log_agent_receipt(
        self,
        payload: dict[str, Any],
        http_status: int | None,
        receipt: dict[str, Any] | None,
        error: str | None,
    ) -> None:
        self._append_jsonl(
            self.agent_receipts_log,
            {
                "timestamp_utc": utc_now_rfc3339(),
                "payload": payload,
                "http_status": http_status,
                "receipt": receipt,
                "error": error,
            },
        )

    def save_snapshot(self, event_id: str, snapshot: dict[str, Any]) -> str:
        safe_name = event_id.replace("/", "_")
        path = self.evidence_dir / "snapshots" / f"{safe_name}.json"
        with self._lock:
            path.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")
        return str(path)

    def load_state(self) -> dict[str, Any]:
        with self._lock:
            if not self.state_file.exists():
                return {
                    "accepted_events": {},
                    "pending_events": {},
                    "pending_evidence": [],
                    "historical_bars": [],
                    "matured_outcomes": [],
                    "last_prediction": None,
                    "last_event_id": None,
                    "last_receipt_id": None,
                }
            return json.loads(self.state_file.read_text(encoding="utf-8"))

    def save_state(self, state: dict[str, Any]) -> None:
        tmp = self.state_file.with_suffix(".tmp")
        with self._lock:
            tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(self.state_file)
