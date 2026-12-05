"""Operational AI agent, replay listener, and background retraining/evidence workers."""

from __future__ import annotations

import hashlib
import json
import queue
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import joblib
import numpy as np
import pandas as pd

from nvda_ml.config import FROZEN_POLICY, Settings
from nvda_ml.drift import DriftReport, evaluate_drift
from nvda_ml.features import extract_latest_feature_row
from nvda_ml.metrics import (
    DATA_VALIDATION_FAILURES_TOTAL,
    DRIFT_DETECTED,
    LAST_MATURED_ACCURACY_GAUGE,
    LAST_PSI_GAUGE,
    MODEL_RETRAINS_TOTAL,
    PREDICTIONS_TOTAL,
    PREDICTION_LATENCY_SECONDS,
    SUBMISSION_FAILURES_TOTAL,
)
from nvda_ml.storage import EvidenceStore, utc_now_rfc3339
from nvda_ml.training import load_current_manifest, train_and_maybe_promote
from nvda_ml.validation import (
    compute_canonical_bars_sha256,
    merge_authoritative_snapshot,
    validate_bars,
)


def _parse_rfc3339(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None


class OperationalAgent:
    """Autonomous MLOps agent managing prediction, drift, retraining, and evidence."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.store = EvidenceStore(settings.evidence_path)
        self.state_lock = threading.Lock()
        self.model_lock = threading.Lock()
        self.retrain_lock = threading.Lock()

        self.state = self.store.load_state()
        self.agent_state: str = "IDLE"
        self.last_action: str | None = None
        self.drift_detected: bool = False
        self.ready: bool = False

        self.model_bundle: dict[str, Any] | None = None
        self.model_manifest: dict[str, Any] | None = None

        self._stop_event = threading.Event()
        self._retrain_in_progress = False
        self._evidence_queue: queue.Queue[dict[str, Any]] = queue.Queue()
        self._evidence_deadline_utc: datetime | None = None
        self._replay_thread: threading.Thread | None = None
        self._evidence_thread: threading.Thread | None = None

        # Re-queue any unuploaded evidence from prior run
        for item in self.state.get("pending_evidence", []):
            self._evidence_queue.put(item)

        self.reload_model()

    def reload_model(self) -> bool:
        """Load the currently promoted model from MODEL_DIR."""
        with self.model_lock:
            manifest = load_current_manifest(self.settings.model_dir)
            if manifest is None:
                self.ready = False
                return False
            model_path = Path(manifest["model_path"])
            if not model_path.exists():
                model_path = self.settings.model_dir / model_path.name
            if not model_path.exists():
                self.ready = False
                return False
            self.model_bundle = joblib.load(model_path)
            self.model_manifest = manifest
            self.ready = True
            return True

    def start(self) -> None:
        """Start background evidence uploader and, in replay mode, the API listener."""
        if self.settings.data_mode == "replay":
            self.settings.validate_mode_requirements()
            self._evidence_thread = threading.Thread(
                target=self._evidence_worker, name="evidence-uploader", daemon=True
            )
            self._evidence_thread.start()

            self._replay_thread = threading.Thread(
                target=self._replay_loop, name="replay-listener", daemon=True
            )
            self._replay_thread.start()
            self.agent_state = "LISTENING"
        else:
            self.agent_state = "OFFLINE_READY"

    def stop(self) -> None:
        self._stop_event.set()

    def get_status(self) -> dict[str, Any]:
        with self.state_lock:
            return {
                "roll_no": self.settings.roll_no,
                "last_event_id": self.state.get("last_event_id"),
                "state": self.agent_state,
                "last_action": self.last_action,
                "model_version": (
                    self.model_manifest.get("model_version") if self.model_manifest else None
                ),
                "drift_detected": self.drift_detected,
                "last_receipt_id": self.state.get("last_receipt_id"),
            }

    def get_latest_prediction(self) -> dict[str, Any] | None:
        with self.state_lock:
            return self.state.get("last_prediction")

    def _record_event(
        self,
        event_id: str | None,
        action: str,
        outcome: str,
        details: dict[str, Any],
        enqueue_central: bool = True,
    ) -> str:
        model_ver = (
            self.model_manifest.get("model_version") if self.model_manifest else None
        )
        ev_id = f"{event_id or 'session'}-{action.lower()}-{uuid.uuid4().hex[:8]}"[:128]
        record = self.store.log_agent_event(
            roll_no=self.settings.roll_no,
            session_id=self.settings.session_id or "offline",
            event_id=event_id,
            action=action,
            outcome=outcome,
            model_version=model_ver,
            details=details,
            evidence_id=ev_id,
        )
        self.last_action = action
        if enqueue_central and self.settings.data_mode == "replay":
            central_payload = {
                "schema_version": "1.0",
                "roll_no": self.settings.roll_no,
                "session_id": self.settings.session_id,
                "event_id": event_id,
                "evidence_id": ev_id,
                "timestamp_utc": record["timestamp_utc"],
                "action": action,
                "outcome": outcome,
                "model_version": model_ver,
                "details": details,
            }
            self._evidence_queue.put(central_payload)
        return ev_id

    def _settle_matured_outcomes(self) -> None:
        """Update matured outcomes when next-session close becomes visible."""
        with self.state_lock:
            bars = self.state.get("historical_bars", [])
            if len(bars) < 2:
                return
            close_by_date = {b["date"]: float(b["close"]) for b in bars if "date" in b and "close" in b}
            matured = self.state.get("matured_outcomes", [])
            settled_events = {m["event_id"] for m in matured}

            for evt_id, rec in self.state.get("accepted_events", {}).items():
                if evt_id in settled_events:
                    continue
                payload = rec.get("payload", {})
                if payload.get("status") != "PREDICTED":
                    continue
                as_of = payload.get("as_of")
                target_date = payload.get("target_date")
                if as_of in close_by_date and target_date in close_by_date:
                    actual_label = 1 if close_by_date[target_date] > close_by_date[as_of] else 0
                    actual_dir = "UP" if actual_label == 1 else "DOWN"
                    matured.append(
                        {
                            "event_id": evt_id,
                            "as_of": as_of,
                            "target_date": target_date,
                            "predicted_direction": payload["direction"],
                            "probability_up": payload["probability_up"],
                            "actual_label": actual_label,
                            "actual_direction": actual_dir,
                        }
                    )
            self.state["matured_outcomes"] = matured
            if matured:
                recent = matured[-FROZEN_POLICY.drift_window :]
                acc = float(
                    np.mean(
                        [
                            1.0 if m["predicted_direction"] == m["actual_direction"] else 0.0
                            for m in recent
                        ]
                    )
                )
                LAST_MATURED_ACCURACY_GAUGE.set(acc)
            self.store.save_state(self.state)

    def _trigger_background_retrain(
        self,
        trigger_event_id: str | None,
        trigger_evidence_id: str,
    ) -> None:
        with self.retrain_lock:
            if self._retrain_in_progress:
                return
            self._retrain_in_progress = True

        def _worker() -> None:
            try:
                self._record_event(
                    trigger_event_id,
                    "RETRAIN_REQUESTED",
                    "STARTED",
                    {"trigger_evidence_id": trigger_evidence_id},
                )
                with self.state_lock:
                    bars_copy = list(self.state.get("historical_bars", []))

                val = validate_bars(bars_copy)
                if not val.valid or val.df is None or val.data_sha256 is None:
                    MODEL_RETRAINS_TOTAL.labels(outcome="failed").inc()
                    self._record_event(
                        trigger_event_id,
                        "TRAIN",
                        "BLOCKED_INVALID_DATA",
                        {"trigger_evidence_id": trigger_evidence_id, "reason": val.reason},
                    )
                    return

                outcome = train_and_maybe_promote(
                    df=val.df,
                    data_sha256=val.data_sha256,
                    model_dir=self.settings.model_dir,
                    mlflow_tracking_uri=self.settings.mlflow_tracking_uri,
                    dvc_rev="replay-live",
                )
                if not outcome.success:
                    MODEL_RETRAINS_TOTAL.labels(outcome="failed").inc()
                    self._record_event(
                        trigger_event_id,
                        "TRAIN",
                        "BLOCKED_INSUFFICIENT_DATA",
                        {
                            "trigger_evidence_id": trigger_evidence_id,
                            "data_sha256": outcome.data_sha256,
                            "label_cutoff": outcome.trained_through,
                            "reason": outcome.error,
                        },
                    )
                    return

                self._record_event(
                    trigger_event_id,
                    "TRAIN",
                    "COMPLETED",
                    {
                        "trigger_evidence_id": trigger_evidence_id,
                        "candidate_version": outcome.model_version,
                        "data_sha256": outcome.data_sha256,
                        "label_cutoff": outcome.trained_through,
                        "mlflow_run_id": outcome.mlflow_run_id,
                        "metrics": outcome.metrics,
                    },
                )
                self._record_event(
                    trigger_event_id,
                    "QUALITY_CHECK",
                    "PASSED" if outcome.promoted else "FAILED",
                    outcome.gate_details,
                )

                if outcome.promoted:
                    old_ver = (
                        self.model_manifest.get("model_version")
                        if self.model_manifest
                        else None
                    )
                    reloaded = self.reload_model()
                    MODEL_RETRAINS_TOTAL.labels(outcome="promoted").inc()
                    self._record_event(
                        trigger_event_id,
                        "PROMOTE",
                        "PROMOTED",
                        {
                            "old_model_version": old_ver,
                            "new_model_version": outcome.model_version,
                            "new_model_sha256": outcome.model_sha256,
                            "serving_reloaded": reloaded,
                        },
                    )
                else:
                    MODEL_RETRAINS_TOTAL.labels(outcome="rejected").inc()
                    self._record_event(
                        trigger_event_id,
                        "REJECT",
                        "REJECTED",
                        {
                            "candidate_version": outcome.model_version,
                            "reason": "failed_quality_gate",
                            "gate_details": outcome.gate_details,
                        },
                    )
            except Exception as exc:
                MODEL_RETRAINS_TOTAL.labels(outcome="failed").inc()
                self._record_event(
                    trigger_event_id,
                    "ERROR",
                    "RETRAIN_EXCEPTION",
                    {"error": str(exc)},
                )
            finally:
                with self.retrain_lock:
                    self._retrain_in_progress = False

        threading.Thread(target=_worker, name="retrain-worker", daemon=True).start()

    def decide_for_event(
        self,
        session_id: str,
        event_id: str,
        as_of: str,
        target_date: str,
        raw_bars: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Run validation, drift check, and prediction/abstention for an OPEN event."""
        start_time = time.perf_counter()
        self.agent_state = "PROCESSING_EVENT"

        self.store.save_snapshot(
            event_id,
            {"session_id": session_id, "event_id": event_id, "as_of": as_of, "bars": raw_bars},
        )
        self._record_event(
            event_id, "FETCH", "OK", {"as_of": as_of, "bars_count": len(raw_bars)}
        )

        validation = validate_bars(raw_bars)
        if not validation.valid or validation.df is None:
            DATA_VALIDATION_FAILURES_TOTAL.inc()
            self._record_event(
                event_id,
                "VALIDATE",
                "FAILED",
                {"reason": validation.reason, "issues": validation.issues or []},
            )
            self._record_event(
                event_id,
                "DRIFT_CHECK",
                "SKIPPED_INVALID_DATA",
                {"reason": validation.reason},
            )
            payload = self._build_abstain_payload(
                session_id=session_id,
                event_id=event_id,
                as_of=as_of,
                target_date=target_date,
                data_sha256=validation.data_sha256,
                drift_detected=self.drift_detected,
                reason_code="INVALID_DATA",
            )
            self._record_event(
                event_id,
                "ABSTAIN",
                "INVALID_DATA",
                {"reason": validation.reason, "data_sha256": validation.data_sha256},
            )
            PREDICTION_LATENCY_SECONDS.observe(time.perf_counter() - start_time)
            return payload

        self._record_event(
            event_id,
            "VALIDATE",
            "OK",
            {"rows": len(validation.df), "data_sha256": validation.data_sha256},
        )

        # Authoritatively merge snapshot into historical store
        with self.state_lock:
            merged_bars = merge_authoritative_snapshot(
                self.state.get("historical_bars", []), raw_bars
            )
            self.state["historical_bars"] = merged_bars
            self.store.save_state(self.state)

        self._settle_matured_outcomes()
        merged_val = validate_bars(merged_bars)
        eval_df = merged_val.df if (merged_val.valid and merged_val.df is not None) else validation.df

        with self.state_lock:
            matured_copy = list(self.state.get("matured_outcomes", []))

        drift_report: DriftReport = evaluate_drift(eval_df, matured_outcomes=matured_copy)
        self.drift_detected = drift_report.drift_detected
        DRIFT_DETECTED.set(1.0 if drift_report.drift_detected else 0.0)
        LAST_PSI_GAUGE.set(drift_report.max_psi)

        drift_ev_id = self._record_event(
            event_id,
            "DRIFT_CHECK",
            "DETECTED" if drift_report.drift_detected else "OK",
            drift_report.to_details(),
        )

        if drift_report.drift_detected:
            self._trigger_background_retrain(event_id, drift_ev_id)

        if drift_report.severe_drift:
            payload = self._build_abstain_payload(
                session_id=session_id,
                event_id=event_id,
                as_of=as_of,
                target_date=target_date,
                data_sha256=validation.data_sha256,
                drift_detected=True,
                reason_code="DRIFT_UNSAFE",
            )
            self._record_event(
                event_id,
                "ABSTAIN",
                "DRIFT_UNSAFE",
                drift_report.to_details(),
            )
            PREDICTION_LATENCY_SECONDS.observe(time.perf_counter() - start_time)
            return payload

        with self.model_lock:
            bundle = self.model_bundle
            manifest = self.model_manifest

        if bundle is None or manifest is None:
            payload = self._build_abstain_payload(
                session_id=session_id,
                event_id=event_id,
                as_of=as_of,
                target_date=target_date,
                data_sha256=validation.data_sha256,
                drift_detected=drift_report.drift_detected,
                reason_code="MODEL_UNAVAILABLE",
            )
            self._record_event(event_id, "ABSTAIN", "MODEL_UNAVAILABLE", {})
            PREDICTION_LATENCY_SECONDS.observe(time.perf_counter() - start_time)
            return payload

        X_latest, feat_err = extract_latest_feature_row(eval_df)
        if X_latest is None:
            payload = self._build_abstain_payload(
                session_id=session_id,
                event_id=event_id,
                as_of=as_of,
                target_date=target_date,
                data_sha256=validation.data_sha256,
                drift_detected=drift_report.drift_detected,
                reason_code="INSUFFICIENT_DATA",
            )
            self._record_event(
                event_id, "ABSTAIN", "INSUFFICIENT_DATA", {"reason": feat_err}
            )
            PREDICTION_LATENCY_SECONDS.observe(time.perf_counter() - start_time)
            return payload

        prob_up = float(np.clip(bundle["pipeline"].predict_proba(X_latest)[0, 1], 0.0, 1.0))
        direction = "UP" if prob_up > 0.5 else "DOWN"
        payload = {
            "schema_version": "1.0",
            "roll_no": self.settings.roll_no,
            "session_id": session_id,
            "event_id": event_id,
            "symbol": "NVDA",
            "as_of": as_of,
            "target_date": target_date,
            "status": "PREDICTED",
            "direction": direction,
            "probability_up": round(prob_up, 6),
            "model_version": manifest["model_version"],
            "model_sha256": manifest["model_sha256"],
            "trained_through": manifest["trained_through"],
            "data_sha256": validation.data_sha256,
            "drift_detected": drift_report.drift_detected,
            "reason_code": "OK",
        }
        self._record_event(
            event_id,
            "PREDICT",
            direction,
            {"probability_up": payload["probability_up"], "as_of": as_of},
        )
        PREDICTION_LATENCY_SECONDS.observe(time.perf_counter() - start_time)
        return payload

    def _build_abstain_payload(
        self,
        session_id: str,
        event_id: str,
        as_of: str,
        target_date: str,
        data_sha256: str | None,
        drift_detected: bool,
        reason_code: str,
    ) -> dict[str, Any]:
        with self.model_lock:
            manifest = self.model_manifest
        return {
            "schema_version": "1.0",
            "roll_no": self.settings.roll_no,
            "session_id": session_id,
            "event_id": event_id,
            "symbol": "NVDA",
            "as_of": as_of,
            "target_date": target_date,
            "status": "ABSTAINED",
            "direction": None,
            "probability_up": None,
            "model_version": manifest["model_version"] if manifest else None,
            "model_sha256": manifest["model_sha256"] if manifest else None,
            "trained_through": manifest["trained_through"] if manifest else None,
            "data_sha256": data_sha256,
            "drift_detected": drift_detected,
            "reason_code": reason_code,
        }

    def _submit_prediction(
        self, client: httpx.Client, payload: dict[str, Any], deadline_utc: datetime | None
    ) -> None:
        event_id = payload["event_id"]
        with self.state_lock:
            self.state["pending_events"][event_id] = payload
            self.state["last_prediction"] = payload
            self.state["last_event_id"] = event_id
            self.store.save_state(self.state)

        headers = {
            "Authorization": f"Bearer {self.settings.market_api_token}",
            "Content-Type": "application/json",
        }
        url = f"{self.settings.market_api_url.rstrip('/')}/v1/predictions"

        attempt = 0
        while not self._stop_event.is_set():
            attempt += 1
            try:
                resp = client.post(url, json=payload, headers=headers, timeout=10.0)
                if resp.status_code in (200, 201):
                    receipt = resp.json()
                    self.store.log_prediction_attempt(
                        roll_no=self.settings.roll_no,
                        session_id=payload["session_id"],
                        event_id=event_id,
                        attempt_no=attempt,
                        payload=payload,
                        http_status=resp.status_code,
                        receipt=receipt,
                        error=None,
                    )
                    with self.state_lock:
                        self.state["accepted_events"][event_id] = {
                            "payload": payload,
                            "receipt": receipt,
                        }
                        self.state["pending_events"].pop(event_id, None)
                        self.state["last_receipt_id"] = receipt.get("receipt_id")
                        self.store.save_state(self.state)
                    PREDICTIONS_TOTAL.labels(status=payload["status"]).inc()
                    self._record_event(
                        event_id,
                        "SUBMIT",
                        "ACCEPTED",
                        {"receipt_id": receipt.get("receipt_id"), "http_status": resp.status_code},
                    )
                    return

                err_text = resp.text[:300]
                self.store.log_prediction_attempt(
                    roll_no=self.settings.roll_no,
                    session_id=payload["session_id"],
                    event_id=event_id,
                    attempt_no=attempt,
                    payload=payload,
                    http_status=resp.status_code,
                    receipt=None,
                    error=err_text,
                )
                SUBMISSION_FAILURES_TOTAL.inc()

                if resp.status_code in (401, 403, 409, 422):
                    self._record_event(
                        event_id,
                        "ERROR",
                        f"HTTP_{resp.status_code}",
                        {"error": err_text},
                    )
                    return

                # Transient 429 or 503
                wait_s = 2.0
                if resp.status_code == 429 and "Retry-After" in resp.headers:
                    try:
                        wait_s = max(1.0, float(resp.headers["Retry-After"]))
                    except ValueError:
                        wait_s = 2.0

            except httpx.RequestError as exc:
                self.store.log_prediction_attempt(
                    roll_no=self.settings.roll_no,
                    session_id=payload["session_id"],
                    event_id=event_id,
                    attempt_no=attempt,
                    payload=payload,
                    http_status=None,
                    receipt=None,
                    error=str(exc),
                )
                SUBMISSION_FAILURES_TOTAL.inc()
                wait_s = 2.0

            if deadline_utc is not None and datetime.now(timezone.utc) >= deadline_utc:
                self._record_event(
                    event_id, "ERROR", "DEADLINE_EXCEEDED", {"attempts": attempt}
                )
                return
            time.sleep(min(wait_s, 5.0))

    def _evidence_worker(self) -> None:
        headers = {
            "Authorization": f"Bearer {self.settings.market_api_token}",
            "Content-Type": "application/json",
        }
        url = f"{self.settings.market_api_url.rstrip('/')}/v1/agent-events"
        with httpx.Client() as client:
            while not self._stop_event.is_set():
                try:
                    payload = self._evidence_queue.get(timeout=1.0)
                except queue.Empty:
                    continue

                if (
                    self._evidence_deadline_utc is not None
                    and datetime.now(timezone.utc) > self._evidence_deadline_utc
                ):
                    continue

                try:
                    resp = client.post(url, json=payload, headers=headers, timeout=10.0)
                    if resp.status_code in (200, 201):
                        self.store.log_agent_receipt(payload, resp.status_code, resp.json(), None)
                    elif resp.status_code in (401, 403, 409, 413, 422):
                        self.store.log_agent_receipt(payload, resp.status_code, None, resp.text[:300])
                    else:
                        self.store.log_agent_receipt(payload, resp.status_code, None, resp.text[:300])
                        self._evidence_queue.put(payload)
                        time.sleep(2.0)
                except httpx.RequestError as exc:
                    self.store.log_agent_receipt(payload, None, None, str(exc))
                    self._evidence_queue.put(payload)
                    time.sleep(2.0)

    def _replay_loop(self) -> None:
        headers = {"Authorization": f"Bearer {self.settings.market_api_token}"}
        base = self.settings.market_api_url.rstrip("/")

        with httpx.Client() as client:
            while not self._stop_event.is_set():
                poll_interval = self.settings.poll_seconds
                try:
                    sess_resp = client.get(f"{base}/v1/session", headers=headers, timeout=10.0)
                    if sess_resp.status_code != 200:
                        time.sleep(poll_interval)
                        continue
                    session = sess_resp.json()
                    poll_interval = int(session.get("poll_seconds") or poll_interval)
                    if session.get("evidence_deadline_utc"):
                        self._evidence_deadline_utc = _parse_rfc3339(
                            session.get("evidence_deadline_utc")
                        )

                    phase = session.get("phase")
                    session_id = session.get("session_id", self.settings.session_id)
                    event_id = session.get("event_id")
                    as_of = session.get("as_of")
                    next_session = session.get("next_session")
                    deadline_utc = _parse_rfc3339(session.get("deadline_utc"))

                    if phase == "WAITING":
                        self.agent_state = "WAITING"
                        bars_resp = client.get(
                            f"{base}/v1/bars",
                            params={"limit": self.settings.bars_limit},
                            headers=headers,
                            timeout=10.0,
                        )
                        if bars_resp.status_code == 200:
                            bars_data = bars_resp.json().get("bars", [])
                            with self.state_lock:
                                self.state["historical_bars"] = merge_authoritative_snapshot(
                                    self.state.get("historical_bars", []), bars_data
                                )
                                self.store.save_state(self.state)

                    elif phase == "OPEN" and event_id and as_of and next_session:
                        with self.state_lock:
                            already_accepted = event_id in self.state.get("accepted_events", {})
                            pending_payload = self.state.get("pending_events", {}).get(event_id)

                        if already_accepted:
                            self.agent_state = "OPEN_ACCEPTED"
                        elif pending_payload is not None:
                            self._submit_prediction(client, pending_payload, deadline_utc)
                        else:
                            bars_resp = client.get(
                                f"{base}/v1/bars",
                                params={"limit": self.settings.bars_limit},
                                headers=headers,
                                timeout=10.0,
                            )
                            if bars_resp.status_code == 200:
                                b_json = bars_resp.json()
                                # Verify identity matches session response
                                if (
                                    b_json.get("session_id") == session_id
                                    and b_json.get("event_id") == event_id
                                    and b_json.get("as_of") == as_of
                                ):
                                    payload = self.decide_for_event(
                                        session_id=session_id,
                                        event_id=event_id,
                                        as_of=as_of,
                                        target_date=next_session,
                                        raw_bars=b_json.get("bars", []),
                                    )
                                    self._submit_prediction(client, payload, deadline_utc)
                                else:
                                    # Event changed between requests; discard and re-poll immediately
                                    continue

                    elif phase == "CLOSED":
                        self.agent_state = "CLOSED"
                        if event_id:
                            with self.state_lock:
                                pending_payload = self.state.get("pending_events", {}).get(event_id)
                            if pending_payload is not None:
                                self._submit_prediction(client, pending_payload, deadline_utc)

                    elif phase == "FINISHED":
                        self.agent_state = "FINISHED"
                        bars_resp = client.get(
                            f"{base}/v1/bars",
                            params={"limit": self.settings.bars_limit},
                            headers=headers,
                            timeout=10.0,
                        )
                        if bars_resp.status_code == 200:
                            bars_data = bars_resp.json().get("bars", [])
                            with self.state_lock:
                                self.state["historical_bars"] = merge_authoritative_snapshot(
                                    self.state.get("historical_bars", []), bars_data
                                )
                                self.store.save_state(self.state)
                            self._settle_matured_outcomes()
                        break

                except Exception as exc:
                    self._record_event(None, "ERROR", "POLL_EXCEPTION", {"error": str(exc)})

                time.sleep(max(1, poll_interval))
