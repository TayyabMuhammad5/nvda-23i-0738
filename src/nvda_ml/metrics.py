"""Prometheus metrics definitions."""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram


PREDICTIONS_TOTAL = Counter(
    "nvda_predictions_total",
    "Total accepted predictions or abstentions",
    labelnames=("status",),
)

DATA_VALIDATION_FAILURES_TOTAL = Counter(
    "nvda_data_validation_failures_total",
    "Total data validation failures encountered",
)

DRIFT_DETECTED = Gauge(
    "nvda_drift_detected",
    "Whether drift is currently detected (1=yes, 0=no)",
)

MODEL_RETRAINS_TOTAL = Counter(
    "nvda_model_retrains_total",
    "Total model retraining outcomes",
    labelnames=("outcome",),
)

PREDICTION_LATENCY_SECONDS = Histogram(
    "nvda_prediction_latency_seconds",
    "Event processing duration excluding polling",
)

SUBMISSION_FAILURES_TOTAL = Counter(
    "nvda_submission_failures_total",
    "Total failed prediction submission attempts",
)

LAST_PSI_GAUGE = Gauge(
    "nvda_last_max_psi",
    "Most recent maximum feature PSI value",
)

LAST_MATURED_ACCURACY_GAUGE = Gauge(
    "nvda_last_matured_accuracy",
    "Most recent rolling accuracy on matured outcomes",
)

# Initialize labeled counters so they appear in /metrics even before the first event
for _status in ("PREDICTED", "ABSTAINED"):
    PREDICTIONS_TOTAL.labels(status=_status)
for _outcome in ("promoted", "rejected", "failed"):
    MODEL_RETRAINS_TOTAL.labels(outcome=_outcome)
