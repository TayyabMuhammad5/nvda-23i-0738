# Engineering Plan — NVDA Market Intelligence (`nvda-23i-0738`)

## 1. Objective & Scope
Build an auditable, self-operating MLOps service that predicts daily NVDA closing direction (`P(close_{t+1} > close_t | info <= t)`) in both `offline` (local CSV) and `replay` (authenticated central API polling) modes, packaged with Docker Compose, DVC, MLflow, Prometheus/Grafana/Alertmanager, pytest, and GitHub Actions CI/CD.

## 2. Architecture & Design Choices
- **Language & ML Stack:** Python 3.12, `scikit-learn` (CPU-friendly `LogisticRegression` and `HistGradientBoostingClassifier` / `RandomForestClassifier` compared chronologically via walk-forward/expanding-window validation), `pandas`, `numpy`.
- **Feature Engineering (Strictly Causal):** Lagged log/simple returns (`1d, 2d, 5d, 10d, 20d`), rolling volatility (`5d, 10d, 20d`), intraday range `(high - low) / close`, close-to-open return `(close - open) / open`, moving-average ratios (`close / sma_10`, `close / sma_20`), and volume z-score (`20d`). Zero future-derived features.
- **Data Validation:** Strict Section 4 schema & OHLCV invariants (`date` unique/chronological ISO, finite positive prices, `low <= min(open, close)`, `high >= max(open, close)`, `volume >= 0` integer). Unsafe snapshots trigger `ABSTAINED` with `INVALID_DATA` rather than fabricating bars.
- **Data Versioning (DVC):** Extract 1,259 NVDA rows from `data/all_stocks_5yr.csv` into `data/nvda.csv`, track initial snapshot (`v1`) and a second updated snapshot (`v2`) with local DVC cache/remote for reproducibility.
- **Experiment Tracking & Model Registry (MLflow):** Log parameters, walk-forward metrics (accuracy, balanced accuracy, Brier score, ROC-AUC), data SHA-256, and model artifacts. Enforce explicit promotion/rejection gates (candidate must beat Brier/balanced-accuracy thresholds and not regress materially vs. incumbent). Preserve rollback capability.
- **Operational AI Agent & Replay Loop:**
  - Polls `GET /v1/session` and `GET /v1/bars?limit=750` when `DATA_MODE=replay`.
  - Executes tool-based state machine (`FETCH`, `VALIDATE`, `DRIFT_CHECK`, `RETRAIN_REQUESTED`, `TRAIN`, `QUALITY_CHECK`, `PROMOTE`, `REJECT`, `PREDICT`, `SUBMIT`, `ABSTAIN`, `ERROR`).
  - Idempotent, durable submission to `POST /v1/predictions` and operational evidence upload to `POST /v1/agent-events`.
  - Persists `predictions.jsonl`, `agent_events.jsonl`, `agent_receipts.jsonl`, and raw snapshots under `EVIDENCE_PATH`.
- **Drift & Adaptation:**
  - Feature distribution drift via Population Stability Index (PSI) on recent window vs. training baseline, plus matured-label accuracy/Brier degradation check.
  - Actionable drift triggers automatic retraining on safe matured data, quality gating, and automatic live model swap or rejection.
- **REST API (Port 8000) & Monitoring:**
  - FastAPI exposing `/health`, `/ready`, `/prediction/latest`, `/metrics`, `/agent/status`.
  - Prometheus scraping `/metrics`, Grafana dashboard, Alertmanager routing alerts to Slack.

## 3. Milestones & Incremental Commits
1. **Milestone 1:** Repo init, `PLAN.md`, `.gitignore`, `.env.example`.
2. **Milestone 2:** `scripts/prepare_data.py`, validated `data/nvda.csv`, DVC initial & changed snapshots.
3. **Milestone 3:** Data validation, causal feature pipeline, ML training/evaluation, MLflow tracking & promotion gate.
4. **Milestone 4:** Operational AI agent, FastAPI endpoints, durable JSONL persistence, replay client & mock server.
5. **Milestone 5:** Prometheus/Grafana/Alertmanager configs, `pytest` suite (data quality, leakage, contract, duplicates, promotion/fallback).
6. **Milestone 6:** `Dockerfile`, `compose.yaml`, `Makefile`, GitHub Actions CI/CD (test + build + GHCR push), `DECISIONS.md`, `README.md`, `prompts.jsonl`, `submission.json`, end-to-end verification.

## 4. Evolution Notes
- *Initial Plan (2026-12-05):* Established 6-milestone roadmap. Confirmed extraction of 1,259 NVDA rows from `data/all_stocks_5yr.csv` into `data/nvda.csv` for DVC tracking while ignoring raw multi-ticker CSV and NTFS `:Zone.Identifier` files.
