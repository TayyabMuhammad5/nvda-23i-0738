# NVDA Market Intelligence (`nvda-23i-0738`)

An automated, auditable, self-operating MLOps service predicting next-trading-day NVIDIA (`NVDA`) closing price direction:

$$P(\text{close}_{t+1} > \text{close}_t \mid \text{information} \le t)$$

Built for roll number **`23i-0738`**, this repository implements end-to-end data validation, deterministic DVC dataset versioning, strictly causal feature engineering, population and concept drift detection, MLflow-tracked walk-forward model training with automated promotion gates and rollback, Prometheus/Grafana/Alertmanager observability, and an autonomous polling/retraining agent supporting both offline mode and live central instructor replay.

---

## Live Deployment & Instructor Replay Control

* **Primary Public URL:** `https://nvda-23i-0738.onrender.com`
* **Instructor Replay Control UI (`GET /` & `POST /control/configure`):** Open `https://nvda-23i-0738.onrender.com/` in any browser to inspect live agent state and dynamically configure `MARKET_API_URL`, `MARKET_API_TOKEN`, `SESSION_ID`, `POLL_SECONDS`, and `DATA_MODE=replay` at runtime without needing cloud dashboard access or redeployment.
* **Keep-Alive Monitoring:** Continuous 5-minute `GET` health verification via UptimeRobot Keyword monitor (`23i-0738` on `/health`) backed by `.github/workflows/keep-alive.yml`.

### Student Service API Endpoints

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/` | Interactive HTML control panel for inspecting status and switching between `offline` and `replay` modes |
| `POST` | `/control/configure` | Runtime configuration endpoint for injecting central instructor replay credentials (`MARKET_API_URL`, `MARKET_API_TOKEN`, `SESSION_ID`) |
| `GET` | `/health` | Liveness probe returning `{"status": "ok", "roll_no": "23i-0738"}` |
| `GET` | `/ready` | Readiness probe returning `{"ready": true, "model_version": "<active_version>"}` |
| `GET` | `/prediction/latest` | Latest Schema `1.0` prediction envelope (`direction`, `probability_up`, `model_sha256`, `data_sha256`, `reason_code`) |
| `GET` | `/agent/status` | Operational state (`OFFLINE_READY`, `POLLING`, `RETRAINING`, `ABSTAINED`, etc.), active model version, drift flag, and last receipt ID |
| `GET` | `/metrics` | Prometheus exposition endpoint exposing prediction counts, validation failures, drift status, retrain outcomes, latency histogram, and submission failures |

---

## Repository Structure

```text
nvda-23i-0738/
├── .dvc/ & .dvc_remote/           # DVC configuration and local content-addressed storage
├── .github/workflows/
│   ├── ci.yml                     # Automated pytest, Docker build, and compose health verification
│   └── keep-alive.yml             # Scheduled Render /health keep-alive ping
├── bootstrap_models/              # Pre-trained initial artifact (nvda-v1.joblib) & manifest for deterministic startup
├── data/
│   └── nvda.csv.dvc               # DVC pointer tracking canonical NVDA OHLCV dataset (1,259 rows)
├── evidence/
│   ├── dvc_versions.json          # Recorded SHA-256 & MD5 hashes for v1 (1,233 rows) and v2 (1,259 rows)
│   ├── model_manifest.json        # Active model metadata, metrics, trained_through date, and SHA-256
│   └── slack_alert_evidence.json  # Verified Alertmanager -> Slack webhook delivery record
├── fixtures/
│   └── nvda.csv                   # Self-contained offline NVDA dataset for reproducible Docker/CI runs
├── monitoring/
│   ├── prometheus.yml             # Scrape config targeting student-api:8000/metrics
│   ├── alerts.yml                 # Prometheus alerting rules (drift, validation failures, submission failures, downtime)
│   ├── alertmanager.yml.tmpl      # Alertmanager Slack receiver configuration template
│   └── grafana/                   # Auto-provisioned Prometheus datasource and NVDA MLOps dashboard
├── scripts/
│   ├── prepare_data.py            # Extracts and validates NVDA bars from raw multi-ticker CSV
│   ├── train.py                   # CLI entrypoint for walk-forward training and model promotion
│   ├── seed_offline_prediction.py # Seeds initial Schema 1.0 prediction on container boot in offline mode
│   └── docker-entrypoint.sh       # Container startup script (seeds offline state & launches uvicorn on $PORT)
├── src/nvda_ml/
│   ├── config.py                  # Pydantic settings, frozen policy defaults, and runtime overrides
│   ├── validation.py              # Section 4 OHLCV validation, canonical raw-bar data_sha256, snapshot merging
│   ├── features.py                # 13 strictly causal technical/return/volume features and leakage-free target alignment
│   ├── drift.py                   # Population Stability Index (PSI) + matured-outcome accuracy/Brier drift detection
│   ├── training.py                # Chronological walk-forward CV (LogisticRegression vs HistGradientBoostingClassifier) & MLflow registry
│   ├── storage.py                 # Atomic JSON/SQLite state persistence for predictions, receipts, and agent events
│   ├── metrics.py                 # Prometheus counters, gauges, and latency histograms
│   ├── agent.py                   # Autonomous state-machine agent (poll, validate, drift check, retrain, predict, submit, upload events)
│   └── api.py                     # FastAPI REST endpoints, Prometheus /metrics, and instructor replay control UI
├── tests/
│   ├── test_pipeline.py           # Unit/integration tests for validation, SHA-256, causal features, drift, training, and API contracts
│   └── test_replay_mock.py        # End-to-end mock replay server tests including drift-triggered background retraining
├── compose.yaml                   # Full 5-service stack: student-api, mlflow, prometheus, alertmanager, grafana
├── Dockerfile                     # Multi-stage/hardened Python 3.12 non-root runtime image
├── Makefile                       # Standardized commands (`make up`, `make down`, `make test`, `make train`, `make logs`)
├── PLAN.md                        # System architecture, design milestones, and verification plan
├── DECISIONS.md                   # Engineering trade-offs, frozen thresholds, and failure-mode rationale
├── challenge.md                   # Individualized lab engineering exercise record
├── prompts.jsonl                  # Structured audit log of AI-assisted development prompts and verifications
├── render.yaml                    # Render Free Docker Web Service blueprint
└── submission.json                # Machine-readable grading manifest
```

---

## Quick Start (Local Docker Compose)

1. **Configure Environment:**
   ```bash
   cp .env.example .env
   ```
   Verify `ROLL_NO=23i-0738` in `.env`. Optionally populate `SLACK_WEBHOOK_URL` for Alertmanager notifications, or `MARKET_API_URL`, `MARKET_API_TOKEN`, and `SESSION_ID` if running in `DATA_MODE=replay`.

2. **Build and Start the Full Stack:**
   ```bash
   docker compose up --build -d
   ```

3. **Run Automated Tests & Training Inside the Container:**
   ```bash
   make test
   make train
   ```

4. **Access Local Services:**
   * **Student API & Control UI:** `http://localhost:8000` (`/health`, `/ready`, `/prediction/latest`, `/agent/status`, `/metrics`)
   * **MLflow Tracking UI:** `http://localhost:5000`
   * **Prometheus:** `http://localhost:9090`
   * **Alertmanager:** `http://localhost:9093`
   * **Grafana Dashboard:** `http://localhost:3000` (credentials: `admin` / `admin`)

---

## Architecture & Operational Design

### 1. Data Validation & Versioning (`validation.py`, DVC)
* **Strict Schema & Integrity Checks:** Enforces non-empty OHLCV rows, strictly increasing trading dates, positive prices (`open`, `high`, `low`, `close > 0`), `high >= max(open, close)`, `low <= min(open, close)`, non-negative volume, and no NaN/Inf values. Invalid batches increment `nvda_data_validation_failures_total` and trigger an explicit `ABSTAINED` (`INVALID_DATA`) response rather than corrupting state.
* **Canonical Hashing:** `data_sha256` is computed deterministically over canonicalized raw OHLCV bar strings (`date,open,high,low,close,volume`) so identical market histories always yield identical hashes across offline and replay environments.
* **DVC Snapshots:** Two versioned dataset snapshots are tracked in `.dvc_remote` and recorded in `evidence/dvc_versions.json`:
  * `v1`: 1,233 rows through `2017-12-29` (`md5: 38256f53edbbc97dfe02fcecea934573`)
  * `v2`: 1,259 rows through `2018-02-07` (`md5: 42b763422347afac23e5491c4f9b03a7`)

### 2. Leakage-Free Feature Engineering (`features.py`)
* Computes **13 strictly causal features** using only historical bars up to time $t$: multi-horizon log/percentage returns (`1d`, `2d`, `5d`, `10d`, `20d`), rolling volatility (`5d`, `20d`), moving-average ratios (`SMA-5/20`, `EMA-12/26`), 14-day RSI, intraday range ratio `(high - low) / close`, and rolling volume z-score.
* Training targets $y_t = \mathbb{I}(\text{close}_{t+1} > \text{close}_t)$ strictly drop the final bar where $t+1$ is unobserved, guaranteeing zero look-ahead leakage.

### 3. Drift Detection & Frozen Policy Defaults (`drift.py`)
All thresholds are documented in `DECISIONS.md` and frozen against replay-time tampering:
* **Feature Drift (PSI):** Population Stability Index across key return, volatility, and volume features against the training reference distribution (`DRIFT_PSI_THRESHOLD = 0.25`).
* **Concept / Performance Drift:** Rolling directional accuracy evaluated strictly on matured historical predictions where $t+1$ close has arrived (`DRIFT_WINDOW = 30`, `DRIFT_ACC_MIN = 0.45`).
* When either threshold is breached, `nvda_drift_detected` is set to `1`, the agent transitions to `RETRAIN_REQUESTED` to train a candidate model asynchronously, and live predictions abstain with `DRIFT_UNSAFE` until a validated model is promoted.

### 4. Walk-Forward Training & Promotion Gate (`training.py`, MLflow)
* Evaluates candidate families (`LogisticRegression` with `StandardScaler` vs. `HistGradientBoostingClassifier`) using expanding-window chronological walk-forward validation (`MIN_RETRAIN_ROWS = 250`).
* Logs parameters, fold metrics (accuracy, ROC-AUC, Brier score, log-loss), and serialized artifacts to MLflow (`http://mlflow:5000` in Compose; `sqlite:////evidence/mlflow.db` on Render).
* **Quality Gate & Rollback:** A candidate model is promoted only if it beats the minimum walk-forward accuracy floor and improves upon or matches the incumbent champion without calibration degradation; otherwise it is rejected (`nvda_model_retrains_total{outcome="rejected"}`) and the incumbent remains active.

### 5. Autonomous Operational Agent (`agent.py`)
Executes a deterministic, auditable tool loop (`FETCH` $\rightarrow$ `VALIDATE` $\rightarrow$ `DRIFT_CHECK` $\rightarrow$ `RETRAIN_REQUESTED` / `TRAIN` / `QUALITY_CHECK` / `PROMOTE` / `REJECT` $\rightarrow$ `PREDICT` $\rightarrow$ `SUBMIT` / `ABSTAIN` $\rightarrow$ `ERROR`) with:
* Idempotent event processing keyed by `(session_id, event_id)` so duplicate poll responses never double-submit.
* Non-blocking background retraining so `/health`, `/ready`, and `/prediction/latest` remain responsive during model updates.
* Structured agent telemetry uploaded to the central instructor `/v1/agent-events` endpoint and persisted locally under `/evidence`.

---

## Configuration & Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `ROLL_NO` | `23i-0738` | Student roll number enforced in all health, prediction, status, and metric payloads |
| `DATA_MODE` | `offline` | Execution mode: `offline` (local CSV + seeded prediction) or `replay` (central instructor API polling) |
| `DATASET_PATH` | `/data/nvda.csv` | Path to canonical NVDA OHLCV dataset |
| `EVIDENCE_PATH` | `/evidence` | Writable directory for manifests, predictions, receipts, SQLite state, and event logs |
| `MARKET_API_URL` | *(empty)* | Central instructor replay server base URL (set via `.env`, Render env, or `GET /` control UI) |
| `MARKET_API_TOKEN` | *(empty)* | Bearer token for authenticating against the central instructor replay API |
| `SESSION_ID` | *(empty)* | Active replay evaluation session identifier |
| `POLL_SECONDS` | `5` | Polling interval in seconds during `replay` mode |
| `BARS_LIMIT` | `750` | Maximum historical bars requested per `/v1/market/bars` poll |
| `DRIFT_PSI_THRESHOLD` | `0.25` | Frozen PSI threshold triggering drift alert and retraining |
| `DRIFT_ACC_MIN` | `0.45` | Frozen minimum matured-outcome rolling accuracy floor |
| `DRIFT_WINDOW` | `30` | Frozen number of matured predictions in rolling accuracy window |
| `MIN_RETRAIN_ROWS` | `250` | Frozen minimum validated rows required to run walk-forward retraining |
| `MLFLOW_TRACKING_URI` | `http://mlflow:5000` | MLflow backend URI (`http://mlflow:5000` in Compose; `sqlite:////evidence/mlflow.db` on Render) |
| `SLACK_WEBHOOK_URL` | *(empty)* | Incoming Slack webhook URL for Alertmanager notifications |

---

## Commercial Limitations & Risk Disclaimer

This service is an academic MLOps engineering prototype designed for simulated daily equity direction forecasting—**not** live trade execution, portfolio management, or financial advice. Daily equity returns exhibit a low signal-to-noise ratio and non-stationary regime shifts; accordingly, the system outputs calibrated probabilities (`probability_up`) alongside explicit abstention states (`INVALID_DATA`, `INSUFFICIENT_DATA`, `MODEL_UNAVAILABLE`, `DRIFT_UNSAFE`) rather than guaranteed trading signals.
