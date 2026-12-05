# NVDA Market Intelligence (`nvda-23i-0738`)

Automated, auditable MLOps service predicting daily NVDA closing direction (`P(close_{t+1} > close_t | info <= t)`).

## Quick Start (Docker Compose)
1. Copy `.env.example` to `.env` and set `ROLL_NO=23i-0738` (plus `MARKET_API_URL`, `MARKET_API_TOKEN`, `SESSION_ID` for `DATA_MODE=replay`, and `SLACK_WEBHOOK_URL` for Alertmanager).
2. Boot the stack:
   ```bash
   docker compose up --build -d
   ```
3. Run tests and training inside the deployment:
   ```bash
   make test
   make train
   ```
4. Inspect services:
   - Student API: `http://localhost:8000` (`/health`, `/ready`, `/prediction/latest`, `/metrics`, `/agent/status`)
   - MLflow UI: `http://localhost:5000`
   - Prometheus: `http://localhost:9090`
   - Alertmanager: `http://localhost:9093`
   - Grafana: `http://localhost:3000` (`admin` / `admin`)

## Architecture
- `src/nvda_ml/validation.py`: Section 4 OHLCV validation, canonical raw-bar `data_sha256`, authoritative snapshot merging.
- `src/nvda_ml/features.py`: 13 strictly causal features and leakage-free target alignment.
- `src/nvda_ml/drift.py`: PSI feature drift + matured-outcome accuracy/Brier drift detection.
- `src/nvda_ml/training.py`: Walk-forward chronological evaluation (`LogisticRegression` vs. `HistGradientBoostingClassifier`), MLflow logging, quality gate, and rollback.
- `src/nvda_ml/agent.py`: Autonomous tool-based agent (`FETCH`, `VALIDATE`, `DRIFT_CHECK`, `RETRAIN_REQUESTED`, `TRAIN`, `QUALITY_CHECK`, `PROMOTE`, `REJECT`, `PREDICT`, `SUBMIT`, `ABSTAIN`, `ERROR`), idempotent submission, background retraining, and `/v1/agent-events` uploader.
- `src/nvda_ml/api.py`: FastAPI REST interface and Prometheus `/metrics`.

## Commercial Limitations
This is a simulated research signal service, not order execution or financial advice. Daily stock direction has high irreducible noise; outputs include calibrated probabilities and explicit abstentions (`INVALID_DATA`, `INSUFFICIENT_DATA`, `MODEL_UNAVAILABLE`, `DRIFT_UNSAFE`) rather than guaranteed returns.

## Cloud Deployment (Render)
This repository is configured for **Render (Free Docker Web Service)** via `Dockerfile` and `render.yaml`:
- **Dynamic Port:** `uvicorn` binds to `${PORT:-8000}` (Render's `$PORT` or default `8000` in Docker Compose).
- **Environment Variables / Secrets:** Set in Render Dashboard (or `render.yaml` defaults):
  - `ROLL_NO=23i-0738`
  - `DATA_MODE=offline` (switch to `replay` during live evaluation without code changes)
  - `DATASET_PATH=/data/nvda.csv`
  - `EVIDENCE_PATH=/evidence`
  - `POLL_SECONDS=5`
  - `BARS_LIMIT=750`
  - Optional secrets for replay/alerting: `MARKET_API_URL`, `MARKET_API_TOKEN`, `SESSION_ID`, `SLACK_WEBHOOK_URL`
- **Keep-Alive:** Render Free tier spins down after 15 minutes of inactivity. Use `.github/workflows/keep-alive.yml` (set repository variable `RENDER_HEALTH_URL` to `https://<your-service>.onrender.com/health`) or UptimeRobot to ping `/health` every 10 minutes.
- In `DATA_MODE=offline`, startup automatically seeds one valid schema v1.0 prediction from `/data/nvda.csv` so `/health`, `/ready`, `/prediction/latest`, `/metrics`, and `/agent/status` all return HTTP 200 immediately.
