# Architecture & Policy Decisions — NVDA Market Intelligence (`23i-0738`)

## 1. Data Extraction & Versioning (DVC)
- **Source normalization:** Extracted the 1,259 `NVDA` rows from `data/all_stocks_5yr.csv` via `scripts/prepare_data.py`, dropped `Name`, sorted ascending by ISO `date`, cast `volume` to `int64`, and enforced Section 4 OHLCV invariants (`high >= max(open, close)`, `low <= min(open, close)`, positive finite prices).
- **DVC Snapshots:** Versioned `v1` (1,233 rows through `2017-12-29`) and `v2` (1,259 rows through `2018-02-07`) backed by a repo-local DVC remote (`.dvc_remote/`) so `dvc pull` works reproducibly without external cloud credentials.
- **Canonical `data_sha256`:** Computed on the exact raw `bars` array sorted stably by `date` using `json.dumps(bars, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)`. If serialization fails (e.g., `NaN`/`Inf`), `data_sha256` is `null` and the agent abstains with `INVALID_DATA`.

## 2. Strictly Causal Features & ML Design
- **Feature Set (13 features):** Lagged returns (`1d, 2d, 5d, 10d, 20d`), trailing return volatility (`5d, 10d, 20d`), intraday range `(high - low) / close`, close-to-open return `(close - open) / open`, SMA ratios (`close / sma_10 - 1`, `close / sma_20 - 1`), and 20-day `log1p(volume)` z-score. All rolling windows are strictly backward-looking.
- **Target & Leakage Prevention:** Binary target `y_t = 1` iff `close_{t+1} > close_t` (ties are `0`). The final visible row is always excluded from training because its next-session close is unknown.
- **Model Selection:** Compares two CPU-friendly families (`LogisticRegression` with `StandardScaler` vs. `HistGradientBoostingClassifier`) using expanding-window chronological walk-forward validation (`n_splits=5`, `min_train_size=180`), selecting the lower out-of-sample Brier score.

## 3. Frozen Drift, Retraining & Quality Gate Policy
All thresholds are frozen in `src/nvda_ml/config.py` (`FROZEN_POLICY`):
- **Feature Drift:** Population Stability Index (PSI) with 5 quantile bins and Jeffreys `0.5` pseudocount smoothing over the trailing `30` sessions vs. prior baseline (`>= 120` rows) on `ret_1d`, `vol_10d`, `intraday_range`, and `volume_z_20d`. Trigger: `max_psi >= 0.25`. Severe drift abstention (`DRIFT_UNSAFE`): `max_psi >= 1.5`.
- **Performance Drift:** Rolling accuracy on matured outcomes (`>= 20` settled predictions) `< 0.45`.
- **Automatic Retraining:** Non-blocking background worker triggered on any actionable drift alert.
- **Promotion Gate:** Candidate must have `n_eval_samples >= 60`, `brier_score <= 0.265`, `balanced_accuracy >= 0.49`, and `brier_score <= incumbent_brier + 0.015`. Failing candidates are logged as `REJECT` and never replace the serving model; `rollback_to_previous_model` restores the prior promoted manifest.

## 4. Operational Reliability & Replay Safety
- **Authoritative Snapshots:** `merge_authoritative_snapshot` overwrites any overlapping dates in `[min_date, max_date]` from the latest `/v1/bars` snapshot while preserving earlier history.
- **Idempotence & Persistence:** Pending payloads are persisted to `runtime_state.json` before `POST /v1/predictions`; retries reuse the exact same envelope. Central `/v1/agent-events` uploads run in a background worker through `evidence_deadline_utc` so predictions are never delayed.

## 5. Commercial Limitations & Risks
- Daily equity direction is inherently noisy (near-random-walk signal-to-noise); probabilities represent calibrated historical estimates, not investment advice or guaranteed returns.
- Sudden regime shifts or prolonged malformed feeds can trigger abstentions (`DRIFT_UNSAFE` / `INVALID_DATA`) rather than unsafe predictions.
