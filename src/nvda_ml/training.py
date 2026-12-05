"""Chronological walk-forward training, MLflow tracking, and promotion gating."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from nvda_ml.config import FROZEN_POLICY, FrozenPolicy
from nvda_ml.features import FEATURE_COLUMNS, build_labeled_dataset


@dataclass
class TrainingOutcome:
    success: bool
    promoted: bool
    model_version: str | None
    model_sha256: str | None
    model_path: str | None
    trained_through: str | None
    data_sha256: str
    mlflow_run_id: str | None
    metrics: dict[str, float]
    gate_details: dict[str, Any]
    error: str | None = None


def _build_candidate_pipeline(model_family: str) -> Pipeline:
    if model_family == "logreg":
        return Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=0.5, max_iter=1000, random_state=42)),
            ]
        )
    if model_family == "hist_gb":
        return Pipeline(
            steps=[
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        max_iter=80,
                        max_depth=3,
                        learning_rate=0.05,
                        min_samples_leaf=25,
                        l2_regularization=1.0,
                        random_state=42,
                    ),
                )
            ]
        )
    raise ValueError(f"Unknown model family: {model_family}")


def walk_forward_evaluate(
    X: pd.DataFrame,
    y: pd.Series,
    model_family: str,
    n_splits: int = 5,
    min_train_size: int = 180,
) -> dict[str, float]:
    """Perform strictly chronological expanding-window walk-forward evaluation."""
    n = len(X)
    if n < min_train_size + 20:
        raise ValueError(f"Insufficient labeled rows ({n}) for walk-forward evaluation")

    remaining = n - min_train_size
    fold_size = max(15, remaining // n_splits)

    oof_probs: list[float] = []
    oof_targets: list[int] = []
    baseline_probs: list[float] = []

    start = min_train_size
    while start < n:
        end = min(start + fold_size, n)
        X_train, y_train = X.iloc[:start], y.iloc[:start]
        X_val, y_val = X.iloc[start:end], y.iloc[start:end]

        pipe = _build_candidate_pipeline(model_family)
        pipe.fit(X_train, y_train)
        probs = np.clip(pipe.predict_proba(X_val)[:, 1], 1e-6, 1.0 - 1e-6)

        # Causal 60-transition baseline (clipped to [0.05, 0.95])
        for i in range(len(X_val)):
            hist_end = start + i
            hist_slice = y.iloc[max(0, hist_end - 60) : hist_end]
            p_base = float(np.clip(hist_slice.mean(), 0.05, 0.95))
            baseline_probs.append(p_base)

        oof_probs.extend(probs.tolist())
        oof_targets.extend(y_val.tolist())
        start = end

    y_true = np.array(oof_targets, dtype=int)
    p_pred = np.array(oof_probs, dtype=float)
    p_base = np.array(baseline_probs, dtype=float)
    y_pred = (p_pred > 0.5).astype(int)

    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = (
        float(balanced_accuracy_score(y_true, y_pred))
        if len(np.unique(y_true)) > 1
        else acc
    )
    brier = float(brier_score_loss(y_true, p_pred))
    base_brier = float(brier_score_loss(y_true, p_base))
    roc = (
        float(roc_auc_score(y_true, p_pred))
        if len(np.unique(y_true)) > 1
        else 0.5
    )

    return {
        "accuracy": round(acc, 6),
        "balanced_accuracy": round(bal_acc, 6),
        "brier_score": round(brier, 6),
        "baseline_brier": round(base_brier, 6),
        "roc_auc": round(roc, 6),
        "n_eval_samples": float(len(y_true)),
    }


def evaluate_promotion_gate(
    candidate_metrics: dict[str, float],
    incumbent_metrics: dict[str, float] | None = None,
    policy: FrozenPolicy = FROZEN_POLICY,
) -> tuple[bool, dict[str, Any]]:
    """Evaluate fixed promotion gate criteria against candidate and optional incumbent."""
    n_eval = int(candidate_metrics.get("n_eval_samples", 0))
    brier = float(candidate_metrics["brier_score"])
    bal_acc = float(candidate_metrics["balanced_accuracy"])

    checks: dict[str, bool] = {
        "min_eval_samples": n_eval >= policy.min_eval_samples,
        "max_brier_score": brier <= policy.max_brier_score,
        "min_balanced_accuracy": bal_acc >= policy.min_balanced_accuracy,
    }
    if incumbent_metrics is not None and "brier_score" in incumbent_metrics:
        inc_brier = float(incumbent_metrics["brier_score"])
        checks["non_regression_vs_incumbent"] = (
            brier <= inc_brier + policy.max_brier_regression_vs_incumbent
        )

    passed = all(checks.values())
    details = {
        "passed": passed,
        "checks": checks,
        "candidate_metrics": candidate_metrics,
        "incumbent_metrics": incumbent_metrics,
        "thresholds": {
            "min_eval_samples": policy.min_eval_samples,
            "max_brier_score": policy.max_brier_score,
            "min_balanced_accuracy": policy.min_balanced_accuracy,
            "max_brier_regression_vs_incumbent": policy.max_brier_regression_vs_incumbent,
        },
    }
    return passed, details


def _next_model_version(model_dir: Path) -> str:
    manifest_path = model_dir / "model_manifest.json"
    if not manifest_path.exists():
        return "nvda-v1"
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        prev = str(data.get("model_version", "nvda-v0"))
        if prev.startswith("nvda-v") and prev[6:].isdigit():
            return f"nvda-v{int(prev[6:]) + 1}"
    except Exception:
        pass
    return f"nvda-v{int(datetime.now(timezone.utc).timestamp())}"


def load_current_manifest(model_dir: Path) -> dict[str, Any] | None:
    manifest_path = model_dir / "model_manifest.json"
    if not manifest_path.exists():
        return None
    try:
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return None


def train_and_maybe_promote(
    df: pd.DataFrame,
    data_sha256: str,
    model_dir: Path,
    mlflow_tracking_uri: str,
    dvc_rev: str = "local",
    force_promote_if_no_incumbent: bool = False,
    policy: FrozenPolicy = FROZEN_POLICY,
) -> TrainingOutcome:
    """Train candidate models chronologically, log to MLflow, gate, and optionally promote."""
    model_dir.mkdir(parents=True, exist_ok=True)
    X, y, dates = build_labeled_dataset(df)

    if len(X) < policy.min_retrain_rows:
        return TrainingOutcome(
            success=False,
            promoted=False,
            model_version=None,
            model_sha256=None,
            model_path=None,
            trained_through=str(dates.iloc[-1]) if len(dates) else None,
            data_sha256=data_sha256,
            mlflow_run_id=None,
            metrics={},
            gate_details={"passed": False, "reason": f"insufficient_rows:{len(X)}<{policy.min_retrain_rows}"},
            error=f"Insufficient labeled rows ({len(X)} < {policy.min_retrain_rows})",
        )

    trained_through = str(dates.iloc[-1])

    # Evaluate both families chronologically and pick lower walk-forward Brier
    candidates: list[tuple[str, dict[str, float]]] = []
    for family in ("logreg", "hist_gb"):
        metrics = walk_forward_evaluate(X, y, model_family=family)
        candidates.append((family, metrics))

    best_family, best_metrics = min(candidates, key=lambda item: item[1]["brier_score"])

    # Fit final candidate on all safe labeled rows (never includes final unlabeled row)
    final_pipe = _build_candidate_pipeline(best_family)
    final_pipe.fit(X, y)

    incumbent_manifest = load_current_manifest(model_dir)
    incumbent_metrics = incumbent_manifest.get("metrics") if incumbent_manifest else None

    passed, gate_details = evaluate_promotion_gate(
        best_metrics, incumbent_metrics=incumbent_metrics, policy=policy
    )
    if not passed and force_promote_if_no_incumbent and incumbent_manifest is None:
        passed = True
        gate_details["forced_initial_bootstrap"] = True

    model_version = _next_model_version(model_dir)

    # Log to MLflow
    mlflow.set_tracking_uri(mlflow_tracking_uri)
    mlflow.set_experiment("nvda-market-intelligence")
    run_id: str | None = None

    candidate_path = model_dir / f"{model_version}.joblib"
    bundle = {
        "pipeline": final_pipe,
        "feature_columns": FEATURE_COLUMNS,
        "model_family": best_family,
        "model_version": model_version,
        "trained_through": trained_through,
        "data_sha256": data_sha256,
    }
    joblib.dump(bundle, candidate_path)
    model_sha256 = hashlib.sha256(candidate_path.read_bytes()).hexdigest()

    with mlflow.start_run(run_name=f"{model_version}-{best_family}") as run:
        run_id = run.info.run_id
        mlflow.log_params(
            {
                "model_family": best_family,
                "model_version": model_version,
                "trained_through": trained_through,
                "n_labeled_rows": len(X),
                "data_sha256": data_sha256,
                "dvc_rev": dvc_rev,
            }
        )
        mlflow.log_metrics(best_metrics)
        mlflow.log_dict(gate_details, "quality_gate.json")
        mlflow.log_artifact(str(candidate_path), artifact_path="model")
        mlflow.set_tag("promoted", str(passed).lower())

    if passed:
        manifest = {
            "model_version": model_version,
            "model_family": best_family,
            "model_path": str(candidate_path),
            "model_sha256": model_sha256,
            "trained_through": trained_through,
            "data_sha256": data_sha256,
            "dvc_rev": dvc_rev,
            "mlflow_run_id": run_id,
            "metrics": best_metrics,
            "promoted_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        (model_dir / "model_manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        history_path = model_dir / "model_history.json"
        history = []
        if history_path.exists():
            try:
                history = json.loads(history_path.read_text(encoding="utf-8"))
            except Exception:
                history = []
        history.append(manifest)
        history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

    return TrainingOutcome(
        success=True,
        promoted=passed,
        model_version=model_version,
        model_sha256=model_sha256,
        model_path=str(candidate_path),
        trained_through=trained_through,
        data_sha256=data_sha256,
        mlflow_run_id=run_id,
        metrics=best_metrics,
        gate_details=gate_details,
    )


def rollback_to_previous_model(model_dir: Path) -> dict[str, Any] | None:
    """Restore the previous promoted model manifest if available."""
    history_path = model_dir / "model_history.json"
    if not history_path.exists():
        return None
    history = json.loads(history_path.read_text(encoding="utf-8"))
    if len(history) < 2:
        return None
    previous = history[-2]
    if not Path(previous["model_path"]).exists():
        return None
    (model_dir / "model_manifest.json").write_text(
        json.dumps(previous, indent=2), encoding="utf-8"
    )
    return previous
