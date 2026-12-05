#!/usr/bin/env python3
"""Offline/replay CLI training entrypoint."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

# Allow running directly without editable install
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nvda_ml.config import Settings
from nvda_ml.training import train_and_maybe_promote
from nvda_ml.validation import validate_bars


def main() -> None:
    parser = argparse.ArgumentParser(description="Train NVDA direction classifier.")
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--mlflow-uri", type=str, default=None)
    parser.add_argument("--dvc-rev", type=str, default="local")
    parser.add_argument("--bootstrap", action="store_true")
    args = parser.parse_args()

    cfg = Settings()
    dataset_path = args.dataset or cfg.dataset_path
    if not dataset_path.exists() and Path("data/nvda.csv").exists():
        dataset_path = Path("data/nvda.csv")

    model_dir = args.model_dir or cfg.model_dir
    if str(model_dir).startswith("/evidence") and not Path("/evidence").exists():
        model_dir = Path("evidence/models")

    mlflow_uri = args.mlflow_uri or cfg.mlflow_tracking_uri

    df = pd.read_csv(dataset_path)
    bars = df.to_dict(orient="records")
    val = validate_bars(bars)
    if not val.valid or val.df is None or val.data_sha256 is None:
        raise SystemExit(f"Dataset validation failed: {val.reason}")

    outcome = train_and_maybe_promote(
        df=val.df,
        data_sha256=val.data_sha256,
        model_dir=model_dir,
        mlflow_tracking_uri=mlflow_uri,
        dvc_rev=args.dvc_rev,
        force_promote_if_no_incumbent=args.bootstrap,
    )
    print(
        json.dumps(
            {
                "success": outcome.success,
                "promoted": outcome.promoted,
                "model_version": outcome.model_version,
                "model_sha256": outcome.model_sha256,
                "trained_through": outcome.trained_through,
                "data_sha256": outcome.data_sha256,
                "mlflow_run_id": outcome.mlflow_run_id,
                "metrics": outcome.metrics,
                "gate_details": outcome.gate_details,
                "error": outcome.error,
            },
            indent=2,
        )
    )
    if not outcome.success:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
