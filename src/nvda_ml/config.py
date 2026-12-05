"""Runtime configuration and frozen policy constants."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


@dataclass(frozen=True)
class FrozenPolicy:
    """Frozen drift, retraining, and quality-gate thresholds (inspectable in code)."""

    # Feature & performance drift thresholds
    drift_psi_threshold: float = 0.25
    drift_window: int = 30
    drift_min_baseline_rows: int = 120
    drift_acc_min: float = 0.45
    drift_min_matured_labels: int = 20

    # Retraining & promotion gate thresholds
    min_retrain_rows: int = 250
    min_eval_samples: int = 60
    max_brier_score: float = 0.265
    min_balanced_accuracy: float = 0.49
    max_brier_regression_vs_incumbent: float = 0.015

    # Severe drift abstention threshold (DRIFT_UNSAFE)
    severe_psi_abstention_threshold: float = 1.5


FROZEN_POLICY = FrozenPolicy()


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Preserve exact ROLL_NO string casing and leading zeroes
    roll_no: str = Field(default="23i-0738", alias="ROLL_NO")
    data_mode: Literal["offline", "replay"] = Field(default="offline", alias="DATA_MODE")
    dataset_path: Path = Field(default=Path("/data/nvda.csv"), alias="DATASET_PATH")

    market_api_url: str = Field(default="", alias="MARKET_API_URL")
    market_api_token: str = Field(default="", alias="MARKET_API_TOKEN")
    session_id: str = Field(default="", alias="SESSION_ID")

    poll_seconds: int = Field(default=5, ge=1, alias="POLL_SECONDS")
    bars_limit: int = Field(default=750, ge=1, le=1500, alias="BARS_LIMIT")
    evidence_path: Path = Field(default=Path("evidence"), alias="EVIDENCE_PATH")
    model_dir: Path = Field(default=Path("evidence/models"), alias="MODEL_DIR")

    mlflow_tracking_uri: str = Field(default="sqlite:///mlflow.db", alias="MLFLOW_TRACKING_URI")
    slack_webhook_url: str = Field(default="", alias="SLACK_WEBHOOK_URL")

    def validate_mode_requirements(self) -> None:
        """Validate required credentials for replay mode; offline mode requires none."""
        if not self.roll_no or not self.roll_no.strip():
            raise ValueError("ROLL_NO must be a non-empty string")
        if self.data_mode == "replay":
            missing = []
            if not self.market_api_url.strip():
                missing.append("MARKET_API_URL")
            if not self.market_api_token.strip():
                missing.append("MARKET_API_TOKEN")
            if not self.session_id.strip():
                missing.append("SESSION_ID")
            if missing:
                raise ValueError(
                    f"DATA_MODE=replay requires environment variables: {', '.join(missing)}"
                )
