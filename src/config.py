"""Load project settings from YAML + environment variables."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT_DIR / "config" / "settings.yaml"

load_dotenv(ROOT_DIR / ".env")


def load_settings() -> dict[str, Any]:
    with CONFIG_PATH.open("r", encoding="utf-8") as handle:
        settings = yaml.safe_load(handle)

    settings["mlflow"]["tracking_uri"] = os.getenv(
        "MLFLOW_TRACKING_URI",
        settings["mlflow"].get("local_tracking_uri", "file:./mlruns"),
    )
    settings["model_name"] = os.getenv("MODEL_NAME", settings["model_name"])
    settings["monitoring"]["drift_threshold"] = float(
        os.getenv("DRIFT_THRESHOLD", settings["monitoring"]["drift_threshold"])
    )
    return settings


def project_path(*parts: str) -> Path:
    return ROOT_DIR.joinpath(*parts)
