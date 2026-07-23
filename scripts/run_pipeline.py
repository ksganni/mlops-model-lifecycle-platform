"""One-command pipeline: generate data → train → drift check."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_settings, project_path
from src.data import save_datasets
from src.monitor import run_drift_check
from src.train import train_and_log


def main() -> None:
    settings = load_settings()

    print("1) Generating data...")
    counts = save_datasets(
        raw_path=project_path(settings["data"]["raw_path"]),
        reference_path=project_path(settings["data"]["reference_path"]),
        current_path=project_path(settings["data"]["current_path"]),
    )
    print(json.dumps(counts, indent=2))

    print("2) Training model + logging to MLflow...")
    training = train_and_log()
    print(json.dumps(training, indent=2))

    print("3) Running drift detection...")
    drift = run_drift_check()
    print(json.dumps(drift, indent=2))

    print("Pipeline finished. Start API with:")
    print("  uvicorn src.api.main:app --reload --port 8000")


if __name__ == "__main__":
    main()
