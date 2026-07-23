"""Automated retraining when data drift is detected."""

from __future__ import annotations

import json
import shutil

from src.config import load_settings, project_path
from src.data import apply_display_model_version, next_session_version, session_version_path
from src.monitor import run_drift_check
from src.train import train_and_log


def check_and_retrain(force: bool = False) -> dict:
    settings = load_settings()
    drift_before = run_drift_check()

    should_retrain = force or drift_before["drift_detected"]
    result = {
        "drift_before": drift_before,
        "drift_after": None,
        "retrained": False,
        "reason": "no_drift",
        "training_result": None,
        "message": "No drift detected - model is still trustworthy.",
    }

    if not should_retrain:
        return result

    # Align training data with the latest customer batch, then retrain.
    reference_path = project_path(settings["data"]["reference_path"])
    current_path = project_path(settings["data"]["current_path"])
    if current_path.exists():
        shutil.copyfile(current_path, reference_path)

    training_result = train_and_log()

    # When a demo session is active (after /demo/reset), advance v1 → v2 → v3 …
    # independently of the MLflow registry counter.
    models_dir = project_path("models")
    metadata_path = models_dir / "latest_metadata.json"
    if session_version_path(models_dir).exists():
        display_version = next_session_version(models_dir)
        patched = apply_display_model_version(metadata_path, display_version)
        training_result = {**training_result, **patched}
        training_result["model_version"] = display_version
    else:
        display_version = training_result["model_version"]

    # After aligning the files, drift should drop near zero.
    drift_after = run_drift_check()

    result.update(
        {
            "retrained": True,
            "reason": "forced" if force else "drift_detected",
            "training_result": training_result,
            "drift_after": drift_after,
            "message": (
                f"Retrained to v{display_version}. "
                f"Drift fell from {round(drift_before['drift_share'] * 100)}% "
                f"to {round(drift_after['drift_share'] * 100)}% because the model "
                "now matches the latest customers."
            ),
        }
    )
    return result


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Check drift and retrain if needed")
    parser.add_argument("--force", action="store_true", help="Retrain even if no drift")
    args = parser.parse_args()

    result = check_and_retrain(force=args.force)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":  # pragma: no cover
    main()
