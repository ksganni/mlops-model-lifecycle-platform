"""Monitor predictions and detect data drift with Evidently."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from evidently import ColumnMapping
from evidently.metric_preset import DataDriftPreset
from evidently.report import Report

from src.config import load_settings, project_path
from src.data import FEATURE_COLUMNS, TARGET_COLUMN


def run_drift_check(
    reference_path: Path | None = None,
    current_path: Path | None = None,
) -> dict:
    settings = load_settings()
    reference_path = reference_path or project_path(settings["data"]["reference_path"])
    current_path = current_path or project_path(settings["data"]["current_path"])
    reports_dir = project_path(settings["monitoring"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    reference = pd.read_csv(reference_path)
    current = pd.read_csv(current_path)

    column_mapping = ColumnMapping(
        target=TARGET_COLUMN,
        numerical_features=FEATURE_COLUMNS,
    )

    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=reference, current_data=current, column_mapping=column_mapping)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    html_path = reports_dir / f"drift_report_{stamp}.html"
    json_path = reports_dir / f"drift_report_{stamp}.json"
    latest_html = reports_dir / "latest_drift_report.html"
    latest_json = reports_dir / "latest_drift_report.json"

    report.save_html(str(html_path))
    report.save_json(str(json_path))
    report.save_html(str(latest_html))
    report.save_json(str(latest_json))

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    drift_share = _extract_drift_share(payload)
    threshold = float(settings["monitoring"]["drift_threshold"])
    drifted = drift_share >= threshold

    summary = {
        "drift_share": drift_share,
        "threshold": threshold,
        "drift_detected": drifted,
        "html_report": str(latest_html),
        "json_report": str(latest_json),
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }
    (reports_dir / "latest_drift_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _extract_drift_share(payload: dict) -> float:
    """Read Evidently's dataset drift share from the JSON report."""
    try:
        metrics = payload.get("metrics") or []
        for metric in metrics:
            result = metric.get("result", {})
            if "share_of_drifted_columns" in result:
                return float(result["share_of_drifted_columns"])
    except (TypeError, ValueError, AttributeError):
        pass

    # Fallback: count drifted columns if present.
    drifted_count = 0
    total = 0
    for metric in payload.get("metrics") or []:
        if not isinstance(metric, dict):
            continue
        columns = metric.get("result", {}).get("drift_by_columns", {})
        if isinstance(columns, dict) and columns:
            total = len(columns)
            drifted_count = sum(1 for item in columns.values() if item.get("drift_detected"))
            break
    if total == 0:
        return 0.0
    return drifted_count / total


def main() -> None:
    summary = run_drift_check()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":  # pragma: no cover
    main()
