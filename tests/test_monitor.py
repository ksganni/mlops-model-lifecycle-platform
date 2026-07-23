from src.config import load_settings, project_path
from src.data import save_datasets
from src.monitor import run_drift_check


def test_drift_detection_finds_shift():
    settings = load_settings()
    save_datasets(
        raw_path=project_path(settings["data"]["raw_path"]),
        reference_path=project_path(settings["data"]["reference_path"]),
        current_path=project_path(settings["data"]["current_path"]),
    )

    summary = run_drift_check()
    assert "drift_share" in summary
    assert summary["drift_detected"] is True
    assert project_path("reports", "latest_drift_report.html").exists()
