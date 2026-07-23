import json

from fastapi.testclient import TestClient

from src.api.main import app
from src.config import load_settings, project_path
from src.data import FEATURE_COLUMNS, save_datasets
from src.train import train_and_log

SAMPLE_CUSTOMER = {
    "tenure_months": 60,
    "monthly_charges": 45.0,
    "total_charges": 2700.0,
    "contract_type": 2,
    "num_support_tickets": 0,
    "payment_delay_days": 0.0,
    "num_services": 5,
    "has_tech_support": 1,
    "is_senior": 0,
    "avg_monthly_usage_gb": 190.0,
}


def _prepare_model(monkeypatch, tmp_path):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"file:{tmp_path / 'mlruns'}")
    settings = load_settings()
    save_datasets(
        raw_path=project_path(settings["data"]["raw_path"]),
        reference_path=project_path(settings["data"]["reference_path"]),
        current_path=project_path(settings["data"]["current_path"]),
    )
    train_and_log()


def test_health_and_predict(monkeypatch, tmp_path):
    _prepare_model(monkeypatch, tmp_path)
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["model_exists"] is True

    response = client.post("/predict", json={"records": [SAMPLE_CUSTOMER]})
    assert response.status_code == 200
    body = response.json()
    item = body["results"][0]
    assert item["prediction"] in [0, 1]
    assert 0.0 <= item["churn_probability"] <= 1.0


def test_dashboard_served():
    client = TestClient(app)
    response = client.get("/")
    assert response.status_code == 200
    assert "Customer Churn" in response.text
    assert "Synthesize incoming cohort" in response.text
    assert "Reset demonstration session" in response.text


def test_demo_reset_restores_version_one(monkeypatch, tmp_path):
    _prepare_model(monkeypatch, tmp_path)
    client = TestClient(app)

    # Simulate a later registry version written by retraining.
    meta_path = project_path("models", "latest_metadata.json")
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    metadata["model_version"] = 11
    meta_path.write_text(json.dumps(metadata), encoding="utf-8")

    reports_dir = project_path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)
    stale_html = reports_dir / "latest_drift_report.html"
    stale_json = reports_dir / "latest_drift_summary.json"
    stamped = reports_dir / "drift_report_20260101T000000.html"
    stale_html.write_text("<html>stale</html>", encoding="utf-8")
    stale_json.write_text("{}", encoding="utf-8")
    stamped.write_text("<html>stamped</html>", encoding="utf-8")

    reset = client.post("/demo/reset")
    assert reset.status_code == 200
    assert reset.json()["model_version"] == 1
    assert reset.json()["cleared_reports"] >= 3
    assert not stale_html.exists()
    assert not stale_json.exists()
    assert not stamped.exists()

    health = client.get("/health")
    assert health.json()["metadata"]["model_version"] == 1

    # Session versions advance independently of the MLflow registry counter.
    retrain = client.post("/retrain?force=true")
    assert retrain.status_code == 200
    assert retrain.json()["retrained"] is True
    assert retrain.json()["training_result"]["model_version"] == 2
    assert client.get("/health").json()["metadata"]["model_version"] == 2


def test_features_endpoint():
    client = TestClient(app)
    response = client.get("/features")
    assert response.status_code == 200
    assert response.json()["features"] == FEATURE_COLUMNS
