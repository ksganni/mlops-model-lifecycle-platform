import json

from src.config import load_settings, project_path
from src.data import save_datasets
from src.predict import load_model, predict_records, predict_with_probability
from src.train import train_and_log

SAMPLE_CUSTOMER = {
    "tenure_months": 3,
    "monthly_charges": 98.0,
    "total_charges": 294.0,
    "contract_type": 0,
    "num_support_tickets": 6,
    "payment_delay_days": 14.0,
    "num_services": 1,
    "has_tech_support": 0,
    "is_senior": 0,
    "avg_monthly_usage_gb": 45.0,
}


def test_train_and_predict(monkeypatch, tmp_path):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"file:{tmp_path / 'mlruns'}")

    settings = load_settings()
    save_datasets(
        raw_path=project_path(settings["data"]["raw_path"]),
        reference_path=project_path(settings["data"]["reference_path"]),
        current_path=project_path(settings["data"]["current_path"]),
    )

    result = train_and_log()

    assert result["accuracy"] > 0.7
    assert project_path("models", "latest_model.joblib").exists()

    metadata = json.loads(project_path("models", "latest_metadata.json").read_text(encoding="utf-8"))
    assert "run_id" in metadata

    model = load_model()
    preds = predict_records([SAMPLE_CUSTOMER], model=model)
    assert len(preds) == 1
    assert preds[0] in {0, 1}

    results = predict_with_probability([SAMPLE_CUSTOMER], model=model)
    assert 0.0 <= results[0]["churn_probability"] <= 1.0
