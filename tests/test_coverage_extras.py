"""Coverage-focused tests for the API surface and retrain loop."""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from src.api.main import app, create_app
from src.config import load_settings, project_path
from src.data import (
    apply_display_model_version,
    ensure_demo_baseline,
    get_session_version,
    load_training_frame,
    next_session_version,
    save_datasets,
    session_version_path,
    simulate_new_customer_wave,
)
from src.monitor import _extract_drift_share, main as monitor_main, run_drift_check
from src.predict import load_model, predict_records, predict_with_probability
from src.retrain import check_and_retrain, main as retrain_main
from src.train import _resolve_tracking_uri, main as train_main, train_and_log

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


@pytest.fixture()
def prepared(monkeypatch, tmp_path):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"file:{tmp_path / 'mlruns'}")
    settings = load_settings()
    save_datasets(
        raw_path=project_path(settings["data"]["raw_path"]),
        reference_path=project_path(settings["data"]["reference_path"]),
        current_path=project_path(settings["data"]["current_path"]),
        drift_strength=2.0,
        seed=11,
    )
    train_and_log()
    return TestClient(app)


def test_monitor_report_missing(tmp_path, monkeypatch):
    monkeypatch.setattr("src.api.main.project_path", lambda *parts: tmp_path.joinpath(*parts))
    assert TestClient(app).get("/monitor/report").status_code == 404


def test_health_without_metadata(tmp_path, monkeypatch):
    model = tmp_path / "models" / "latest_model.joblib"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"x")
    monkeypatch.setattr(
        "src.api.main.project_path",
        lambda *parts: tmp_path.joinpath(*parts),
    )
    # Don't actually load the fake joblib.
    monkeypatch.setattr("src.api.main._model", "already-loaded")
    monkeypatch.setattr("src.api.main._model_mtime", 1.0)
    response = TestClient(app).get("/health")
    assert response.status_code == 200
    assert response.json()["metadata"] == {}


def test_lifespan_loads_existing_model():
    import asyncio

    from src.api.main import lifespan

    async def _run():
        async with lifespan(app):
            return True

    assert asyncio.run(_run()) is True


def test_lifespan_without_model(tmp_path, monkeypatch):
    import asyncio

    from src.api.main import lifespan

    monkeypatch.setattr("src.api.main.project_path", lambda *parts: tmp_path.joinpath(*parts))

    async def _run():
        async with lifespan(app):
            return True

    assert asyncio.run(_run()) is True


def test_create_app_returns_app():
    assert create_app() is app


def test_dataset_page_and_preview(prepared):
    client = prepared
    page = client.get("/dataset")
    assert page.status_code == 200
    assert "The Dataset" in page.text

    preview = client.get("/data/preview?which=reference&limit=5")
    assert preview.status_code == 200
    body = preview.json()
    assert body["stats"]["rows"] > 0
    assert len(body["rows"]) <= 5

    bad = client.get("/data/preview?which=nope")
    assert bad.status_code == 400


def test_monitor_report_and_summary(prepared):
    client = prepared
    assert client.get("/monitor/report").status_code in {200, 404}

    drift = client.get("/monitor/drift")
    assert drift.status_code == 200
    assert "drift_share" in drift.json()

    assert client.get("/monitor/report").status_code == 200
    summary = client.get("/monitor/summary")
    assert summary.status_code == 200
    assert summary.json()["drift_detected"] is True


def test_simulate_wave_changes_current_file(prepared):
    client = prepared
    settings = load_settings()
    current_path = project_path(settings["data"]["current_path"])
    before = current_path.read_text(encoding="utf-8")

    response = client.post("/data/simulate-wave?drift_strength=2.5")
    assert response.status_code == 200
    assert response.json()["drift_strength"] == 2.5
    assert current_path.read_text(encoding="utf-8") != before


def test_retrain_endpoint_paths(prepared, monkeypatch):
    client = prepared

    monkeypatch.setattr(
        "src.api.main.check_and_retrain",
        lambda force=False: {
            "retrained": False,
            "reason": "no_drift",
            "drift_before": {"drift_share": 0.0, "drift_detected": False},
            "message": "No drift",
        },
    )
    no_drift = client.post("/retrain")
    assert no_drift.status_code == 200
    assert no_drift.json()["retrained"] is False

    monkeypatch.setattr(
        "src.api.main.check_and_retrain",
        lambda force=False: {
            "retrained": True,
            "reason": "forced",
            "training_result": {"model_version": 99, "accuracy": 0.9},
            "drift_before": {"drift_share": 0.5, "drift_detected": True},
            "drift_after": {"drift_share": 0.0, "drift_detected": False},
        },
    )
    ok = client.post("/retrain?force=true")
    assert ok.status_code == 200
    assert ok.json()["retrained"] is True


def test_predict_error_paths(prepared):
    client = prepared
    bad = client.post("/predict", json={"records": [{"tenure_months": 1}]})
    assert bad.status_code == 422

    def raise_value_error(*_args, **_kwargs):
        raise ValueError("bad features")

    with patch("src.api.main.predict_with_probability", raise_value_error):
        response = client.post("/predict", json={"records": [SAMPLE_CUSTOMER]})
        assert response.status_code == 400


def test_predict_missing_model_returns_503():
    def missing_model():
        raise FileNotFoundError("no model")

    with patch("src.api.main.get_model", missing_model):
        client = TestClient(app)
        response = client.post("/predict", json={"records": [SAMPLE_CUSTOMER]})
        assert response.status_code == 503


def test_monitor_drift_error(monkeypatch):
    monkeypatch.setattr("src.api.main.run_drift_check", lambda: (_ for _ in ()).throw(RuntimeError("down")))
    assert TestClient(app).get("/monitor/drift").status_code == 500


def test_retrain_error(monkeypatch):
    monkeypatch.setattr(
        "src.api.main.check_and_retrain",
        lambda force=False: (_ for _ in ()).throw(RuntimeError("train failed")),
    )
    assert TestClient(app).post("/retrain").status_code == 500


def test_monitor_summary_missing(tmp_path, monkeypatch):
    monkeypatch.setattr("src.api.main.project_path", lambda *parts: tmp_path.joinpath(*parts))
    assert TestClient(app).get("/monitor/summary").status_code == 404


def test_data_preview_missing_file(tmp_path, monkeypatch):
    monkeypatch.setattr("src.api.main.project_path", lambda *parts: tmp_path.joinpath(*parts))
    monkeypatch.setattr(
        "src.api.main.load_settings",
        lambda: {
            "data": {
                "reference_path": "missing.csv",
                "current_path": "missing.csv",
                "raw_path": "missing.csv",
            }
        },
    )
    assert TestClient(app).get("/data/preview?which=raw").status_code == 404


def test_demo_reset_missing_model(tmp_path, monkeypatch):
    monkeypatch.setattr("src.api.main.project_path", lambda *parts: tmp_path.joinpath(*parts))
    monkeypatch.setattr(
        "src.api.main.load_settings",
        lambda: {
            "data": {
                "reference_path": "ref.csv",
                "current_path": "cur.csv",
            },
            "monitoring": {"reports_dir": "reports"},
        },
    )
    assert TestClient(app).post("/demo/reset").status_code == 404


def test_simulate_wave_missing_reference(tmp_path, monkeypatch):
    monkeypatch.setattr("src.api.main.project_path", lambda *parts: tmp_path.joinpath(*parts))
    monkeypatch.setattr(
        "src.api.main.load_settings",
        lambda: {"data": {"reference_path": "ref.csv", "current_path": "cur.csv"}},
    )
    assert TestClient(app).post("/data/simulate-wave").status_code == 404


def test_extract_drift_share_fallbacks():
    assert _extract_drift_share({"metrics": []}) == 0.0
    assert _extract_drift_share({"metrics": None}) == 0.0
    assert (
        _extract_drift_share(
            {
                "metrics": [
                    {
                        "result": {
                            "drift_by_columns": {
                                "a": {"drift_detected": True},
                                "b": {"drift_detected": False},
                            }
                        }
                    }
                ]
            }
        )
        == 0.5
    )
    assert (
        _extract_drift_share({"metrics": [{"result": {"share_of_drifted_columns": 0.3}}]})
        == 0.3
    )
    # Non-numeric share triggers the except path, then falls back to 0.
    assert _extract_drift_share({"metrics": [{"result": {"share_of_drifted_columns": "bad"}}]}) == 0.0
    # Non-dict metric entries are skipped in the fallback loop.
    assert _extract_drift_share({"metrics": ["skip-me", {"result": {"drift_by_columns": {}}}]}) == 0.0


def test_predict_helpers_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "nope.joblib")
    with pytest.raises(ValueError):
        predict_records([{"tenure_months": 1}])
    with pytest.raises(ValueError):
        predict_with_probability([{"tenure_months": 1}])


def test_train_resolve_uri_success_and_missing_data(monkeypatch, tmp_path):
    assert _resolve_tracking_uri({"mlflow": {"tracking_uri": "file:./mlruns"}}) == "file:./mlruns"

    class FakeClient:
        def __init__(self, tracking_uri):
            self.tracking_uri = tracking_uri

        def search_experiments(self, max_results=1):
            return []

    monkeypatch.setattr("mlflow.tracking.MlflowClient", FakeClient)
    assert (
        _resolve_tracking_uri({"mlflow": {"tracking_uri": "http://localhost:5001"}})
        == "http://localhost:5001"
    )

    class BrokenClient(FakeClient):
        def search_experiments(self, max_results=1):
            raise ConnectionError("down")

    monkeypatch.setattr("mlflow.tracking.MlflowClient", BrokenClient)
    uri = _resolve_tracking_uri(
        {"mlflow": {"tracking_uri": "http://localhost:5999", "local_tracking_uri": "file:./fallback"}}
    )
    assert uri == "file:./fallback"

    monkeypatch.setattr("src.train.project_path", lambda *parts: tmp_path.joinpath(*parts))
    monkeypatch.setattr(
        "src.train.load_settings",
        lambda: {
            "data": {"reference_path": "missing.csv"},
            "training": {},
            "mlflow": {"tracking_uri": "file:./mlruns"},
            "experiment_name": "x",
            "model_name": "y",
        },
    )
    with pytest.raises(FileNotFoundError):
        train_and_log()


def test_check_and_retrain_no_drift_and_force(monkeypatch, tmp_path):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"file:{tmp_path / 'mlruns'}")
    settings = load_settings()
    save_datasets(
        raw_path=project_path(settings["data"]["raw_path"]),
        reference_path=project_path(settings["data"]["reference_path"]),
        current_path=project_path(settings["data"]["current_path"]),
        drift_strength=0.05,
        seed=3,
    )
    monkeypatch.setattr(
        "src.retrain.run_drift_check",
        lambda: {"drift_share": 0.01, "drift_detected": False, "threshold": 0.2},
    )
    assert check_and_retrain(force=False)["retrained"] is False

    calls = {"n": 0}

    def fake_drift():
        calls["n"] += 1
        if calls["n"] == 1:
            return {"drift_share": 0.01, "drift_detected": False, "threshold": 0.2}
        return {"drift_share": 0.0, "drift_detected": False, "threshold": 0.2}

    monkeypatch.setattr("src.retrain.run_drift_check", fake_drift)
    monkeypatch.setattr("src.retrain.train_and_log", lambda: {"model_version": 7, "accuracy": 0.88})

    # No session file → keep the registry version from training.
    session = session_version_path(project_path("models"))
    if session.exists():
        session.unlink()
    forced = check_and_retrain(force=True)
    assert forced["retrained"] is True
    assert forced["drift_after"]["drift_share"] == 0.0
    assert forced["training_result"]["model_version"] == 7


def test_session_version_helpers_and_baseline_capture(tmp_path):
    assert get_session_version(tmp_path) == 1
    assert next_session_version(tmp_path) == 2
    assert get_session_version(tmp_path) == 2

    meta_path = tmp_path / "latest_metadata.json"
    apply_display_model_version(meta_path, 3)
    assert json.loads(meta_path.read_text(encoding="utf-8"))["model_version"] == 3

    model = tmp_path / "latest_model.joblib"
    model.write_bytes(b"model-bytes")
    source_meta = tmp_path / "source_meta.json"
    source_meta.write_text('{"model_name": "demo", "model_version": 9}', encoding="utf-8")
    reference = tmp_path / "reference.csv"
    reference.write_text("tenure_months\n1\n", encoding="utf-8")
    baseline_model = tmp_path / "baseline_model.joblib"
    baseline_meta = tmp_path / "baseline_metadata.json"
    baseline_ref = tmp_path / "baseline_reference.csv"

    assert (
        ensure_demo_baseline(
            model_path=model,
            metadata_path=source_meta,
            reference_path=reference,
            baseline_model_path=baseline_model,
            baseline_metadata_path=baseline_meta,
            baseline_reference_path=baseline_ref,
        )
        is True
    )
    assert baseline_model.exists()
    assert baseline_ref.exists()
    assert json.loads(baseline_meta.read_text(encoding="utf-8"))["model_version"] == 1
    # Second call is a no-op once the baseline exists.
    assert (
        ensure_demo_baseline(
            model_path=model,
            metadata_path=source_meta,
            reference_path=reference,
            baseline_model_path=baseline_model,
            baseline_metadata_path=baseline_meta,
            baseline_reference_path=baseline_ref,
        )
        is True
    )


def test_cli_mains(monkeypatch, capsys):
    monkeypatch.setattr("src.train.train_and_log", lambda: {"ok": True})
    train_main()
    assert "Training complete" in capsys.readouterr().out

    monkeypatch.setattr(
        "src.retrain.check_and_retrain",
        lambda force=False: {"retrained": False, "reason": "no_drift"},
    )
    monkeypatch.setattr("sys.argv", ["retrain"])
    retrain_main()
    assert "no_drift" in capsys.readouterr().out

    monkeypatch.setattr(
        "src.monitor.run_drift_check",
        lambda: {"drift_share": 0.4, "drift_detected": True},
    )
    monitor_main()
    assert "0.4" in capsys.readouterr().out


def test_load_training_frame_missing_columns(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("tenure_months,churned\n1,0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Missing required columns"):
        load_training_frame(bad)


def test_simulate_wave_changes_drift_percentage():
    settings = load_settings()
    reference = project_path(settings["data"]["reference_path"])
    current = project_path(settings["data"]["current_path"])
    save_datasets(
        raw_path=project_path(settings["data"]["raw_path"]),
        reference_path=reference,
        current_path=current,
        drift_strength=0.9,
        seed=1,
    )
    first = run_drift_check()["drift_share"]
    simulate_new_customer_wave(reference, current, drift_strength=2.8, seed=99)
    second = run_drift_check()["drift_share"]
    assert 0.0 <= first <= 1.0
    assert 0.0 <= second <= 1.0
    assert first != second
