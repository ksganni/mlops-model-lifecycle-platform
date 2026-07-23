"""Production prediction API with health + monitoring endpoints."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from src.config import load_settings, project_path
from src.data import FEATURE_COLUMNS, ensure_demo_baseline, reset_demo_state, simulate_new_customer_wave
from src.monitor import run_drift_check
from src.predict import load_model, predict_with_probability
from src.retrain import check_and_retrain

_model = None
_model_mtime: float | None = None


def _baseline_paths():
    settings = load_settings()
    return {
        "model_path": project_path("models", "latest_model.joblib"),
        "metadata_path": project_path("models", "latest_metadata.json"),
        "reference_path": project_path(settings["data"]["reference_path"]),
        "current_path": project_path(settings["data"]["current_path"]),
        "baseline_model_path": project_path("models", "baseline_model.joblib"),
        "baseline_metadata_path": project_path("models", "baseline_metadata.json"),
        "baseline_reference_path": project_path("data", "baseline_reference.csv"),
        "reports_dir": project_path(settings["monitoring"]["reports_dir"]),
    }


@asynccontextmanager
async def lifespan(_app: FastAPI):
    paths = _baseline_paths()
    if paths["model_path"].exists():
        ensure_demo_baseline(**{k: paths[k] for k in (
            "model_path",
            "metadata_path",
            "reference_path",
            "baseline_model_path",
            "baseline_metadata_path",
            "baseline_reference_path",
        )})
        get_model()
    yield


app = FastAPI(
    title="MLOps Model Lifecycle Platform",
    description="Customer churn prediction: Train → Track → Deploy → Monitor → Retrain",
    version="2.0.0",
    lifespan=lifespan,
)


class CustomerFeatures(BaseModel):
    tenure_months: float
    monthly_charges: float
    total_charges: float
    contract_type: float
    num_support_tickets: float
    payment_delay_days: float
    num_services: float
    has_tech_support: float
    is_senior: float
    avg_monthly_usage_gb: float


class PredictRequest(BaseModel):
    records: List[CustomerFeatures] = Field(..., min_length=1)


class PredictionItem(BaseModel):
    prediction: int
    churn_probability: float


class PredictResponse(BaseModel):
    results: List[PredictionItem]
    model_path: str


def get_model():
    """Load the model, refreshing automatically if the file changed (e.g. after retrain)."""
    global _model, _model_mtime
    model_path = project_path("models", "latest_model.joblib")
    mtime = model_path.stat().st_mtime if model_path.exists() else None
    if _model is None or mtime != _model_mtime:
        _model = load_model()
        _model_mtime = mtime
    return _model


DASHBOARD_PATH = Path(__file__).parent / "dashboard.html"
DATASET_PAGE_PATH = Path(__file__).parent / "dataset.html"


@app.get("/", response_class=HTMLResponse)
def root():
    return DASHBOARD_PATH.read_text(encoding="utf-8")


@app.get("/dataset", response_class=HTMLResponse)
def dataset_page():
    return DATASET_PAGE_PATH.read_text(encoding="utf-8")


@app.get("/data/preview")
def data_preview(which: str = "reference", limit: int = 50):
    settings = load_settings()
    path_keys = {"reference": "reference_path", "current": "current_path", "raw": "raw_path"}
    if which not in path_keys:
        raise HTTPException(status_code=400, detail="which must be one of: reference, current, raw")

    path = project_path(settings["data"][path_keys[which]])
    if not path.exists():
        raise HTTPException(status_code=404, detail="Dataset not generated yet. Run: python scripts/generate_data.py")

    frame = pd.read_csv(path)
    limit = max(1, min(limit, 200))
    stats = {
        "rows": int(len(frame)),
        "churn_rate": round(float(frame["churned"].mean()), 4),
        "avg_tenure_months": round(float(frame["tenure_months"].mean()), 1),
        "avg_monthly_charges": round(float(frame["monthly_charges"].mean()), 2),
        "avg_support_tickets": round(float(frame["num_support_tickets"].mean()), 2),
        "avg_payment_delay_days": round(float(frame["payment_delay_days"].mean()), 1),
    }
    return {
        "which": which,
        "columns": list(frame.columns),
        "rows": json.loads(frame.head(limit).to_json(orient="values")),
        "stats": stats,
    }


@app.get("/monitor/report")
def monitor_report():
    report_path = project_path("reports", "latest_drift_report.html")
    if not report_path.exists():
        raise HTTPException(status_code=404, detail="No drift report yet. Run a drift check first.")
    return FileResponse(report_path, media_type="text/html")


@app.get("/health")
def health():
    model_path = project_path("models", "latest_model.joblib")
    metadata_path = project_path("models", "latest_metadata.json")
    metadata = {}
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    return {
        "status": "ok" if model_path.exists() else "model_missing",
        "model_loaded": _model is not None,
        "model_exists": model_path.exists(),
        "metadata": metadata,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest):
    try:
        model = get_model()
        records = [item.model_dump() for item in payload.records]
        results = predict_with_probability(records, model=model)
        return PredictResponse(
            results=results,
            model_path=str(project_path("models", "latest_model.joblib")),
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/features")
def features():
    return {"features": FEATURE_COLUMNS}


@app.post("/data/simulate-wave")
def simulate_wave(drift_strength: float | None = None):
    """Create a new incoming-customer file with a random shift so drift % changes."""
    try:
        settings = load_settings()
        return simulate_new_customer_wave(
            reference_path=project_path(settings["data"]["reference_path"]),
            current_path=project_path(settings["data"]["current_path"]),
            drift_strength=drift_strength,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/demo/reset")
def demo_reset():
    """Restore model version 1 and aligned cohorts for a clean UI session."""
    global _model, _model_mtime
    try:
        result = reset_demo_state(**_baseline_paths())
        _model = None
        _model_mtime = None
        if project_path("models", "latest_model.joblib").exists():
            get_model()
        return result
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/monitor/drift")
def monitor_drift():
    try:
        return run_drift_check()
    except Exception as exc:  # noqa: BLE001 - surface useful API errors
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/retrain")
def retrain(force: bool = False):
    try:
        result = check_and_retrain(force=force)
        global _model, _model_mtime
        if result["retrained"]:
            _model = None
            _model_mtime = None
            get_model()
        return result
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/monitor/summary")
def monitor_summary():
    summary_path = project_path("reports", "latest_drift_summary.json")
    if not summary_path.exists():
        raise HTTPException(status_code=404, detail="No drift summary yet. Call /monitor/drift first.")
    return json.loads(summary_path.read_text(encoding="utf-8"))


def create_app() -> FastAPI:
    return app
