"""Train a model, log it to MLflow, and save a local copy for the API."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import load_settings, project_path
from src.data import load_training_frame, split_features_target


def _resolve_tracking_uri(settings: dict) -> str:
    """Use the configured tracking server, or fall back to local files."""
    configured = settings["mlflow"]["tracking_uri"]
    local_fallback = settings["mlflow"].get("local_tracking_uri", "file:./mlruns")

    if configured.startswith("file:"):
        return configured

    try:
        from mlflow.tracking import MlflowClient

        client = MlflowClient(tracking_uri=configured)
        client.search_experiments(max_results=1)
        return configured
    except Exception:
        print(f"MLflow server not reachable at {configured}. Using {local_fallback}")
        return local_fallback


def build_model(n_estimators: int, max_depth: int, random_state: int) -> Pipeline:
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    random_state=random_state,
                ),
            ),
        ]
    )


def train_and_log() -> dict:
    settings = load_settings()
    data_path = project_path(settings["data"]["reference_path"])
    if not data_path.exists():
        raise FileNotFoundError(
            f"Training data not found at {data_path}. Run: python scripts/generate_data.py"
        )

    frame = load_training_frame(data_path)
    features, target = split_features_target(frame)

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=settings["training"]["test_size"],
        random_state=settings["training"]["random_state"],
        stratify=target,
    )

    model = build_model(
        n_estimators=settings["training"]["n_estimators"],
        max_depth=settings["training"]["max_depth"],
        random_state=settings["training"]["random_state"],
    )

    tracking_uri = _resolve_tracking_uri(settings)
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(settings["experiment_name"])

    with mlflow.start_run(run_name="random-forest-train") as run:
        model.fit(x_train, y_train)
        predictions = model.predict(x_test)

        accuracy = float(accuracy_score(y_test, predictions))
        f1 = float(f1_score(y_test, predictions, average="weighted"))

        mlflow.log_params(
            {
                "n_estimators": settings["training"]["n_estimators"],
                "max_depth": settings["training"]["max_depth"],
                "test_size": settings["training"]["test_size"],
            }
        )
        mlflow.log_metrics({"accuracy": accuracy, "f1_weighted": f1})
        mlflow.sklearn.log_model(model, artifact_path="model")

        model_name = settings["model_name"]
        model_uri = f"runs:/{run.info.run_id}/model"
        registered = mlflow.register_model(model_uri, model_name)

        models_dir = project_path("models")
        models_dir.mkdir(parents=True, exist_ok=True)
        local_model_path = models_dir / "latest_model.joblib"
        joblib.dump(model, local_model_path)

        metadata = {
            "run_id": run.info.run_id,
            "model_name": model_name,
            "model_version": registered.version,
            "registry_version": registered.version,
            "accuracy": accuracy,
            "f1_weighted": f1,
            "local_model_path": str(local_model_path),
            "tracking_uri": tracking_uri,
        }
        (models_dir / "latest_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return metadata


def main() -> None:
    result = train_and_log()
    print("Training complete.")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":  # pragma: no cover
    main()
