# MLOps Model Lifecycle Platform

An end-to-end machine learning operations platform for customer churn prediction. The system integrates model training, experiment tracking, model versioning, API-based inference, data drift monitoring, and automated retraining.

## Project Motivation

A machine learning model can satisfy development-time evaluation criteria and subsequently degrade when the production data distribution changes. A production ML system therefore requires reproducible training, artifact versioning, operational monitoring, deployment automation, and a controlled retraining process in addition to predictive performance.

This platform implements these lifecycle requirements for a customer churn classification use case.

## Demonstration

Walkthrough of the lifecycle UI (inference, drift synthesis, monitoring, and conditional retraining):

[End-to-End MLOps Demo: Train, Deploy, Detect Drift, Retrain](https://youtu.be/v9UdGIWS66Y)

## Functional Scope

- Generates a reproducible customer churn dataset.
- Trains a Random Forest classifier.
- Reports accuracy and weighted F1 score.
- Tracks experiments and model versions with MLflow.
- Serves churn predictions and probabilities through FastAPI.
- Provides lifecycle and dataset dashboards.
- Compares reference and incoming data with Evidently.
- Simulates changing production customer cohorts.
- Retrains and registers a new model version when drift is detected.
- Runs 31 automated tests with 100% source coverage.
- Builds and validates the application through GitHub Actions and Docker.

## Operational Workflow

```mermaid
flowchart LR
    A[Generate Customer Data] --> B[Reference Dataset]
    A --> C[Incoming Dataset]

    B --> D[Train Random Forest]
    D --> E[Evaluate Model]
    E --> F[Track Run in MLflow]
    F --> G[Register Model Version]
    G --> H[Serve with FastAPI]
    H --> I[Predict Churn Probability]

    B --> J[Data Drift Check]
    C --> J
    J --> K{Drift Above Threshold?}
    K -- No --> L[Continue Serving Model]
    K -- Yes --> M[Retrain on Incoming Data]
    M --> F
    M --> N[Update Reference Dataset]
    N --> J
```

## Lifecycle Semantics

1. `reference.csv` represents the data understood by the current model.
2. `current.csv` represents new production-like customer data.
3. Evidently compares the distributions of both datasets.
4. A drift percentage above the configured threshold indicates distributional misalignment between the model reference data and the incoming cohort.
5. Retraining uses the incoming cohort and registers a new MLflow model version.
6. Drift falls close to 0% after retraining because the reference data is aligned with the latest cohort.
7. A new customer wave can be simulated to repeat the lifecycle with a different drift percentage.

## Web Interfaces

The FastAPI application serves three interfaces:

- `/` - interactive model lifecycle dashboard;
- `/dataset` - dataset documentation and side-by-side drift comparison;
- `/docs` - OpenAPI and Swagger API documentation.

The Lifecycle dashboard supports:

- model status and version inspection;
- loyal and at-risk customer predictions;
- direct drift checks;
- production-cohort simulation;
- Evidently report access; and
- drift-based retraining.

The Dataset dashboard documents each feature and presents aggregate differences between incoming data and the model reference data before retraining.

## Data Specification

The platform generates 3,000 synthetic subscription customer records. The synthetic data design provides deterministic, reproducible experimentation without processing personal information.

Features include:

- customer tenure;
- monthly and total charges;
- contract type;
- support ticket count;
- average payment delay;
- number of subscribed services;
- technical support status;
- senior citizen status; and
- average monthly usage.

The target is `churned`:

- `0` represents customer retention;
- `1` represents customer churn.

The API returns both a predicted class and churn probability.

## System Architecture

```mermaid
flowchart TB
    UI[Lifecycle and Dataset Dashboards] --> API[FastAPI Service]
    API --> MODEL[Latest Model Artifact]
    API --> DATA[Reference and Incoming Data]
    API --> REPORTS[Evidently Reports]

    TRAIN[Training Pipeline] --> MODEL
    TRAIN --> MLFLOW[MLflow Tracking and Registry]
    MONITOR[Drift Monitor] --> REPORTS
    MONITOR --> RETRAIN[Retraining Pipeline]
    RETRAIN --> TRAIN

    MLFLOW --> POSTGRES[(PostgreSQL)]
    CI[GitHub Actions] --> TESTS[pytest and Docker Build]
```

## Software Dependencies

- Python 3.12
- pandas and NumPy
- scikit-learn
- MLflow
- FastAPI and Uvicorn
- Evidently
- PostgreSQL
- Docker and Docker Compose
- pytest and pytest-cov
- GitHub Actions

## Source Code Organization

```text
mlops-model-lifecycle-platform/
├── .github/workflows/ci.yml       # Continuous integration workflow
├── config/settings.yaml           # Training, data, API, MLflow, and drift settings
├── data/
│   ├── raw/                       # Complete generated dataset
│   └── processed/
│       ├── reference.csv          # Data understood by the current model
│       └── current.csv            # Incoming production-like data
├── models/
│   ├── latest_model.joblib        # Model served by the API
│   └── latest_metadata.json       # Metrics, run ID, and model version
├── reports/                       # Evidently HTML, JSON, and summary reports
├── scripts/
│   ├── generate_data.py           # Dataset generation
│   ├── run_pipeline.py            # Data, training, and monitoring pipeline
│   └── check_drift_and_retrain.py # Drift and retraining command
├── src/
│   ├── api/
│   │   ├── main.py                # FastAPI routes and application lifecycle
│   │   ├── dashboard.html         # Lifecycle dashboard
│   │   └── dataset.html           # Dataset comparison dashboard
│   ├── config.py                  # Configuration utilities
│   ├── data.py                    # Data generation and customer-wave simulation
│   ├── monitor.py                 # Evidently drift detection
│   ├── predict.py                 # Model loading and inference
│   ├── retrain.py                 # Automated retraining logic
│   └── train.py                   # Training, evaluation, and MLflow registration
├── tests/                         # Unit, integration, API, and failure-path tests
├── Dockerfile                     # FastAPI container image
├── Dockerfile.mlflow              # MLflow container image
├── docker-compose.yml             # API, MLflow, and PostgreSQL services
├── pytest.ini                     # Test and coverage requirements
└── requirements.txt               # Python dependencies
```

## Local Execution

```bash
make setup
source .venv/bin/activate
python scripts/run_pipeline.py
uvicorn src.api.main:app --reload --port 8000
```

Service endpoints:

- Lifecycle dashboard: `http://127.0.0.1:8000`
- Dataset dashboard: `http://127.0.0.1:8000/dataset`
- API documentation: `http://127.0.0.1:8000/docs`

The Uvicorn port may be changed if port 8000 is unavailable.

## REST API

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/` | Lifecycle dashboard |
| `GET` | `/dataset` | Dataset dashboard |
| `GET` | `/health` | Service and model health |
| `GET` | `/features` | Model input feature list |
| `POST` | `/predict` | Churn prediction and probability |
| `GET` | `/data/preview` | Dataset preview and aggregate statistics |
| `POST` | `/data/simulate-wave` | Generate a new incoming customer cohort |
| `GET` | `/monitor/drift` | Run data drift detection |
| `GET` | `/monitor/summary` | Return the latest drift result |
| `GET` | `/monitor/report` | Open the Evidently HTML report |
| `POST` | `/retrain` | Retrain when drift is detected |

## Experiment Tracking and Model Versioning

MLflow records:

- training parameters;
- accuracy and weighted F1 score;
- serialized model artifacts;
- experiment runs; and
- registered model versions.

The local MLflow interface can be started with:

```bash
mlflow ui --backend-store-uri ./mlruns --port 5001
```

## Verification and Test Coverage

```bash
pytest
```

The test suite covers data generation, model training, inference, API routes, monitoring, retraining, integration behavior, and failure paths.


## Containerized Execution

```bash
docker compose up --build
```

The Docker stack includes:

- FastAPI and dashboards on port 8000;
- MLflow on port 5001; and
- PostgreSQL on port 5432.

The MLflow service stores metadata in PostgreSQL and artifacts in a Docker volume.

## Continuous Integration Pipeline

GitHub Actions runs on pushes and pull requests to `main` or `master`.

The CI workflow:

1. installs Python 3.12 dependencies;
2. runs the full pytest suite;
3. enforces 100% source coverage; and
4. builds the Docker image.

## Configuration Management

`config/settings.yaml` defines:

- model and experiment names;
- dataset paths;
- Random Forest hyperparameters;
- test split and random state;
- drift threshold;
- report directory;
- API configuration; and
- MLflow tracking URIs.

Environment variables can override the tracking URI, model name, and drift threshold.
