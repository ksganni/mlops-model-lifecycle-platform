"""Generate and load a synthetic customer-churn dataset.

The data simulates a subscription business (telecom/SaaS style):
each row is one customer, and the target says whether they churned
(cancelled their subscription) or stayed.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

FEATURE_COLUMNS = [
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "contract_type",
    "num_support_tickets",
    "payment_delay_days",
    "num_services",
    "has_tech_support",
    "is_senior",
    "avg_monthly_usage_gb",
]
TARGET_COLUMN = "churned"

N_CUSTOMERS = 3000


def make_churn_dataframe(n_customers: int = N_CUSTOMERS, seed: int = 42) -> pd.DataFrame:
    """Create a realistic-looking churn dataset with a learnable signal."""
    rng = np.random.default_rng(seed)

    tenure = rng.integers(1, 73, size=n_customers)
    contract = rng.choice([0, 1, 2], size=n_customers, p=[0.55, 0.25, 0.20])
    monthly = np.round(rng.uniform(20, 120, size=n_customers), 2)
    total = np.round(tenure * monthly * rng.uniform(0.9, 1.1, size=n_customers), 2)
    tickets = rng.poisson(1.2, size=n_customers)
    delay = np.clip(rng.normal(2, 4, size=n_customers), 0, 30).round(1)
    services = rng.integers(1, 9, size=n_customers)
    tech_support = rng.choice([0, 1], size=n_customers, p=[0.55, 0.45])
    senior = rng.choice([0, 1], size=n_customers, p=[0.84, 0.16])
    usage = np.round(rng.gamma(4, 40, size=n_customers), 1)

    # Churn is driven by short tenure, monthly contracts, high bills,
    # support pain, and payment delays - like in real subscription data.
    logit = (
        -2.2
        + 1.6 * (contract == 0)
        - 0.045 * tenure
        + 0.022 * (monthly - 60)
        + 0.38 * tickets
        + 0.09 * delay
        - 0.55 * tech_support
        - 0.14 * (services - 3)
        + 0.45 * senior
        + rng.normal(0, 0.35, size=n_customers)
    )
    churn_probability = 1 / (1 + np.exp(-logit))
    churned = (rng.uniform(size=n_customers) < churn_probability).astype(int)

    return pd.DataFrame(
        {
            "tenure_months": tenure,
            "monthly_charges": monthly,
            "total_charges": total,
            "contract_type": contract,
            "num_support_tickets": tickets,
            "payment_delay_days": delay,
            "num_services": services,
            "has_tech_support": tech_support,
            "is_senior": senior,
            "avg_monthly_usage_gb": usage,
            TARGET_COLUMN: churned,
        }
    )


def generate_drifted_data(
    base: pd.DataFrame,
    drift_strength: float = 2.0,
    seed: int = 7,
) -> pd.DataFrame:
    """Simulate a new customer cohort so Evidently can detect data drift.

    Story: a price increase brought in newer customers who pay more,
    complain more, and pay later - the model was never trained on this.

    Every wave always shifts a few key "visible" columns hard so the
    Dataset page averages look obviously different, then adds more
    columns as strength increases (so drift % still changes).
    """
    drifted = base.copy()
    rng = np.random.default_rng(seed)

    # Always shift these so humans can see the difference in averages.
    always_shift = [
        "monthly_charges",
        "num_support_tickets",
        "payment_delay_days",
    ]
    optional = [
        "tenure_months",
        "avg_monthly_usage_gb",
        "total_charges",
        "num_services",
        "has_tech_support",
    ]
    n_extra = max(0, min(len(optional), int(round(drift_strength * 2)) - 1))
    extra = list(rng.choice(optional, size=n_extra, replace=False)) if n_extra else []
    shifted_columns = always_shift + extra

    # Large, readable shifts (not tiny noise).
    multipliers = {
        "monthly_charges": 35 * drift_strength,
        "num_support_tickets": 3 * drift_strength,
        "payment_delay_days": 6 * drift_strength,
        "tenure_months": 12 * drift_strength,
        "avg_monthly_usage_gb": 80 * drift_strength,
        "total_charges": 800 * drift_strength,
        "num_services": 2 * drift_strength,
        "has_tech_support": 0,  # handled specially below
    }

    for column in shifted_columns:
        if column == "has_tech_support":
            # Flip many customers to "no support" in the new wave.
            flip = rng.random(len(drifted)) < min(0.85, 0.35 + 0.2 * drift_strength)
            drifted.loc[flip, column] = 0
            continue
        bump = multipliers.get(column, drifted[column].std() * drift_strength)
        noise = rng.normal(0, max(abs(bump) * 0.15, 0.01), size=len(drifted))
        drifted[column] = np.clip(drifted[column] + bump + noise, 0, None).round(2)

    return drifted


def save_datasets(
    raw_path: Path,
    reference_path: Path,
    current_path: Path,
    drift_strength: float = 2.0,
    seed: int = 7,
) -> dict[str, int | float]:
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    reference_path.parent.mkdir(parents=True, exist_ok=True)
    current_path.parent.mkdir(parents=True, exist_ok=True)

    full = make_churn_dataframe()
    reference, holdout = train_test_split(full, test_size=0.35, random_state=42, stratify=full[TARGET_COLUMN])
    current = generate_drifted_data(holdout, drift_strength=drift_strength, seed=seed)

    full.to_csv(raw_path, index=False)
    reference.to_csv(reference_path, index=False)
    current.to_csv(current_path, index=False)

    return {
        "raw_rows": len(full),
        "reference_rows": len(reference),
        "current_rows": len(current),
        "drift_strength": drift_strength,
        "seed": seed,
    }


def simulate_new_customer_wave(
    reference_path: Path,
    current_path: Path,
    drift_strength: float | None = None,
    seed: int | None = None,
) -> dict:
    """Create a fresh 'incoming customers' file with a random shift.

    Used so the next drift check can show a NEW percentage instead of
    always repeating the same number.
    """
    if not reference_path.exists():
        raise FileNotFoundError(
            f"Reference data missing at {reference_path}. Run: python scripts/generate_data.py"
        )

    rng = np.random.default_rng()
    strength = float(drift_strength) if drift_strength is not None else float(rng.uniform(0.8, 2.8))
    wave_seed = int(seed) if seed is not None else int(rng.integers(1, 10_000))

    reference = pd.read_csv(reference_path)
    current = generate_drifted_data(reference, drift_strength=strength, seed=wave_seed)
    current_path.parent.mkdir(parents=True, exist_ok=True)
    current.to_csv(current_path, index=False)

    return {
        "current_rows": len(current),
        "drift_strength": round(strength, 2),
        "seed": wave_seed,
        "message": "New customer wave saved. Run a drift check to see the new percentage.",
    }


def load_training_frame(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    missing = [column for column in FEATURE_COLUMNS + [TARGET_COLUMN] if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    return frame


def split_features_target(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    return frame[FEATURE_COLUMNS], frame[TARGET_COLUMN]


def session_version_path(models_dir: Path) -> Path:
    return models_dir / "session_version.json"


def get_session_version(models_dir: Path) -> int:
    path = session_version_path(models_dir)
    if not path.exists():
        return 1
    payload = json.loads(path.read_text(encoding="utf-8"))
    return max(1, int(payload.get("version", 1)))


def set_session_version(models_dir: Path, version: int) -> int:
    path = session_version_path(models_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    version = max(1, int(version))
    path.write_text(json.dumps({"version": version}, indent=2), encoding="utf-8")
    return version


def next_session_version(models_dir: Path) -> int:
    """Increment the UI session version (v1 → v2 → v3 within a demo session)."""
    return set_session_version(models_dir, get_session_version(models_dir) + 1)


def apply_display_model_version(metadata_path: Path, display_version: int) -> dict:
    """Overwrite the served model_version while preserving the MLflow registry version."""
    metadata: dict = {}
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    registry = metadata.get("registry_version", metadata.get("model_version"))
    if registry is not None:
        metadata["registry_version"] = registry
    metadata["model_version"] = int(display_version)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def ensure_demo_baseline(
    *,
    model_path: Path,
    metadata_path: Path,
    reference_path: Path,
    baseline_model_path: Path,
    baseline_metadata_path: Path,
    baseline_reference_path: Path,
) -> bool:
    """Capture the first operational model as the immutable demo baseline (v1)."""
    if not model_path.exists():
        return False
    if baseline_model_path.exists():
        return True

    baseline_model_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(model_path, baseline_model_path)

    metadata: dict = {}
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["model_version"] = 1
    baseline_metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    if reference_path.exists():
        baseline_reference_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(reference_path, baseline_reference_path)
    return True


def reset_demo_state(
    *,
    model_path: Path,
    metadata_path: Path,
    reference_path: Path,
    current_path: Path,
    baseline_model_path: Path,
    baseline_metadata_path: Path,
    baseline_reference_path: Path,
    reports_dir: Path | None = None,
) -> dict:
    """Restore model v1, aligned cohorts, and clear prior drift reports for a clean session."""
    captured = ensure_demo_baseline(
        model_path=model_path,
        metadata_path=metadata_path,
        reference_path=reference_path,
        baseline_model_path=baseline_model_path,
        baseline_metadata_path=baseline_metadata_path,
        baseline_reference_path=baseline_reference_path,
    )
    if not captured or not baseline_model_path.exists():
        raise FileNotFoundError(
            "Baseline model unavailable. Train once with: python -m src.train"
        )

    model_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(baseline_model_path, model_path)

    metadata = json.loads(baseline_metadata_path.read_text(encoding="utf-8"))
    metadata["model_version"] = 1
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    set_session_version(model_path.parent, 1)

    if baseline_reference_path.exists():
        reference_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(baseline_reference_path, reference_path)
        shutil.copyfile(baseline_reference_path, current_path)

    cleared_reports = 0
    if reports_dir is not None and reports_dir.exists():
        for path in reports_dir.iterdir():
            if path.is_file() and (
                path.name.startswith("drift_report_")
                or path.name.startswith("latest_drift_")
            ):
                path.unlink()
                cleared_reports += 1

    return {
        "model_version": 1,
        "model_name": metadata.get("model_name"),
        "cleared_reports": cleared_reports,
        "message": (
            "Demo state restored to session model version 1 with aligned cohorts. "
            "Subsequent retrains in this session increment as v2, v3, …"
        ),
    }
