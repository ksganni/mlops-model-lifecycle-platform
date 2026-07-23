from src.data import FEATURE_COLUMNS, TARGET_COLUMN, generate_drifted_data, make_churn_dataframe
import numpy as np


def test_make_churn_dataframe_has_expected_columns():
    frame = make_churn_dataframe()
    for column in FEATURE_COLUMNS:
        assert column in frame.columns
    assert TARGET_COLUMN in frame.columns
    assert len(frame) > 1000


def test_churn_labels_are_binary():
    frame = make_churn_dataframe()
    assert set(frame[TARGET_COLUMN].unique()) <= {0, 1}
    churn_rate = frame[TARGET_COLUMN].mean()
    assert 0.05 < churn_rate < 0.7


def test_generate_drifted_data_changes_values():
    base = make_churn_dataframe()
    drifted = generate_drifted_data(base, drift_strength=2.0, seed=7)
    assert len(drifted) == len(base)
    # At least one numeric feature must change under a strong wave.
    changed = any(
        not np.isclose(drifted[col].mean(), base[col].mean())
        for col in [
            "monthly_charges",
            "num_support_tickets",
            "payment_delay_days",
            "tenure_months",
            "avg_monthly_usage_gb",
            "total_charges",
            "num_services",
        ]
    )
    assert changed
