"""Retraining must be triggered by drift or by a low F1, and by nothing else."""

import numpy as np
import pandas as pd
import pytest

from fair_loan.monitoring import check_retraining, detect_drift, rolling_f1

# Fixed settings, so these tests do not depend on config.yaml.
CONFIG = {
    "features": {"numerical": ["income", "rate", "score"], "categorical": ["purpose"]},
    "monitoring": {
        "significance_level": 0.05,
        "max_drift_share": 0.30,
        "min_f1": 0.85,
        "f1_window": 100,
        "f1_step": 40,
    },
}
HEALTHY_F1 = [0.90, 0.91]


def drift(share):
    """Build a drift result like the one returned by detect_drift()."""
    return {"drift_share": share, "drifted_features": ["income"] if share else []}


def test_healthy_batch_does_not_trigger():
    assert check_retraining(drift(0.0), HEALTHY_F1, CONFIG) == {"retrain": False, "reasons": []}


def test_drift_alone_triggers():
    result = check_retraining(drift(0.36), HEALTHY_F1, CONFIG)
    assert result["retrain"]
    assert len(result["reasons"]) == 1
    assert "drifted" in result["reasons"][0]


def test_exactly_30_percent_drift_does_not_trigger():
    assert not check_retraining(drift(0.30), HEALTHY_F1, CONFIG)["retrain"]


def test_one_low_f1_window_alone_triggers():
    result = check_retraining(drift(0.0), [0.90, 0.80, 0.90], CONFIG)
    assert result["retrain"]
    assert len(result["reasons"]) == 1
    assert "F1" in result["reasons"][0]


def test_rolling_f1_includes_the_newest_applicants():
    actual = [0, 1] * 125  # 250 applicants, so 40-step windows starting at 0 would miss the end
    predictions = actual[:-10] + [1 - value for value in actual[-10:]]  # only the last 10 are wrong
    scores = rolling_f1(actual, predictions, CONFIG)
    assert scores[0] == 1.0
    assert scores[-1] == pytest.approx(0.90)


def test_batch_smaller_than_one_window_is_scored_once():
    assert rolling_f1([0, 1] * 10, [0, 1] * 10, CONFIG) == [1.0]


def test_detect_drift_finds_only_the_shifted_feature(tmp_path):
    rng = np.random.default_rng(0)
    reference = pd.DataFrame(
        {
            "income": rng.normal(50, 10, 1000),
            "rate": rng.normal(11, 3, 1000),
            "score": rng.normal(640, 50, 1000),
            "purpose": rng.choice(["medical", "education"], 1000),
        }
    )
    production = reference.copy()
    production["income"] -= 10

    result = detect_drift(reference, production, CONFIG, tmp_path)

    assert result["drifted_features"] == ["income"]
    assert result["drift_share"] == 0.25
    assert (tmp_path / "drift_report.html").exists()
    assert (tmp_path / "drift_report.json").exists()
