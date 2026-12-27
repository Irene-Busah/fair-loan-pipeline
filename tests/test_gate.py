"""The gate must block any model that is unfair or not accurate enough."""

import pytest

from fair_loan.gate import check_gate

# Fixed limits, so these tests do not depend on config.yaml.
CONFIG = {
    "fairness": {"max_disparity": 0.05, "gate_on": ["person_gender", "age_group"]},
    "monitoring": {"min_f1": 0.85},
}


def fairness(gender_gap=0.01, age_gap=0.03, education_gap=0.01):
    """Build an audit result like the one returned by audit_fairness()."""
    gaps = {"person_gender": gender_gap, "age_group": age_gap, "person_education": education_gap}
    return {group: {"demographic_parity_difference": gap} for group, gap in gaps.items()}


def test_fair_and_accurate_model_passes():
    assert check_gate(0.90, fairness(), CONFIG) == {"passed": True, "reasons": []}


@pytest.mark.parametrize("group, gaps", [("person_gender", {"gender_gap": 0.08}), ("age_group", {"age_gap": 0.08})])
def test_unfair_model_is_blocked(group, gaps):
    result = check_gate(0.90, fairness(**gaps), CONFIG)
    assert not result["passed"]
    assert len(result["reasons"]) == 1
    assert group in result["reasons"][0]


def test_inaccurate_model_is_blocked():
    result = check_gate(0.80, fairness(), CONFIG)
    assert not result["passed"]
    assert "macro F1" in result["reasons"][0]


def test_every_reason_is_reported():
    result = check_gate(0.80, fairness(gender_gap=0.08, age_gap=0.08), CONFIG)
    assert len(result["reasons"]) == 3


def test_model_exactly_on_the_limits_passes():
    assert check_gate(0.85, fairness(gender_gap=0.05, age_gap=0.05), CONFIG)["passed"]


def test_missing_results_are_blocked():
    nan = float("nan")
    assert not check_gate(0.90, fairness(age_gap=nan), CONFIG)["passed"]
    assert not check_gate(nan, fairness(), CONFIG)["passed"]


def test_report_only_groups_do_not_block():
    assert check_gate(0.90, fairness(education_gap=0.20), CONFIG)["passed"]
