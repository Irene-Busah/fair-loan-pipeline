"""Data must be validated, cleaned, split and banded correctly."""

import pandas as pd
import pytest

from fair_loan.data import add_age_bands, load_data, split_data

# Fixed settings, so these tests do not depend on config.yaml.
CONFIG = {
    "random_seed": 42,
    "data": {"max_age": 100},
    "features": {
        "target": "loan_status",
        "prediction": "prediction",
        "numerical": ["person_income"],
        "categorical": ["loan_intent"],
        "audit_only": ["person_gender", "person_age"],
    },
    "fairness": {"age_bands": {"age_group": {"edges": [0, 24, 34, 100], "labels": ["<25", "25-34", "35+"]}}},
}


@pytest.fixture
def applicants():
    """100 valid applicants, 20 of them approved."""
    return pd.DataFrame(
        {
            "person_income": range(30_000, 30_100),
            "loan_intent": ["MEDICAL", "EDUCATION"] * 50,
            "person_gender": ["female", "male"] * 50,
            "person_age": [30] * 100,
            "loan_status": [1] * 20 + [0] * 80,
        }
    )


@pytest.fixture
def load(tmp_path):
    """Save the data to a temporary CSV and load it the way the pipeline does."""

    def save_and_load(data):
        path = tmp_path / "loans.csv"
        data.to_csv(path, index=False)
        return load_data(path, CONFIG)

    return save_and_load


def test_only_ages_above_the_limit_are_removed(applicants, load):
    applicants.loc[[0, 1, 2], "person_age"] = [100, 101, 144]
    loaded = load(applicants)
    assert len(loaded) == 98
    assert loaded["person_age"].max() == 100


def test_missing_column_is_rejected(applicants, load):
    with pytest.raises(ValueError, match="person_income"):
        load(applicants.drop(columns="person_income"))


@pytest.mark.parametrize(
    "column, bad_value, message",
    [
        ("loan_intent", None, "loan_intent: 1 missing values"),
        ("person_income", "unknown", "person_income: expected numbers"),
        ("loan_status", 2, "loan_status: expected only 0 and 1"),
    ],
)
def test_bad_value_is_rejected(applicants, load, column, bad_value, message):
    applicants[column] = applicants[column].astype(object)
    applicants.loc[0, column] = bad_value
    with pytest.raises(ValueError, match=message):
        load(applicants)


def test_split_keeps_the_approval_rate_and_shares_no_applicants(applicants):
    train, test = split_data(applicants, 0.3, CONFIG)
    assert (len(train), len(test)) == (70, 30)
    assert train["loan_status"].mean() == test["loan_status"].mean() == 0.2
    assert set(train.index).isdisjoint(test.index)


def test_split_is_repeatable(applicants):
    first, _ = split_data(applicants, 0.3, CONFIG)
    second, _ = split_data(applicants, 0.3, CONFIG)
    assert first.equals(second)


def test_age_bands_are_correct_at_the_edges():
    ages = pd.DataFrame({"person_age": [20, 24, 25, 34, 35, 100]})
    banded = add_age_bands(ages, CONFIG)
    assert banded["age_group"].tolist() == ["<25", "<25", "25-34", "25-34", "35+", "35+"]
    assert "age_group" not in ages.columns  # the original data is unchanged
