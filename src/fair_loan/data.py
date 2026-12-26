"""Load, clean and split the loan data."""

import pandas as pd
from sklearn.model_selection import train_test_split

from fair_loan.schema import validate


def load_data(path, config):
    """Read a CSV, check it against the schema and remove impossible ages."""
    data = pd.read_csv(path)
    validate(data, config)
    return data[data["person_age"] <= config["data"]["max_age"]].reset_index(drop=True)


def split_data(data, config):
    """Return training and test sets with the same approval rate."""
    return train_test_split(
        data,
        test_size=config["data"]["test_size"],
        stratify=data[config["features"]["target"]],
        random_state=config["random_seed"],
    )


def add_age_bands(data, config):
    """Return a copy of the data with the age band columns used by the fairness audit."""
    data = data.copy()
    for name, band in config["fairness"]["age_bands"].items():
        data[name] = pd.cut(data["person_age"], bins=band["edges"], labels=band["labels"]).astype(str)
    return data
