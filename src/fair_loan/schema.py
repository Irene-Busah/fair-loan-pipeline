"""Describe the expected columns and check that incoming data matches them."""

from pandas.api.types import is_numeric_dtype


def model_features(config):
    """Return the columns the model is allowed to use."""
    features = config["features"]
    return features["numerical"] + features["categorical"]


def validate(data, config):
    """Raise a ValueError listing every way the data breaks the schema."""
    features = config["features"]
    target = features["target"]
    prediction = features["prediction"]

    required = model_features(config) + features["audit_only"] + [target]
    missing = [col for col in required if col not in data.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    problems = []

    for col in required:
        empty = data[col].isna().sum()
        if empty:
            problems.append(f"{col}: {empty} missing values")

    for col in features["numerical"]:
        if not is_numeric_dtype(data[col]):
            problems.append(f"{col}: expected numbers, got {data[col].dtype}")

    for col in features["categorical"]:
        if is_numeric_dtype(data[col]):
            problems.append(f"{col}: expected categories, got {data[col].dtype}")

    # Predictions only exist after the model has run, so they are optional.
    for col in [target, prediction]:
        if col in data.columns and not data[col].dropna().isin([0, 1]).all():
            problems.append(f"{col}: expected only 0 and 1")

    if problems:
        raise ValueError("Data does not match the schema:\n- " + "\n- ".join(problems))
