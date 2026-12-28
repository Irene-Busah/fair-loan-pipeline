"""Detect production drift and decide whether the model needs retraining."""

from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset
from sklearn.metrics import f1_score

from fair_loan.schema import model_features


def detect_drift(reference, production, config, output_dir):
    """Compare production with the reference data and save an HTML and a JSON report."""
    settings = config["monitoring"]
    level = settings["significance_level"]
    features = model_features(config)
    # Tell Evidently which columns are numbers and which are categories.
    definition = DataDefinition(
        numerical_columns=config["features"]["numerical"],
        categorical_columns=config["features"]["categorical"],
    )

    # Kolmogorov-Smirnov test for numbers, chi-square test for categories.
    report = Report(
        [
            DataDriftPreset(
                num_method="ks",
                cat_method="chisquare",
                num_threshold=level,
                cat_threshold=level,
                drift_share=settings["max_drift_share"],
            )
        ]
    )
    # Compare the new batch (current) with the training snapshot (reference).
    result = report.run(
        current_data=Dataset.from_pandas(production[features], data_definition=definition),
        reference_data=Dataset.from_pandas(reference[features], data_definition=definition),
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    result.save_html(str(output_dir / "drift_report.html"))
    result.save_json(str(output_dir / "drift_report.json"))

    # Read the p-value of each feature from the report.
    p_values = {
        metric["config"]["column"]: float(metric["value"])
        for metric in result.dict()["metrics"]
        if "column" in metric["config"]
    }
    # A small p-value means the difference is unlikely to be chance.
    drifted = [feature for feature in features if p_values[feature] < level]
    return {
        "p_values": p_values,
        "drifted_features": drifted,
        "drift_share": len(drifted) / len(features),
    }


def rolling_f1(actual, predictions, config):
    """Return macro F1 for each window of applicants, from the oldest to the newest."""
    window = config["monitoring"]["f1_window"]
    step = config["monitoring"]["f1_step"]
    actual, predictions = list(actual), list(predictions)

    # Line the windows up with the end of the batch, so the newest applicants are always included.
    # A batch smaller than one window is scored as a single window.
    last_start = max(len(actual) - window, 0)
    return [
        float(f1_score(actual[i : i + window], predictions[i : i + window], average="macro"))
        for i in range(last_start % step, last_start + 1, step)
    ]


def check_retraining(drift, f1_windows, config):
    """Return whether to retrain, with the reasons that triggered the alert."""
    settings = config["monitoring"]
    reasons = []

    # Trigger 1: too many features have drifted.
    if drift["drift_share"] > settings["max_drift_share"]:
        names = ", ".join(drift["drifted_features"])
        reasons.append(
            f"{drift['drift_share']:.0%} of features drifted, above {settings['max_drift_share']:.0%}: {names}"
        )

    # Trigger 2: F1 fell below the SLA in at least one window.
    lowest = min(f1_windows)
    if lowest < settings["min_f1"]:
        reasons.append(f"rolling macro F1 fell to {lowest:.3f}, below {settings['min_f1']}")

    # Either trigger is enough on its own.
    return {"retrain": bool(reasons), "reasons": reasons}
