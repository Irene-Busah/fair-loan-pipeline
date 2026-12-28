"""Run the full pipeline: train, audit, gate, monitor and retrain.

Usage: python scripts/run_pipeline.py
"""

import logging
import os
import warnings

# These must be set before the libraries are imported.
os.environ.setdefault("MPLBACKEND", "Agg")  # save plots without opening windows
os.environ.setdefault("DO_NOT_TRACK", "1")  # no usage data leaves this computer
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

from sklearn.metrics import f1_score, roc_auc_score

from fair_loan.config import load_config
from fair_loan.data import load_data, split_data
from fair_loan.explain import explain_model
from fair_loan.fairness import audit_fairness, reweighing_weights
from fair_loan.gate import check_gate
from fair_loan.monitoring import check_retraining, detect_drift, rolling_f1
from fair_loan.registry import load_model, promote, register_model
from fair_loan.schema import model_features
from fair_loan.simulate import simulate_downturn
from fair_loan.train import cross_validate_model, train_model

WIDTH = 72  # width of the printed output


def build_version(name, train, test, config):
    """Train, audit, explain and register one model. Promote it only if the gate passes."""
    features = model_features(config)
    target = config["features"]["target"]

    # Train once without mitigation, so its effect can be compared.
    unmitigated = train_model(train, config)
    fairness_before = audit_fairness(test, unmitigated.predict(test[features]), config)

    # Train the real model with weights that balance the groups.
    weights = reweighing_weights(train, config)
    pipeline = train_model(train, config, weights)
    predictions = pipeline.predict(test[features])

    # Measure performance: cross-validation on the training data, then the unseen test data.
    metrics = cross_validate_model(train, config, weights)
    metrics["test_f1_macro"] = float(f1_score(test[target], predictions, average="macro"))
    metrics["test_roc_auc"] = float(roc_auc_score(test[target], pipeline.predict_proba(test[features])[:, 1]))

    # Measure fairness, and record the gaps without mitigation next to it.
    fairness = audit_fairness(test, predictions, config)
    for group in config["fairness"]["gate_on"]:
        gap = "demographic_parity_difference"
        metrics[f"before_mitigation_{group}_{gap}"] = fairness_before[group][gap]

    # Explain the model, then decide whether it may go live.
    explanation = explain_model(pipeline, test, config, config["paths"]["reports_dir"] / name)
    gate = check_gate(metrics["test_f1_macro"], fairness, config)
    metrics["gate_passed"] = int(gate["passed"])

    # Register every version, even a blocked one, so there is a record of it.
    version = register_model(name, pipeline, test, metrics, fairness, explanation, config)
    if gate["passed"]:
        promote(version, config)

    _print_version(name, version, metrics, fairness, explanation, gate, config)
    return pipeline, gate["passed"]


def main():
    config = load_config()
    paths = config["paths"]
    features = model_features(config)
    target = config["features"]["target"]
    prediction = config["features"]["prediction"]

    _print_stage(1, "Train and audit the baseline model")
    data = load_data(paths["raw_data"], config)
    train, test = split_data(data, config["data"]["test_size"], config)
    baseline, promoted = build_version("v1-baseline", train, test, config)
    # Save the training data with its predictions: the "normal" that production is compared with.
    _save(train.assign(**{prediction: baseline.predict(train[features])}), paths["reference_data"])
    if not promoted:
        _print_end("STOPPED", {"Reason": "the baseline did not pass the gate, so there is nothing to monitor"})
        return

    _print_stage(2, "Simulate an economic downturn")
    # Use the live model from the registry, as a real service would.
    production_model = load_model("production", config)
    batch = simulate_downturn(test, config)
    batch[prediction] = production_model.predict(batch[features])
    _save(batch, paths["production_data"])
    _print_row("Applicants in the batch", f"{len(batch):,}")
    _print_row("Approval rate before", f"{test[target].mean():.1%}")
    _print_row("Approval rate after", f"{batch[target].mean():.1%}")

    _print_stage(3, "Check production health")
    # Loading from disk validates both files against the schema.
    reference = load_data(paths["reference_data"], config)
    batch = load_data(paths["production_data"], config)
    drift = detect_drift(reference, batch, config, paths["reports_dir"])
    f1_windows = rolling_f1(batch[target], batch[prediction], config)
    decision = check_retraining(drift, f1_windows, config)
    _print_health(drift, f1_windows, decision, config)
    if not decision["retrain"]:
        _print_end("DONE", {"Production model": "v1-baseline"})
        return

    _print_stage(4, "Retrain on the new data")
    # Half of the batch trains the new model, and the other half tests it.
    new_train, new_test = split_data(batch, config["retraining"]["test_size"], config)
    old_f1 = f1_score(new_test[target], new_test[prediction], average="macro")
    _print_row("Current model: macro F1", f"{old_f1:.3f}", "on the new test data")
    print()
    _, promoted = build_version("v2-retrained", new_train, new_test, config)

    # If v2 is blocked, v1 keeps the production alias.
    _print_end(
        "DONE",
        {
            "Production model": "v2-retrained" if promoted else "v1-baseline",
            "Drift report": paths["reports_dir"] / "drift_report.html",
        },
    )


def _save(data, path):
    """Save the data as a CSV, creating the folder if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(path, index=False)


def _print_stage(number, title):
    """Print the heading of a pipeline stage."""
    print(f"\n\n{'=' * WIDTH}\n  STAGE {number} OF 4  |  {title}\n{'=' * WIDTH}\n")


def _print_row(label, value, note=""):
    """Print one aligned line: a label, its value and an optional note."""
    print(f"  {label:<30}{value:>8}   {note}".rstrip())


def _print_version(name, version, metrics, fairness, explanation, gate, config):
    """Print the results of one model version and the gate's decision."""
    print(f"  {name} (registry version {version})")
    print(f"  {'-' * (WIDTH - 4)}")
    _print_row("Macro F1", f"{metrics['test_f1_macro']:.3f}", f"minimum {config['monitoring']['min_f1']}")
    _print_row("ROC-AUC", f"{metrics['test_roc_auc']:.3f}")

    for group in config["fairness"]["gate_on"]:
        before = metrics[f"before_mitigation_{group}_demographic_parity_difference"]
        after = fairness[group]["demographic_parity_difference"]
        limit = config["fairness"]["max_disparity"]
        label = group.removeprefix("person_").replace("_", " ")
        _print_row(f"Approval gap: {label}", f"{after:.3f}", f"maximum {limit}, was {before:.3f} before reweighting")

    _print_row("Influence of age proxies", f"{explanation['proxy_share']:.1%}")
    if explanation["proxies_in_top"]:
        print(f"\n  WARNING: age proxies among the top features: {', '.join(explanation['proxies_in_top'])}")

    print(f"\n  GATE: {'PASSED, promoted to production' if gate['passed'] else 'BLOCKED, not promoted'}")
    for reason in gate["reasons"]:
        print(f"    - {reason}")


def _print_health(drift, f1_windows, decision, config):
    """Print the production checks and the alert, if there is one."""
    settings = config["monitoring"]
    _print_row("Features drifted", f"{drift['drift_share']:.0%}", f"maximum {settings['max_drift_share']:.0%}")
    _print_row("Lowest rolling macro F1", f"{min(f1_windows):.3f}", f"minimum {settings['min_f1']}")

    print(f"\n  {'ALERT: retraining triggered' if decision['retrain'] else 'HEALTHY: no retraining needed'}")
    for reason in decision["reasons"]:
        print(f"    - {reason}")


def _print_end(status, details):
    """Print the closing summary."""
    print(f"\n\n{'=' * WIDTH}\n  {status}\n{'=' * WIDTH}\n")
    for label, value in details.items():
        print(f"  {label + ':':<20}{value}")
    print()


if __name__ == "__main__":
    # Hide library messages that would clutter the output. Errors still stop the pipeline.
    warnings.filterwarnings("ignore", message=".*integer column.*")
    for library in ["mlflow", "alembic"]:
        logging.getLogger(library).setLevel(logging.ERROR)
    main()
