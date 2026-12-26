"""Run the full pipeline: train, audit, monitor, retrain and gate.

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


def build_version(name, train, test, config):
    """Train, audit, explain and register one model. Promote it only if the gate passes."""
    features = model_features(config)
    target = config["features"]["target"]

    # Train once without mitigation, so its effect can be compared.
    unmitigated = train_model(train, config)
    fairness_before = audit_fairness(test, unmitigated.predict(test[features]), config)

    weights = reweighing_weights(train, config)
    pipeline = train_model(train, config, weights)
    predictions = pipeline.predict(test[features])

    metrics = cross_validate_model(train, config, weights)
    metrics["test_f1_macro"] = float(f1_score(test[target], predictions, average="macro"))
    metrics["test_roc_auc"] = float(roc_auc_score(test[target], pipeline.predict_proba(test[features])[:, 1]))

    fairness = audit_fairness(test, predictions, config)
    for group in config["fairness"]["gate_on"]:
        gap = "demographic_parity_difference"
        metrics[f"before_mitigation_{group}_{gap}"] = fairness_before[group][gap]

    explanation = explain_model(pipeline, test, config, config["paths"]["reports_dir"] / name)
    gate = check_gate(metrics["test_f1_macro"], fairness, config)
    metrics["gate_passed"] = int(gate["passed"])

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

    print("\n[1/4] Train and audit the baseline model")
    data = load_data(paths["raw_data"], config)
    train, test = split_data(data, config["data"]["test_size"], config)
    baseline, promoted = build_version("v1-baseline", train, test, config)
    _save(train.assign(**{prediction: baseline.predict(train[features])}), paths["reference_data"])
    if not promoted:
        print("\nStopped: the baseline did not pass the gate, so there is no production model to monitor.")
        return

    print("\n[2/4] Simulate a production batch during an economic downturn")
    production_model = load_model("production", config)
    batch = simulate_downturn(test, config)
    batch[prediction] = production_model.predict(batch[features])
    _save(batch, paths["production_data"])

    print("\n[3/4] Check production health")
    reference = load_data(paths["reference_data"], config)
    batch = load_data(paths["production_data"], config)
    drift = detect_drift(reference, batch, config, paths["reports_dir"])
    decision = check_retraining(drift, rolling_f1(batch[target], batch[prediction], config), config)
    if not decision["retrain"]:
        print("  Healthy: no retraining needed.")
        return
    for reason in decision["reasons"]:
        print(f"  ALERT: {reason}")

    print("\n[4/4] Retrain on the new data")
    new_train, new_test = split_data(batch, config["retraining"]["test_size"], config)
    old_f1 = f1_score(new_test[target], new_test[prediction], average="macro")
    print(f"  Current model on the new test data: macro F1 {old_f1:.3f}")
    _, promoted = build_version("v2-retrained", new_train, new_test, config)

    print(f"\nDone. Production model: {'v2-retrained' if promoted else 'v1-baseline'}")
    print(f"Drift report: {paths['reports_dir'] / 'drift_report.html'}")


def _save(data, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(path, index=False)


def _print_version(name, version, metrics, fairness, explanation, gate, config):
    print(f"  {name} (registry version {version})")
    print(f"  Macro F1: {metrics['test_f1_macro']:.3f} | ROC-AUC: {metrics['test_roc_auc']:.3f}")
    for group in config["fairness"]["gate_on"]:
        before = metrics[f"before_mitigation_{group}_demographic_parity_difference"]
        after = fairness[group]["demographic_parity_difference"]
        print(f"  {group} gap: {before:.3f} before reweighting, {after:.3f} after")
    if explanation["proxies_in_top"]:
        print(f"  WARNING: age proxies among the top features: {explanation['proxies_in_top']}")
    print(f"  Gate: {'PASSED, promoted to production' if gate['passed'] else 'BLOCKED'}")
    for reason in gate["reasons"]:
        print(f"    - {reason}")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", message=".*integer column.*")
    for library in ["mlflow", "alembic"]:
        logging.getLogger(library).setLevel(logging.ERROR)
    main()
