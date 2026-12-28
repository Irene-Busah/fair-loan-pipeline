"""Log models to MLflow, register versions and promote them to production."""

from contextlib import redirect_stderr
from io import StringIO

import mlflow
from mlflow.models import infer_signature

from fair_loan.schema import model_features

# An alias is a movable label. The version holding this one is the live model.
PRODUCTION = "production"


def connect(config):
    """Point MLflow at the project's local database and artifact folder."""
    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
    # Create the experiment on the first run, and reuse it afterwards.
    experiment = config["mlflow"]["experiment"]
    if mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment, artifact_location=config["paths"]["mlflow_artifacts"].as_uri())
    mlflow.set_experiment(experiment)


def register_model(name, pipeline, data, metrics, fairness, explanation, config):
    """Log one trained model with its evidence and return its registry version number.

    name is a readable label such as "v1-baseline".
    """
    connect(config)
    inputs = data[model_features(config)]

    with mlflow.start_run(run_name=name):
        # Settings, so the model can be reproduced.
        mlflow.log_params(config["model"]["params"])
        mlflow.log_param("random_seed", config["random_seed"])

        # F1, ROC-AUC, fairness gaps and the influence of the age proxies.
        mlflow.log_metrics(metrics)
        for group, result in fairness.items():
            for gap in ["demographic_parity_difference", "equalized_odds_difference"]:
                mlflow.log_metric(f"{group}_{gap}", result[gap])
        mlflow.log_metric("shap_proxy_share", explanation["proxy_share"])

        # Full fairness results and SHAP summaries, attached as files.
        mlflow.log_dict(fairness, "fairness/fairness.json")
        mlflow.log_dict(explanation["importance"], "shap/importance.json")
        for plot in explanation["plots"].values():
            mlflow.log_artifact(str(plot), "shap")

        # Save the model and add it to the registry as a new version.
        # The signature records which input columns and types it expects.
        # MLflow prints progress messages here, so hide them. Errors are still raised.
        with redirect_stderr(StringIO()):
            model = mlflow.sklearn.log_model(
                pipeline,
                name="model",
                signature=infer_signature(inputs, pipeline.predict(inputs)),
                serialization_format="cloudpickle",
                registered_model_name=config["mlflow"]["model_name"],
            )

    # Label the version, so it can be found by name (v1-baseline) instead of by number.
    version = model.registered_model_version
    _client().set_registered_model_alias(config["mlflow"]["model_name"], name, version)
    return version


def promote(version, config):
    """Make this version the production model. Call only after the gate passes."""
    connect(config)
    _client().set_registered_model_alias(config["mlflow"]["model_name"], PRODUCTION, version)


def load_model(alias, config):
    """Load a registered model by alias, such as "production" or "v1-baseline"."""
    connect(config)
    return mlflow.sklearn.load_model(f"models:/{config['mlflow']['model_name']}@{alias}")


def _client():
    """Return the MLflow client used to move aliases."""
    return mlflow.MlflowClient()
