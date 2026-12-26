"""Log models to MLflow, register versions and promote them to production."""

import mlflow
from mlflow.models import infer_signature

from fair_loan.schema import model_features

PRODUCTION = "production"


def connect(config):
    """Point MLflow at the project's local database and artifact folder."""
    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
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
        mlflow.log_params(config["model"]["params"])
        mlflow.log_param("random_seed", config["random_seed"])

        mlflow.log_metrics(metrics)
        for group, result in fairness.items():
            for gap in ["demographic_parity_difference", "equalized_odds_difference"]:
                mlflow.log_metric(f"{group}_{gap}", result[gap])
        mlflow.log_metric("shap_proxy_share", explanation["proxy_share"])

        mlflow.log_dict(fairness, "fairness/fairness.json")
        mlflow.log_dict(explanation["importance"], "shap/importance.json")
        for plot in explanation["plots"].values():
            mlflow.log_artifact(str(plot), "shap")

        model = mlflow.sklearn.log_model(
            pipeline,
            name="model",
            signature=infer_signature(inputs, pipeline.predict(inputs)),
            serialization_format="cloudpickle",
            registered_model_name=config["mlflow"]["model_name"],
        )

    version = model.registered_model_version
    _client().set_registered_model_alias(config["mlflow"]["model_name"], name, version)
    return version


def promote(version, config):
    """Make this version the production model. Call only after the fairness gate passes."""
    connect(config)
    _client().set_registered_model_alias(config["mlflow"]["model_name"], PRODUCTION, version)


def load_model(alias, config):
    """Load a registered model by alias, such as "production" or "v1-baseline"."""
    connect(config)
    return mlflow.sklearn.load_model(f"models:/{config['mlflow']['model_name']}@{alias}")


def _client():
    return mlflow.MlflowClient()
