"""Load the pipeline settings from configs/config.yaml."""

from pathlib import Path

import yaml

# This file is in src/fair_loan, so the project root is two folders above it.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


def load_config(path=CONFIG_PATH):
    """Return the settings as a dictionary, with every path made absolute."""
    with open(path, encoding="utf-8") as file:
        config = yaml.safe_load(file)

    # Absolute paths let the pipeline run from any folder.
    config["paths"] = {name: PROJECT_ROOT / value for name, value in config["paths"].items()}

    # MLflow's SQLite address contains a file path, so it needs the same treatment.
    prefix = "sqlite:///"
    uri = config["mlflow"]["tracking_uri"]
    if uri.startswith(prefix):
        config["mlflow"]["tracking_uri"] = f"{prefix}{PROJECT_ROOT / uri.removeprefix(prefix)}"

    return config
