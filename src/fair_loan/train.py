"""Build, cross-validate and train the loan approval model."""

from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from fair_loan.schema import model_features


def build_pipeline(config):
    """Return an untrained pipeline: preprocessing followed by XGBoost."""
    features = config["features"]
    preprocessor = ColumnTransformer(
        [
            ("numerical", StandardScaler(), features["numerical"]),
            ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), features["categorical"]),
        ],
        verbose_feature_names_out=False,
    )
    model = XGBClassifier(**config["model"]["params"], random_state=config["random_seed"])
    return Pipeline([("preprocessor", preprocessor), ("model", model)])


def cross_validate_model(train, config, sample_weight=None):
    """Return the mean and standard deviation of macro F1 and ROC-AUC across the folds."""
    folds = StratifiedKFold(config["model"]["cv_folds"], shuffle=True, random_state=config["random_seed"])
    scores = cross_validate(
        build_pipeline(config),
        train[model_features(config)],
        train[config["features"]["target"]],
        cv=folds,
        scoring={"f1_macro": "f1_macro", "roc_auc": "roc_auc"},
        params=_fit_params(sample_weight),
    )
    return {
        f"cv_{metric}_{stat}": float(getattr(scores[f"test_{metric}"], stat)())
        for metric in ["f1_macro", "roc_auc"]
        for stat in ["mean", "std"]
    }


def train_model(train, config, sample_weight=None): 
    """Fit the pipeline on the full training set."""
    pipeline = build_pipeline(config)
    return pipeline.fit(
        train[model_features(config)],
        train[config["features"]["target"]],
        **_fit_params(sample_weight),
    )


def _fit_params(sample_weight):
    """Send the weights, if there are any, to the XGBoost step of the pipeline."""
    return {} if sample_weight is None else {"model__sample_weight": sample_weight}
