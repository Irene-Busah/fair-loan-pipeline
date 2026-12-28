"""Explain the model's decisions with SHAP."""

import matplotlib.pyplot as plt
import numpy as np
import shap

from fair_loan.schema import model_features


def explain_model(pipeline, data, config, output_dir):
    """Save global and local SHAP plots and return a summary of what drives the model."""
    inputs = data[model_features(config)]
    # A positive SHAP value pushes towards approval, a negative one towards rejection.
    explanation = _shap_values(pipeline, inputs, config)

    # Local example: the applicant closest to the approval cut-off.
    probabilities = pipeline.predict_proba(inputs)[:, 1]
    borderline = int(np.abs(probabilities - 0.5).argmin())

    output_dir.mkdir(parents=True, exist_ok=True)
    plots = {
        "global": output_dir / "shap_global.png",
        "local": output_dir / "shap_local.png",
    }
    # Global: which features matter most across all applicants.
    shap.plots.bar(explanation, max_display=len(inputs.columns), show=False)
    _save_plot(plots["global"])
    # Local: how each feature moved the decision for one applicant.
    shap.plots.waterfall(explanation[borderline], max_display=len(inputs.columns), show=False)
    _save_plot(plots["local"])

    # Share of the model's total SHAP influence that comes from each feature.
    influence = np.abs(explanation.values).mean(axis=0)
    shares = dict(zip(inputs.columns, (influence / influence.sum()).tolist()))
    ranking = sorted(shares, key=shares.get, reverse=True)

    # Gender and age are not inputs, but other features can hint at age. Check their influence.
    settings = config["explainability"]
    top_features = ranking[: settings["top_n"]]
    return {
        "importance": {feature: shares[feature] for feature in ranking},
        "proxy_share": sum(shares[feature] for feature in settings["proxies"]),
        "proxies_in_top": [feature for feature in top_features if feature in settings["proxies"]],
        "plots": plots,
    }


def _shap_values(pipeline, inputs, config):
    """Return one SHAP value per original feature, instead of one per encoded column."""
    # SHAP explains the XGBoost step, which only sees the encoded columns.
    encoded = pipeline["preprocessor"].transform(inputs)
    encoded_names = pipeline["preprocessor"].get_feature_names_out()
    explanation = shap.TreeExplainer(pipeline["model"])(encoded)

    # One-hot encoding splits a category into several columns, so add them back together.
    categorical = config["features"]["categorical"]
    columns = []
    for feature in inputs.columns:
        if feature in categorical:
            mask = [name.startswith(f"{feature}_") for name in encoded_names]
        else:
            mask = [name == feature for name in encoded_names]
        columns.append(explanation.values[:, mask].sum(axis=1))

    return shap.Explanation(
        values=np.column_stack(columns),
        base_values=explanation.base_values,
        data=inputs.to_numpy(),
        feature_names=list(inputs.columns),
    )


def _save_plot(path):
    """Save the current plot and close it, so plots do not draw over each other."""
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
