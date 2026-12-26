"""Measure fairness across groups and compute weights that reduce bias."""

from fairlearn.metrics import (
    MetricFrame,
    demographic_parity_difference,
    equalized_odds_difference,
    selection_rate,
)

from fair_loan.data import add_age_bands


def audit_fairness(data, predictions, config):
    """Return approval rates and fairness gaps for every audited grouping."""
    actual = data[config["features"]["target"]]
    grouped = add_age_bands(data, config)

    results = {}
    for col in config["fairness"]["gate_on"] + config["fairness"]["report_only"]:
        groups = grouped[col]
        rates = MetricFrame(
            metrics=selection_rate, y_true=actual, y_pred=predictions, sensitive_features=groups
        ).by_group
        results[col] = {
            "selection_rates": {str(group): float(rate) for group, rate in rates.items()},
            "demographic_parity_difference": float(
                demographic_parity_difference(actual, predictions, sensitive_features=groups)
            ),
            "equalized_odds_difference": float(
                equalized_odds_difference(actual, predictions, sensitive_features=groups)
            ),
        }
    return results


def reweighing_weights(data, config):
    """Return one training weight per row so that group and outcome become independent.

    weight = expected share of a (group, outcome) pair / its actual share
    A group is a combination of the gated columns, such as female and under 25.
    """
    target = data[config["features"]["target"]]
    group = add_age_bands(data, config)[config["fairness"]["gate_on"]].agg(" | ".join, axis=1)

    group_share = group.map(group.value_counts(normalize=True))
    target_share = target.map(target.value_counts(normalize=True))
    pair = group + " | " + target.astype(str)
    pair_share = pair.map(pair.value_counts(normalize=True))
    return group_share * target_share / pair_share
