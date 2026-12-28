"""Decide whether a model may be promoted to production."""


def check_gate(f1_macro, fairness, config):
    """Return whether the model passed and the reasons it was blocked, if any.

    fairness is the result of audit_fairness().
    """
    max_disparity = config["fairness"]["max_disparity"]
    min_f1 = config["monitoring"]["min_f1"]
    reasons = []

    # Fairness: every approval gap must be within the limit.
    # "not (a <= b)" also blocks the model when a value is NaN.
    for group in config["fairness"]["gate_on"]:
        gap = fairness[group]["demographic_parity_difference"]
        if not gap <= max_disparity:
            reasons.append(f"{group}: demographic parity difference {gap:.3f} is above {max_disparity}")

    # Performance: a fair but inaccurate model should not go live either.
    if not f1_macro >= min_f1:
        reasons.append(f"macro F1 {f1_macro:.3f} is below {min_f1}")

    # The model passes only if nothing blocked it.
    return {"passed": not reasons, "reasons": reasons}
