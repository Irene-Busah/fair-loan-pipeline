"""Simulate a production batch of applicants during an economic downturn."""

import numpy as np


def simulate_downturn(data, config):
    """Return a copy of the data with covariate drift and concept drift applied."""
    settings = config["simulation"]
    target = config["features"]["target"]
    # A fixed seed gives the same batch on every run.
    rng = np.random.default_rng(config["random_seed"])
    batch = data.copy()

    # Covariate drift: applicants earn less, pay higher rates and have lower credit scores.
    # Each change varies from person to person around the average set in the config.
    income_drop = _vary(settings["income_drop"], len(batch), rng)
    rate_rise = _vary(settings["interest_rate_rise"], len(batch), rng)
    score_drop = _vary(settings["credit_score_drop"], len(batch), rng)

    batch["person_income"] = (batch["person_income"] * (1 - income_drop)).round()
    batch["loan_int_rate"] = (batch["loan_int_rate"] + rate_rise).round(2)
    batch["credit_score"] = (batch["credit_score"] - score_drop).round().clip(lower=300).astype(int)
    # Loan share of income depends on income, so recalculate it to keep the data consistent.
    batch["loan_percent_income"] = (batch["loan_amnt"] / batch["person_income"]).round(2)

    # Concept drift: the bank now rejects loans that are too large for the applicant's income.
    too_large = batch["loan_percent_income"] > settings["max_loan_share"]
    batch.loc[too_large, target] = 0
    return batch


def _vary(average, size, rng):
    """Return random amounts between half and one and a half times the average."""
    return rng.uniform(0.5 * average, 1.5 * average, size)
