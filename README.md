# Fair Loan Pipeline

I built a loan approval model that must prove it is **fair and accurate** before going live, and that **retrains itself when the world changes**.

## Results at a glance

I trained a first model (v1) and let it go live only after it passed a fairness and accuracy check. Then I simulated an economic downturn, and its macro F1 dropped from **0.90 to 0.79**. The pipeline noticed, retrained on the new data (v2) and recovered to **0.86**.

| | v1-baseline | v2-retrained | Limit |
|---|---|---|---|
| Tested on | Normal applicants | Downturn applicants | |
| Macro F1 | 0.901 | 0.860 | at least 0.85 |
| Approval gap: gender | 0.005 | 0.007 | at most 0.05 |
| Approval gap: age | 0.035 | 0.028 | at most 0.05 |
| **Gate** | **Passed** | **Passed** | |
| ROC-AUC | 0.978 | 0.963 | reported only |
| Equalized odds gap: age | 0.061 | 0.058 | reported only |

How to read this:

- **Macro F1** counts approvals and rejections equally. 1 is perfect.
- **Approval gap** (demographic parity difference) is the largest difference in approval rate between groups. An age gap of 0.035 means 3.5 percentage points.
- **Equalized odds gap** is the largest difference in error rates between groups.
- **What drives decisions?** Mostly whether the applicant defaulted before. Features that hint at age carry only 2% (v1) and 4% (v2) of the influence.

## Design decisions

### What the data told me

There are 45,000 loan applications, and 22% were approved. I explored them first, and the findings shaped the design. The number in brackets is the section of the [EDA notebook](notebooks/01-eda.ipynb) with the evidence.

- **The data is clean.** Nothing is missing, duplicated or inconsistent, so I fill nothing in, and the pipeline rejects incomplete data. (2)
- **Seven applicants had impossible ages** (109 to 144), so I removed them. Other extreme values are believable, so I kept them. (3)
- **Rejecting everyone would already be 78% accurate**, but scores only 0.44 macro F1. So I judge the model by macro F1, and keep the same approval rate in every split. (4)
- **Approval jumps from 20% to 55%** for the largest loans relative to income. So I use XGBoost, which handles sudden jumps well. (5)
- **Loan share of income, interest rate and income are the strongest numerical signals.** So these are the features I shift in the downturn. (5)
- **One simple rule, "no previous default", already scores 0.71 macro F1.** So I ask for much more from the model: at least 0.85. (6)
- **Nothing in the data reveals gender** (AUC 0.50). So I leave it out of the model and use it only to check fairness. (7)
- **Other features reveal who is under 25** (AUC 0.93), so leaving age out isn't enough. I also check fairness by age, and measure how much the model relies on those features. (7)
- **Small groups give false alarms.** With a separate 45+ group, a fair model would fail about 10% of the time by chance. So I use three groups: under 25, 25 to 34, and 35 and over. (7)

### What I tested

Where the data alone couldn't decide, I ran [experiments](notebooks/02-experiments.ipynb).

- **How should I reduce bias?** With reweighting: each applicant gets a training weight that balances group and outcome. A threshold optimizer narrows the age gap more (0.022 against 0.028), but it needs each applicant's age to decide, and its error rates differ more between age groups.
- **Does leaving out age and gender cost accuracy?** No. Macro F1 is 0.898 either way.
- **Which data should I retrain on?** Only the new data, which averages 0.851 macro F1. Mixing in old data averages 0.824, because it teaches an outdated approval rule.

### What I had to choose

- **Why 0.85 as the minimum F1?** v1 scores 0.90, so this allows normal variation but catches real decline.
- **Why check accuracy as well as fairness?** A fair but inaccurate model should not go live.
- **Why hold out 30% of the data?** It becomes the downturn batch, which must be large enough to retrain on.
- **How do I decide that a feature has drifted?** With a Kolmogorov-Smirnov test for numbers and a chi-square test for categories. A p-value below 0.05 means the change is unlikely to be chance.

## How it works

```text
Prepare → Train → Audit → Register → Gate
                                      ├── fail → Blocked
                                      └── pass → Production → Monitor
                                                                ├── healthy → Keep model
                                                                └── alert → Retrain → back to Audit
```

- **To go live,** a model needs approval gaps of at most 0.05 **and** macro F1 of at least 0.85.
- **To trigger retraining,** one problem is enough: more than 30% of features drift, **or** rolling macro F1 falls below 0.85.

In my run, both problems appeared: 4 of 11 features drifted (36%), and rolling F1 fell to 0.757.

## How I simulated the downturn

I take the 30% of applicants v1 never trained on (13,498 people) and change two things:

- **Covariate drift (the applicants change):** on average, income falls 15%, interest rates rise 1.5 points and credit scores drop 20 points. I then recalculate each loan's share of income.
- **Concept drift (the rule changes):** loans above 35% of income are now rejected.

The changes are modest and vary from person to person, as they would in real life. Approvals fall from 22% to 18%. The pipeline found exactly the four features I changed, and no others.

## Run it

Requires Python 3.12. Save the [Kaggle dataset](https://www.kaggle.com/datasets/taweilo/loan-approval-classification-data) as `data/raw/loan_data.csv`, then:

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .

python scripts/run_pipeline.py    # full pipeline, under a minute
python -m pytest                  # tests
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000    # model versions, at http://127.0.0.1:5000
```

Open `reports/drift_report.html` for the drift report. SHAP charts are in `reports/v1-baseline` and `reports/v2-retrained`.

## Project structure

```text
fair-loan-pipeline/
├── configs/
│   └── config.yaml          # Paths, hyperparameters and thresholds
├── data/
│   ├── raw/                 # Original Kaggle CSV
│   ├── reference/           # Reference snapshot for drift checks
│   └── production/          # Simulated production batch
├── notebooks/
│   ├── 01-eda.ipynb         # Data exploration
│   └── 02-experiments.ipynb # Tests behind the design choices
├── src/fair_loan/
│   ├── config.py            # Load configuration
│   ├── data.py              # Load, clean and split data
│   ├── schema.py            # Feature types
│   ├── train.py             # Preprocessing, training, cross-validation
│   ├── fairness.py          # Fairness metrics and mitigation
│   ├── explain.py           # SHAP explanations
│   ├── registry.py          # MLflow logging and model versions
│   ├── gate.py              # Promotion decision
│   ├── simulate.py          # Simulated drift
│   └── monitoring.py        # Drift report and retraining trigger
├── scripts/
│   └── run_pipeline.py      # Runs the full pipeline
├── tests/                   # Data, gate and monitoring tests
├── reports/                 # Generated reports and plots
├── pyproject.toml
└── requirements.txt
```

All settings and limits are in [configs/config.yaml](configs/config.yaml).

## Limitations

- **v2 passes narrowly.** Over 10 other splits it averaged 0.851, and half would have been blocked. It needs more recent data.
- **Reweighting changed little.** The gaps were already within the limit, so it is a safeguard, not a fix.
- **Error rates still differ by age,** by about 6 percentage points. I report this, but the gate does not block on it.
- **The downturn is simulated.** It shows that the pipeline works, not what a real downturn would look like.
- **Approvals look unusual.** Approved applicants have lower incomes and higher interest rates. I followed the dataset's definition (1 = approved), but would confirm it with the data owner.
- **I assume the interest rate is known before the decision.** If it isn't, using it would be data leakage.

## Next steps

1. **Monitor fairness in production**, not only before release, by running the same audit on the live model's decisions.
2. **Send borderline cases to a loan officer**, with the SHAP explanation.
3. **Schedule and package it** with tools such as Airflow and Docker.

## Dataset

<details>
<summary>Dataset columns (45,000 applications, 14 variables)</summary>

| Column | Description | Type |
|---|---|---|
| `person_age` | Age of the person | Float |
| `person_gender` | Gender of the person | Categorical |
| `person_education` | Highest education level | Categorical |
| `person_income` | Annual income | Float |
| `person_emp_exp` | Years of employment experience | Integer |
| `person_home_ownership` | Home ownership status | Categorical |
| `loan_amnt` | Loan amount requested | Float |
| `loan_intent` | Purpose of the loan | Categorical |
| `loan_int_rate` | Loan interest rate | Float |
| `loan_percent_income` | Loan amount as a share of annual income | Float |
| `cb_person_cred_hist_length` | Length of credit history in years | Float |
| `credit_score` | Credit score of the person | Integer |
| `previous_loan_defaults_on_file` | Whether the person has previously defaulted | Categorical |
| `loan_status` (target) | 1 = approved, 0 = rejected | Integer |

</details>
