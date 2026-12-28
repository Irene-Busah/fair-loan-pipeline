# Fair Loan Pipeline

A loan approval model that checks itself: it must prove it is **fair and accurate** before going live, and it **retrains when the world changes**.

I explored the data first and let it drive the design. Every choice below links back to evidence in the [EDA](notebooks/01-eda.ipynb) or [experiments](notebooks/02-experiments.ipynb) notebook.

## Results at a glance

A simulated economic downturn cut the live model's macro F1 from **0.90 to 0.79**. The pipeline noticed, retrained, and recovered to **0.86**.

| | v1-baseline | v2-retrained | Limit |
|---|---|---|---|
| Tested on | Normal applicants | Downturn applicants | |
| Macro F1 | 0.901 | 0.860 | at least 0.85 |
| Approval gap: gender | 0.005 | 0.007 | at most 0.05 |
| Approval gap: age | 0.035 | 0.028 | at most 0.05 |
| **Gate** | **Passed** | **Passed** | |
| ROC-AUC | 0.978 | 0.963 | reported only |
| Equalized odds gap: age | 0.061 | 0.058 | reported only |

- **Drift:** 4 of 11 features drifted (36%), exactly the four I shifted: income, interest rate, loan share of income and credit score.
- **Explainability:** previous default drives decisions most. Features that hint at age carry only 2% (v1) and 4% (v2) of the influence.

## Design decisions

### Backed by the data

The number in brackets is the section of the [EDA notebook](notebooks/01-eda.ipynb) with the evidence.

- **Clean data:** The data has no missing values, duplicates or inconsistent labels, so I do not fill anything in, and the pipeline rejects incomplete data. (2)
- **Outliers:** Seven applicants are aged 109 to 144, which is not believable, so I remove them. I keep other extreme values because they are plausible. (3)
- **Metric:** Only 22% of applicants are approved, so a model that rejects everyone scores 0.78 accuracy but only 0.44 macro F1. I therefore judge the model by macro F1 and use stratified splits. (4)
- **Model:** Approval jumps from 20% to 55% for the largest loans relative to income. I chose XGBoost because it handles sudden jumps like this. (5)
- **Drift features:** Loan share of income, interest rate and income are the strongest numerical signals, so I shift them in the drift simulation. (5)
- **Performance bar:** The rule "no previous default" scores 0.71 macro F1 on its own, so I set the minimum well above it, at 0.85. (6)
- **Gender:** Nothing in the data reveals an applicant's gender (AUC 0.50). I leave gender out of the model and use it only to check fairness. (7)
- **Age:** Other features reveal who is under 25 (AUC 0.93), so leaving age out is not enough. I also check fairness by age and measure how much the model relies on those features. (7)
- **Age groups:** With a separate 45+ group, a fair model would fail the fairness check about 10% of the time by chance. I therefore use three groups: under 25, 25 to 34, and 35 and over. (7)

### Backed by experiments

The evidence is in the [experiments notebook](notebooks/02-experiments.ipynb).

- **Reducing bias:** I chose reweighting. A threshold optimizer narrows the age gap more (0.022 against 0.028), but it needs each applicant's age to decide and has a wider equalized odds gap.
- **Leaving out age and gender:** This does not cost accuracy, because macro F1 is 0.898 either way.
- **Retraining data:** I retrain on new data only, which averages 0.851 macro F1. Mixing in old data averages 0.824, because it teaches an outdated approval rule.

### Other choices

- **F1 minimum of 0.85:** The baseline scores 0.90, so this limit allows normal variation but catches real decline.
- **Accuracy as well as fairness:** The gate checks both, because a fair but inaccurate model should not go live.
- **30% held-out data:** This becomes the simulated production batch, which must be large enough to retrain on.
- **Drift tests:** I use Kolmogorov-Smirnov and chi-square tests with p < 0.05, because the brief asks for statistically significant drift.

## How it works

```text
Prepare → Train → Audit → Register → Gate
                                      ├── fail → Blocked
                                      └── pass → Production → Monitor
                                                                ├── healthy → Keep model
                                                                └── alert → Retrain → back to Audit
```

- **Gate:** passes if approval gaps are at most 0.05 and macro F1 is at least 0.85.
- **Alert:** fires if over 30% of features drift or rolling macro F1 falls below 0.85.

## How I simulated the downturn

I started from the 30% of applicants the baseline never saw (13,498 people), then changed two things:

| Drift | What changed | How |
|---|---|---|
| **Covariate:** the applicants | Income | Down 15% on average |
| | Interest rate | Up 1.5 points on average |
| | Credit score | Down 20 points on average |
| | Loan share of income | Recalculated from the new income |
| **Concept:** the approval rule | Loan decision | Loans above 35% of income are now rejected |

- **Realistic:** the changes tell one story, and vary per applicant from half to one and a half times the average.
- **Subtle:** the shifts are modest, and the approval rate falls from 22% to 18%.
- **Repeatable:** a fixed seed gives the same batch every run.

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
- **Error rates still differ by age.** The equalized odds gap is about 0.06; it is reported, not gated.
- **Approvals look unusual.** Approved applicants have lower incomes and higher interest rates. I followed the dataset's definition (1 = approved), but would confirm it with the data owner.
- **Interest rate is assumed to be known before the decision.** If not, using it would be data leakage.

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
