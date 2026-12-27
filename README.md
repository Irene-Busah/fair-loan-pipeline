# Fair Loan Pipeline

An end-to-end machine learning pipeline that predicts loan approval, audits the model for fairness, detects production drift, and retrains under a promotion gate.

I explored the data before building anything, and let the findings drive the design. The full analysis is in the [EDA notebook](notebooks/01-eda.ipynb), and the sections below link each decision back to it.

## Quick start

Requires Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Download the [dataset from Kaggle](https://www.kaggle.com/datasets/taweilo/loan-approval-classification-data), save it as `data/raw/loan_data.csv`, then run:

```bash
python scripts/run_pipeline.py                                      # full pipeline, under a minute
python -m pytest                                                    # tests
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001       # model versions, at http://127.0.0.1:5001
```

The drift report is saved to `reports/drift_report.html`, and the SHAP charts to a folder for each model version.

## How it works

```text
raw data → train v1 → audit → gate → production
                                         ↓
              simulated downturn → drift and F1 check
                                         ↓ alert
                      train v2 → audit → gate → production
```

1. **Train:** fit an XGBoost model and log it to MLflow.
2. **Audit:** reduce bias by reweighting, measure fairness across groups, and explain decisions with SHAP.
3. **Gate:** promote the model only if its approval rate gaps are at most 0.05 and its macro F1 is at least 0.85.
4. **Monitor:** compare a simulated production batch with the reference data using Evidently.
5. **Retrain:** if more than 30% of features drift or rolling macro F1 falls below 0.85, train a new version and send it through the same audit and gate.

## Results

| | v1-baseline | v2-retrained |
|---|---|---|
| Tested on | Normal applicants | Downturn applicants |
| Macro F1 | 0.901 | 0.860 |
| ROC-AUC | 0.978 | 0.963 |
| Approval rate gap: gender | 0.005 | 0.007 |
| Approval rate gap: age band | 0.035 | 0.028 |
| Equalized odds gap: gender | 0.007 | 0.008 |
| Equalized odds gap: age band | 0.061 | 0.058 |
| SHAP influence of age proxies | 1.8% | 4.0% |
| Gate | Passed | Passed |

- **Drift was detected:** 4 of 11 features (36%) drifted: income, interest rate, loan share of income and credit score. These are exactly the four that were shifted.
- **Retraining helped:** on the same downturn applicants, macro F1 rose from 0.790 with v1 to 0.860 with v2.
- **Decisions rest on financial factors:** previous default is the strongest driver in both versions, and no age proxy is among the top five features.

## Dataset

45,000 loan applications and 14 variables.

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

## From data to decisions

Each finding comes from the named section of the [EDA notebook](notebooks/01-eda.ipynb).

| What the data showed | What I decided | Notebook section |
|---|---|---|
| There are no missing values, duplicates or inconsistent labels. | No imputation. The pipeline rejects data with missing values, because they would signal a problem upstream. | Structure and Data Quality |
| Seven applicants are aged 109 to 144, some with over 100 years of work experience. | Remove applicants over 100. Keep other extreme values, such as high incomes, because they are plausible. | Outliers and Impossible Values |
| Only 22% of loans are approved. Rejecting everyone scores 0.78 accuracy but 0.44 macro F1. | Use macro F1 and ROC-AUC instead of accuracy, with stratified splits. | Target Balance |
| Approval jumps from 20% to 55% in the top fifth of loan share of income. | Use XGBoost, because the pattern is not a straight line. | Numerical Features |
| Credit score looks useless alone (AUC 0.49). Among applicants with no previous default, approval falls from 64% to 36% as the score rises. | This also favours XGBoost, which can combine features. | Numerical and Categorical Features |
| Loan share of income, interest rate and income are the strongest numerical signals. | Shift these, along with credit score, when simulating drift. | Numerical Features |
| No applicant with a previous default was approved. This rule alone scores 0.71 macro F1. | The model must clearly beat 0.71, so I set the minimum at 0.85. | Categorical Features |
| Other features cannot reveal gender (AUC 0.50). | Exclude gender from the model, which fully removes its influence. Keep it for auditing. | Sensitive Groups |
| Other features can reveal whether someone is under 25 (AUC 0.93). | Exclude age, but do not rely on that alone: audit results by age band and check the age proxies with SHAP. | Sensitive Groups |
| With a separate 45+ band, a perfectly fair model would fail the 0.05 limit about 10% of the time by chance. With three bands, it almost never would. | Gate on gender and three age bands (`<25`, `25-34`, `35+`). Report 45+ and education without gating on them. | Sensitive Groups |

### Other decisions

These come from the assessment brief, or from tests I ran because the EDA could not settle them. The first three are in the [experiments notebook](notebooks/02-experiments.ipynb).

| Decision | Why |
|---|---|
| Mitigate bias by reweighting | It never needs an applicant's age or gender to make a decision. A threshold optimizer does. In my comparison it narrowed the age approval gap more (0.022 against 0.028), but had a wider equalized odds gap (0.064 against 0.050) and a slightly lower macro F1 (0.893 against 0.898). |
| Leave age and gender out of the model | It costs no accuracy: macro F1 is 0.898 with or without them. It does not shrink the gaps either, so every model is still audited by group. |
| Retrain on new data only | Over 10 splits it averaged 0.851 macro F1, against 0.824 with old and new data together. The old data teaches a rule that no longer applies. |
| Set the F1 minimum at 0.85 | The baseline scores about 0.90, so this allows for normal variation but still catches real decline. |
| Also block promotion on low F1 | A model that is fair but inaccurate should not go live either. |
| Simulate an economic downturn | Incomes fall while rates rise, which is more realistic than random changes. The bank also starts rejecting loans above 35% of income, which changes the approval rule itself. |
| Hold out 30% of the data | It also becomes the production batch, and a larger batch gave more stable retraining. |
| Test drift with Kolmogorov-Smirnov and chi-square (p < 0.05) | The brief asks for statistically significant drift. |

## Assumptions and limitations

- **Meaning of approval:** approved applicants tend to have lower incomes, higher interest rates and larger loans for their income, which is unusual. I followed the dataset's definition (1 = approved), but would confirm it with the data owner before real use.
- **Interest rate:** I assume it is quoted before the decision. If it were set afterwards, using it would be data leakage.
- **Reweighting had a small effect:** the age gap was already within the limit and only moved from 0.036 to 0.035 for v1, and did not improve for v2. I kept it as a low-cost safeguard, not as proof that bias was removed.
- **Equalized odds is reported, not gated:** the age gap is about 0.06, so error rates still differ between age bands.
- **v2 passes narrowly:** its 0.860 is at the top of the range I saw. Over 10 other splits of the production batch, retrained models averaged 0.851, and half fell below the 0.85 minimum, so the gate would have blocked them. I would want more recent data before relying on v2.
- **Drift is simulated:** real drift would be less tidy, and true loan outcomes would arrive later than the predictions.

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

All thresholds and settings are in [configs/config.yaml](configs/config.yaml).

## Future improvements

- Schedule the monitoring steps with a tool such as Airflow, and send alerts to the team.
- Package the pipeline with Docker.
- Add human approval before a new version goes live.
- **Monitor fairness in production.** The pipeline audits each model before release, but only drift and F1 afterwards. Tracking the approval and error rate gaps on live batches, and alerting when they pass the limit, would catch a model that becomes unfair later.
- **Send borderline cases to a person.** Applicants close to the cut-off could be reviewed by a loan officer, with the SHAP explanation alongside, and the outcomes checked by group.
