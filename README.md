# Fair Loan Pipeline

An end-to-end machine learning pipeline that predicts loan approval, audits the model for fairness, detects production drift, and retrains under a promotion gate.

> **Status:** in progress. Setup is complete and data exploration is under way.

## Approach

1. **Train:** fit a baseline XGBoost model and log it to MLflow.
2. **Audit:** measure fairness across demographic groups, mitigate bias, and explain decisions with SHAP.
3. **Monitor:** simulate a drifted production batch and compare it with the reference data using Evidently.
4. **Retrain:** train a new version if more than 30% of features drift or the F1-score falls below the agreed minimum.
5. **Gate:** block promotion of any model that exceeds the fairness threshold.

## Dataset

[Loan Approval Classification Data](https://www.kaggle.com/datasets/taweilo/loan-approval-classification-data) from Kaggle: 45,000 records and 14 variables.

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

### Key findings

- There are no missing values or duplicate rows, but a few ages are impossible (up to 144).
- Only 22% of loans are approved, so macro F1 is more informative than accuracy.
- No applicant with a previous default was approved, compared with 45% of other applicants.
- Approval rates are almost identical by gender and differ by up to 2.7 percentage points between age groups.
- Approved applicants tend to have lower incomes and higher interest rates, which is unusual for approvals. We follow the dataset's official definition of the target.

## Design decisions

| Decision | Why |
|---|---|
| Remove applicants aged over 100 | Seven rows have impossible ages (109 to 144), so they are data errors. |
| Keep other extreme values, such as high incomes | They are plausible, and tree models are not very sensitive to extreme values. |
| Use macro F1 and ROC-AUC, not accuracy | Rejecting everyone would score 78% accuracy but only 0.44 macro F1. |
| Use stratified splits | Every split keeps the 22% approval rate. |
| Gate on gender and three age bands (`<25`, `25-34`, `35+`) | With a separate 45+ band, a fair model would fail the 0.05 limit about 10% of the time by chance, against almost never with three bands. |
| Report education and 45+ without gating on them | The smallest groups are too small for a reliable pass or fail. |
| Exclude gender from the model inputs | It adds no signal and other features do not reveal it. It is kept for auditing only. |
| Exclude age from the model inputs | Using it directly is hard to justify in lending, and removing age and gender did not reduce macro F1 (0.90 either way). It is kept for auditing only. |
| Set the minimum macro F1 (SLA) at 0.85 | It is well above the 0.71 scored by a simple "no previous default" rule, and leaves a 0.05 margin below the 0.90 the model achieves. |
| Mitigate bias by reweighting the training data | It does not need an applicant's age or gender to make a decision. A threshold optimizer does, and it gave no clear fairness gain in our tests while lowering macro F1. |
| Block promotion on low macro F1 as well as on unfairness | A model that is fair but inaccurate should not go live either. |
| Simulate an economic downturn | Lower incomes, higher rates and lower credit scores shift together, which is more realistic than random changes. The bank also starts rejecting loans above 35% of income. |
| Hold out 30% of the data, not 20% | The held-out data also becomes the simulated production batch, and a larger batch gave more stable retraining results. |
| Detect drift with statistical tests (Kolmogorov-Smirnov and chi-square, p < 0.05) | They answer whether a change is statistically significant. |
| Compute rolling F1 over windows of 2,000 applicants | Smaller windows would react more to chance. |

## Assumptions and limitations

- **Interest rate:** we assume `loan_int_rate` is a rate quoted before the approval decision. If it were set afterwards, using it would be data leakage.
- **Credit score:** `credit_score` shows almost no relationship with approval overall (AUC 0.49). Among applicants with no previous default, higher scores are linked to *fewer* approvals (AUC 0.40). This is the opposite of what we would expect in lending, so results may not carry over to real loan data.
- **Age proxies:** work experience and credit history reveal age, so removing age would not remove its influence. We audit predictions by age band instead.
- **Small mitigation effect:** the baseline is already within the 0.05 limit, so reweighting changes little. In repeated cross-validation, the average age gap went from 0.028 to 0.026, with no loss in macro F1.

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
│   └── 01-eda.ipynb         # Data exploration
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
├── tests/
├── reports/                 # Generated reports and plots
├── pyproject.toml
└── requirements.txt
```

## Setup

Requires Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Download the dataset from Kaggle and save it as `data/raw/loan_data.csv`.