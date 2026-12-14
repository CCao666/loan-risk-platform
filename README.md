# Loan Risk Platform

An end-to-end loan-default modeling and approval-policy backtesting project built on **2.26 million Lending Club loans** from 2007 to 2018.

## Architecture

~~~mermaid
flowchart LR
    CSV["Lending Club CSV<br/>2.26M loans"] -->|Airflow ingestion DAG| RAW[("PostgreSQL<br/>Raw loans")]
    RAW -->|dbt| MART[("analytics.fct_loan_features<br/>1.35M finished loans")]
    MART -->|Saved random split| MODELS["Four model families<br/>400K train · 100K test"]
    MODELS --> TRACK["MLflow experiment tracking"]
    MODELS --> SHAP["SHAP feature explanations"]
    MODELS --> API["FastAPI scoring service"]
    MART --> PSI["PSI drift monitoring"]
    MART --> RULES["FICO / DTI rule backtest"]
    MODELS --> POLICY["Matched-approval policy backtest"]
    RULES --> POLICY
    POLICY --> ROBUST["Paired bootstrap<br/>and monthly results"]
~~~

## What each step does

| Step | What it does | Tools |
|---|---|---|
| Ingestion | Loads **2,260,668** records in batches of 100,000 and refreshes the raw table in a transaction | Airflow, PostgreSQL |
| Transformation | Types the raw fields, derives credit history length, and labels **1,348,099** finished loans | dbt |
| Modeling | Compares one configuration per family on the saved random holdout | scikit-learn, XGBoost, LightGBM |
| Explainability | Measures SHAP contributions for XGBoost and LightGBM on the same 1,000 loans | SHAP |
| Serving | Scores a loan application and returns a risk band | FastAPI, Docker |
| Monitoring | Compares feature distributions for loans issued through 2015 and from 2016 onward | PSI |
| Approval policies | Compares rules and model scores at matched approval volumes, with bootstrap intervals and monthly breakdowns | pandas, NumPy |

## Results

The recorded model comparison used **400,000 training loans** and **100,000 test loans**. Precision, recall, and F1 below use a score threshold of **0.50**.

| Model | Imbalance handling | ROC-AUC | PR-AUC | KS | Precision | Recall | F1 | Fit time |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| XGBoost | None | **0.7266** | **0.3922** | **0.3315** | 0.5580 | 0.0854 | 0.1482 | 10.68 s |
| LightGBM | None | 0.7259 | 0.3911 | 0.3311 | 0.5572 | 0.0816 | 0.1424 | 6.74 s |
| Random forest | Class weighting | 0.7147 | 0.3773 | 0.3133 | 0.3165 | 0.6757 | 0.4311 | 42.28 s |
| Logistic regression | Class weighting | 0.7137 | 0.3735 | 0.3144 | 0.3175 | 0.6765 | 0.4322 | 7.67 s |

- **Model ranking:** XGBoost led by ROC-AUC. LightGBM finished within 0.0008 ROC-AUC and fitted in 6.74 seconds on the same machine.
- **Feature drift:** 25 of 26 features were stable. Application type had the largest PSI at **0.22634**, a moderate shift.

[Model comparison metrics](reports/model_comparison.csv) · [PSI report](reports/drift_report.md)

### What drives default risk

Interest rate and loan term ranked first and second in both models. The two models shared all ten top features, with a rank correlation of **0.992** across 26 features.

![SHAP feature importance for XGBoost and LightGBM](reports/shap/feature_comparison.png)

[XGBoost SHAP distribution](reports/shap/xgboost_shap.png) · [LightGBM SHAP distribution](reports/shap/lightgbm_shap.png) · [Feature importance values](reports/shap/feature_comparison.csv)

### Improvement over the FICO/DTI rule

At the same **97.50% approval rate**, each policy approved **56,499** of the **57,945** eligible loans in the random holdout.

| Policy | Approved loans | Defaults among approved | Default rate | Fewer defaults vs. rule | Default-rate reduction vs. rule (95% CI) |
|---|---:|---:|---:|---:|---|
| FICO/DTI rule | 56,499 | 8,426 | 14.91% | — | Baseline |
| XGBoost | 56,499 | 8,223 | 14.55% | **203** | **0.36 pp** (0.27–0.44 pp) |
| LightGBM | 56,499 | 8,230 | 14.57% | **196** | **0.35 pp** (0.27–0.44 pp) |

![Approval rate versus default rate at matched approval volumes](reports/policy_backtest/approval_vs_default.png)

Both models had lower observed default rates than the rule at each of four matched approval rates. The paired 95% bootstrap intervals for the difference between the models included zero at every rate. The separate rule notebook compares threshold policies on a time-based holdout.

[Matched-approval results](reports/policy_backtest/matched_approval.csv) · [Bootstrap figure](reports/policy_robustness/bootstrap_intervals.png) · [Interval estimates](reports/policy_robustness/bootstrap_intervals.csv) · [Monthly figure](reports/policy_robustness/monthly_robustness.png) · [Rules notebook](reports/rules/lending_decision_rules.executed.ipynb)

### Loss given default and exposure at default

The standalone [LGD and EAD module](modeling/lgd_ead.py) complements PD scoring. LGD uses the mean share of outstanding principal lost after net recoveries on charged-off training loans. EAD uses linear regression to estimate the share of funded principal outstanding at charge-off and converts that share to dollars. The CSV provides a principal balance proxy calculated as funded principal minus principal repaid.

The first **50,000 CSV rows** yielded **2,662 training loans** and **661 test loans** after filtering to eligible charge-offs and matching loan IDs to the saved random split.

| Test metric | Estimate | Training-mean EAD baseline |
|---|---:|---:|
| LGD mean absolute error | **7.42 pp** | — |
| EAD amount mean absolute error | **$2,185** | $2,653 |
| EAD rate mean absolute error | **14.82 pp** | 17.29 pp |

The fitted LGD rate was **90.39%**. Linear regression reduced the EAD dollar error by **17.6%** versus applying the training mean EAD rate to each loan's funded amount.

## Screenshots

**Airflow ingestion** · Two successful warehouse refreshes, each loading 2,260,668 raw loans. [Run records](reports/airflow_refresh.json)

**MLflow experiment tracking** · Recorded local modeling runs.

![MLflow experiment runs](docs/images/mlflow_runs.png)

**FastAPI scoring** · The example prediction returned a default score of **0.1199** and the **low** risk band.

## Key design decisions

- **Application-time features.** The model uses fields available at application or origination. The label comes from the final loan status.
- **Recorded random split.** Seed **42** selects the stratified train/test split. Saved loan IDs fix membership and order.
- **Equal approval budgets.** The rule sets each operating point. Each model approves the same number of loans from lowest to highest predicted risk.
- **Loan maturity.** The policy comparison covers historically funded test loans whose full terms ended by **March 31, 2019**.
- **Shared preprocessing.** The saved model carries the feature transformations used by the scoring API. Training uses the recorded split and its fitted preprocessing.
- **Transactional refresh.** Airflow writes raw CSV fields as text in one transaction. dbt handles typing and outcome definitions downstream.

## Running it locally

**Requirements:** Docker Compose, Python 3.10 or later, the Lending Club accepted-loans CSV, and the saved experiment artifacts under **reports/**.

1. Place **accepted_2007_to_2018Q4.csv.gz** under **data/raw/**.
2. Start PostgreSQL and Airflow with **docker compose up --build -d db airflow**. Open [Airflow](http://localhost:18081) and manually trigger **refresh_loan_warehouse** to load the raw table.
3. Run **bash run_pipeline.sh** to execute dbt, fit the four models, and generate SHAP, PSI, and approval robustness reports. The command reads **reports/loan_split.csv** and the fitted preprocessing from **reports/model.joblib**.
4. Use **docker compose up --build -d api mlflow** for the [scoring API](http://localhost:18001/docs) and the [experiment UI](http://localhost:5002).

### Standalone LGD and EAD sample

With the modeling dependencies installed and the local CSV and saved split in place, run this command from the project root. It writes the model and metrics to `reports/experiments/lgd_ead_simple/`.

~~~bash
python -m modeling.lgd_ead --max-rows 50000
~~~

## Tests

[Pipeline smoke CI](.github/workflows/smoke.yml) runs on pushes, pull requests, and manual dispatches. It generates 1,200 synthetic loans, trains four models on a seeded split, checks the reports, and uploads the smoke outputs.

~~~bash
python3 scripts/ci_smoke.py
~~~

**Local warehouse check**

Run a small-sample end-to-end check against the local warehouse and saved split:

~~~bash
python3 scripts/smoke_pipeline.py
~~~

The [smoke runner](scripts/smoke_pipeline.py) samples up to 12,000 raw rows and runs the full sequence in a separate Compose database. It verifies the four model records and report files, then stops the sample database. The verified run used **10,127 raw rows**, **5,820 feature rows**, and a **1,680 / 448** train/test subset. Results and **smoke_validation.json** are written under **reports/experiments/**.

## Project structure

~~~text
dags/                  Manual Airflow ingestion
ingestion/             Chunked PostgreSQL loader
warehouse/             dbt sources, staging, and feature mart
modeling/              Training, SHAP, PSI, policy tests, API, and tracking
notebooks/             Approval-rule analysis
reports/               Experiment results and figures
scripts/               Isolated small-sample check
docs/images/           Local service screenshots
run_pipeline.sh        dbt, training, and reports
compose.yaml           Local warehouse and services
~~~
