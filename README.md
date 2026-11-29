# Credit Model Degradation Monitor

An end-to-end Machine Learning monitoring project for credit score classification. The project combines a saved HistGradientBoosting classifier, a FastAPI backend with a SQLite database, a React + TypeScript monitoring dashboard, monthly model performance reports, data drift analysis, FDR-corrected and effect-size-gated drift findings, prediction/label drift, data-quality tracking, a retraining simulation, and degradation alerts.

The system uses the Kaggle **Credit Score Classification** dataset (`train.csv`) and separates two concerns:

1. **Prediction:** estimate whether a customer's credit score is `Poor`, `Standard`, or `Good`.
2. **Monitoring:** measure model performance month by month and detect changes in input feature distributions.

> Data drift indicates that feature distributions have changed. It does not automatically prove that model performance has degraded, and degradation can happen without any data drift. Drift should be interpreted together with monthly model metrics and degradation alerts. This project's real-data results show exactly that second case (see section 11).

---

## 1. Problem Statement

ML models can lose effectiveness after deployment even when the original training code remains unchanged. Input data may change, customer behaviour may shift, or the relationship between features and the target may evolve.

This project addresses the problem in the context of credit score classification:

- Predict the credit score class (`Poor` / `Standard` / `Good`) for an individual customer.
- Compare model performance across monthly monitoring windows (May to August).
- Detect numerical and categorical distribution drift between training data and each monitoring month.
- Apply statistical correction for multiple drift tests and an effect-size gate so large samples do not flag everything as drift.
- Raise a degradation alert when macro-F1 or ROC-AUC fall below the validation baseline by a defined threshold, and only treat the drop as real when it is outside sampling noise.
- Estimate how much retraining on newer months would recover.

---

## 2. Project Objectives

- Build a 3-class classification model for `Credit_Score`.
- Clean a deliberately dirty dataset reproducibly (see sections 6 and 7).
- Preserve and serve the trained model and preprocessing pipeline through an API, with versioned artifacts.
- Expose model health and baseline evaluation metrics.
- Create monthly performance reports with bootstrap confidence intervals.
- Detect numerical drift with the two-sample Kolmogorov-Smirnov test and PSI.
- Detect categorical drift with chi-squared contingency tests, Cramér's V and PSI.
- Apply Benjamini-Hochberg false discovery rate correction and require a PSI effect size before calling a feature drifted.
- Display drift, performance and alert status in a web dashboard with loading, error, empty and retry states.
- Store users, sessions, prediction history and monitoring events in SQLite.
- Verify the ML core with pytest and the API/auth flow with FastAPI `TestClient` tests.

---

## 3. Key Features

### Prediction

- 22-field customer prediction form (17 numeric inputs, 1 loan-type text field, 4 categorical selects).
- Saved HistGradientBoosting pipeline (preprocessing + classifier in a single scikit-learn `Pipeline`).
- Predicted label (`Poor`, `Standard`, `Good`), confidence, and the full probability vector from `predict_proba`.
- Pydantic validation with value ranges and HTTP 422 responses for invalid input.
- HTTP 503 responses when the model artifacts are unavailable.
- Email/username login, registration, logout, and protected ML APIs (Argon2 + server-side sessions).
- Every prediction is stored in SQLite and shown in a per-user history table.

### Monitoring Dashboard

- Baseline accuracy, macro-F1, balanced accuracy and ROC-AUC cards.
- Monthly performance charts and sortable tables.
- Static-vs-retrained model comparison.
- Prediction drift, label drift and data-quality tables.
- Numerical and categorical drift tables and PSI charts.
- Raw-significant vs PSI-gated drift counts.
- Stable / Watch / Warning / Critical alert history with 95% confidence intervals.
- Light and dark themes.

### Backend and Reporting

- FastAPI versioned API under `/api/v1`.
- CSV/JSON report services fed by one reproducible pipeline (`python -m mlmon.pipeline`).
- SQLite database created automatically (`backend_monitoring.db`).
- `POST /monitoring/evaluate` to score a labelled production batch against the baseline and the training reference.
- CORS configuration for local frontend origins.
- Model registry with versioned artifacts (`artifacts/models/vNNN`) and a retraining CLI.

---

## 4. Technology Stack

| Area | Technologies |
|---|---|
| Data and analysis | Python, Pandas, NumPy |
| Machine learning | scikit-learn (HistGradientBoosting, RandomForest), SciPy |
| Drift correction | Benjamini-Hochberg FDR implemented in `mlmon/drift.py` (no statsmodels dependency) |
| Model persistence | Joblib |
| Backend API | FastAPI, Pydantic, Uvicorn |
| Authentication | Argon2 password hashing, database-backed sessions, HttpOnly cookies |
| Database | SQLAlchemy + SQLite |
| Backend testing | pytest, FastAPI TestClient, httpx |
| Frontend | React 18, TypeScript, Vite |
| Frontend HTTP client | Axios |
| Charts | Recharts |
| Icons | Lucide React |
| Deployment | Docker (multi-stage), docker-compose, GitHub Actions CI |

---

## 5. Project Folder Structure

```text
.
├── artifacts/
│   ├── latest.json                  # points at the active model version
│   ├── feature_schema.json          # numeric ranges and category levels of the training reference
│   ├── reference_sample.csv.gz      # 20,000-row training reference used for live drift checks
│   └── models/v001/
│       ├── model.joblib             # preprocessing + classifier pipeline
│       └── metadata.json            # model type, months used, baseline metrics, thresholds
├── backend/
│   └── app/
│       ├── api/v1/endpoints/        # auth, predictions, models, monitoring, drift, alerts, degradation, health
│       ├── core/                    # settings, security (Argon2, session tokens), logging
│       ├── db/                      # SQLAlchemy models, session, repositories
│       ├── ml/artifacts.py          # loads the latest registered model
│       ├── schemas/
│       └── services/
├── data/
│   └── raw/train.csv                # Kaggle Credit Score Classification (100,000 x 28)
├── frontend/
│   ├── src/
│   │   ├── auth/                    # AuthContext, Login/Signup pages
│   │   ├── services/api.ts
│   │   ├── App.tsx
│   │   ├── types.ts
│   │   └── index.css
│   └── package.json
├── mlmon/                           # ML core
│   ├── config.py                    # features, thresholds, paths
│   ├── data.py                      # cleaning + feature engineering
│   ├── drift.py                     # KS / chi2 / PSI / BH-FDR
│   ├── metrics.py                   # macro-F1, AUC, bootstrap CI
│   ├── modeling.py                  # pipeline, model selection, model registry
│   ├── monitoring.py                # monthly performance, alerts, quality, retrain simulation
│   ├── pipeline.py                  # end-to-end run
│   ├── retrain.py                   # register a new model version
│   └── synthetic.py                 # offline stand-in with the same schema (tests/demos only)
├── reports/                         # generated CSV/JSON reports
├── tests/
├── Dockerfile
├── docker-compose.yml
├── Makefile
├── requirements.txt
└── README.md
```

---

## 6. Dataset Description

The project uses the Kaggle **Credit Score Classification** file at `data/raw/train.csv`.

- Raw dataset shape: **100,000 rows × 28 columns**
- Entities: **12,500 customers**, each observed in **exactly 8 monthly rows** (January to August) = 100,000 rows
- Month column: month names (`January` … `August`); no year is given
- Target: `Credit_Score`
- Raw target distribution:
  - `Standard`: 53,174 (53.17%)
  - `Poor`: 28,998 (29.00%)
  - `Good`: 17,828 (17.83%)
- No duplicate rows and no duplicate `ID` values.
- Kaggle's separate `test.csv` has no labels, so it is not used.

### The 28 raw columns

| Group | Columns |
|---|---|
| Identifiers / PII | `ID`, `Customer_ID`, `Name`, `SSN` |
| Time | `Month` |
| Demographic / account | `Age`, `Occupation`, `Annual_Income`, `Monthly_Inhand_Salary`, `Num_Bank_Accounts`, `Num_Credit_Card`, `Interest_Rate`, `Num_of_Loan`, `Type_of_Loan` |
| Payment behaviour | `Delay_from_due_date`, `Num_of_Delayed_Payment`, `Changed_Credit_Limit`, `Num_Credit_Inquiries`, `Payment_of_Min_Amount`, `Payment_Behaviour` |
| Credit position | `Credit_Mix`, `Outstanding_Debt`, `Credit_Utilization_Ratio`, `Credit_History_Age`, `Total_EMI_per_month`, `Amount_invested_monthly`, `Monthly_Balance` |
| Target | `Credit_Score` |

All columns are read as text on load (`dtype=str`) because many numeric columns contain non-numeric junk (section 7).

---

## 7. Flaws in the Raw Dataset

The raw file is intentionally dirty. These are the flaws found by profiling the 100,000 rows, with the exact share of affected rows.

### Embedded junk in numeric columns

| Column | Flaw | Rows affected |
|---|---|---:|
| `Age` | Trailing underscore (`28_`) | 4.94% |
| `Annual_Income` | Trailing underscore | 6.98% |
| `Num_of_Loan` | Trailing underscore | 4.78% |
| `Num_of_Delayed_Payment` | Trailing underscore | 2.74% |
| `Changed_Credit_Limit` | Lone `_` instead of a number | 2.09% |
| `Outstanding_Debt` | Trailing underscore | 1.01% |
| `Amount_invested_monthly` | Wrapped junk such as `__10000__` | 4.30% |
| `Monthly_Balance` | Wrapped junk such as `__-333333333333333333333333333__` | 0.01% |

### Impossible or absurd values

| Column | Observed range | Valid range used | Rows outside range |
|---|---|---|---:|
| `Age` | -500 to 8,698 | 14 to 100 | 2.78% |
| `Annual_Income` | up to 24.2 million | 0 to 1,000,000 | 0.96% |
| `Num_Bank_Accounts` | -1 to 1,798 | 0 to 20 | 1.33% |
| `Num_Credit_Card` | 0 to 1,499 | 0 to 20 | 2.26% |
| `Interest_Rate` | 1 to 5,797 | 0 to 60 | 2.03% |
| `Num_of_Loan` | -100 to 1,496 | 0 to 12 | 4.35% |
| `Num_of_Delayed_Payment` | -3 to 4,397 | 0 to 40 | 1.38% |
| `Num_Credit_Inquiries` | 0 to 2,597 | 0 to 50 | 1.63% |
| `Total_EMI_per_month` | up to 82,330 | 0 to 5,000 | 2.99% |
| `Amount_invested_monthly` | up to 10,000 (junk token) | 0 to 5,000 | 4.30% |
| `Monthly_Balance` | down to -3.3 × 10²⁶ | -10,000 to 100,000 | 0.01% |

### Missing values

| Column | Missing | Form |
|---|---:|---|
| `Monthly_Inhand_Salary` | 15.00% | blank |
| `Type_of_Loan` | 11.41% | blank |
| `Name` | 9.98% | blank |
| `Credit_History_Age` | 9.03% | the text `NA` |
| `Num_of_Delayed_Payment` | 7.00% | blank |
| `Amount_invested_monthly` | 4.48% | blank |
| `Num_Credit_Inquiries` | 1.96% | blank |
| `Monthly_Balance` | 1.20% | blank |

### Junk placeholder tokens in categorical columns

| Column | Junk token | Rows affected |
|---|---|---:|
| `Credit_Mix` | `_` | 20.20% |
| `Payment_Behaviour` | `!@9#%8` | 7.60% |
| `Occupation` | `_______` | 7.06% |
| `SSN` | `#F%$D@*&8` | 5.57% |

### Structural problems

- **Text-encoded durations:** `Credit_History_Age` is stored as `"26 Years and 7 Months"`.
- **Multi-valued text:** `Type_of_Loan` holds free text such as `"Auto Loan, and Credit-Builder Loan"` (6,261 distinct strings).
- **PII and identifiers:** `Name`, `SSN`, `ID`, `Customer_ID` are not predictive features and `Name`/`SSN` are personal data.
- **Unstable "static" fields:** `Age` takes more than one distinct value within 66.46% of customers (junk values and small month-to-month changes), while valid `Occupation` values are fully consistent within each customer (0% conflicts).
- **Repeated entities:** every customer appears 8 times, which makes row-level independence assumptions optimistic.
- **Class imbalance:** `Good` is only 17.83% of rows.
- **No year in `Month`:** only the month name, so time order is January → August only.

---

## 8. Data Preprocessing and Feature Engineering

The cleaned dataset is created by `mlmon/data.py::clean()` with the following steps, in this order. The same function is used by training, monitoring and the API.

### Cleaning

1. **Load as text** so nothing is silently coerced.
2. **Strip junk from numeric columns:** remove `_` and `,` characters, then `pd.to_numeric(errors="coerce")`.
3. **Apply validity bounds per numeric column** (the "valid range used" column in section 7). Anything outside the bounds, non-numeric, or blank becomes `NaN`. The pre-imputation flag is kept per row to measure data quality later.
4. **Categorical junk to `Unknown`:** `_`, `_______`, `!@9#%8`, `#F%$D@*&8` and blanks become the explicit level `Unknown`.
5. **Parse `Credit_History_Age`** with a regex into `Credit_History_Age_Months = years × 12 + months`. `NA` stays missing (9.03%).
6. **Parse `Month`** to `Month_idx` 1–8 and a clean month name.
7. **Repair static attributes from the same customer's other months.** `Age`, `Annual_Income`, `Monthly_Inhand_Salary`, `Num_Bank_Accounts`, `Num_Credit_Card`, `Interest_Rate`, `Num_of_Loan` are filled with the customer's median; `Occupation` is filled from the customer's other rows. After this step these fields have no missing values.
8. **Encode the target:** `Poor = 0`, `Standard = 1`, `Good = 2`.
9. **Drop identifiers and PII** from the model input: `ID`, `Customer_ID`, `Name`, `SSN` (and the raw `Type_of_Loan` and `Credit_History_Age` text after they are converted into numeric features).

### Feature engineering ("feature extraction")

| Feature | How it is derived |
|---|---|
| `Credit_History_Age_Months` | Parsed from the `"X Years and Y Months"` text |
| `Num_Loan_Types` | Count of distinct loan entries in `Type_of_Loan` (splits on `,` and `and`; ignores `No Loan` / `Not Specified`) |
| `Debt_to_Income` | `Outstanding_Debt / Annual_Income` |
| `EMI_to_Salary` | `Total_EMI_per_month / Monthly_Inhand_Salary` |
| `Balance_to_Salary` | `Monthly_Balance / Monthly_Inhand_Salary` |

Ratios use only positive denominators and replace `±inf` with `NaN`.

### Result of cleaning

- Cleaned frame: **100,000 rows × 34 columns** (including identifiers, `Month`, `Month_idx` and the target).
- **Model input: 25 features** = **21 numerical** (17 cleaned raw + 4 engineered) + **4 categorical** (`Occupation`, `Credit_Mix`, `Payment_of_Min_Amount`, `Payment_Behaviour`).
- Missing values remaining after cleaning (handled by the in-pipeline imputer): `Credit_History_Age_Months` 9.03%, `Amount_invested_monthly` 8.78%, `Num_of_Delayed_Payment` 8.38%, `Num_Credit_Inquiries` 3.60%, `Total_EMI_per_month` 2.99% (and `EMI_to_Salary`), `Changed_Credit_Limit` 2.09%, `Monthly_Balance` 1.21% (and `Balance_to_Salary`).
- Placeholder rates kept as an `Unknown` level: `Credit_Mix` 20.20%, `Payment_Behaviour` 7.60%.
- Cleaned target distribution: Poor 28,998, Standard 53,174, Good 17,828.

### Saved preprocessor

The preprocessor is a `ColumnTransformer` inside the saved pipeline:

- **21 numerical features:** `SimpleImputer(strategy="median")`, no scaling (tree models do not need it).
- **4 categorical features:** `OneHotEncoder(handle_unknown="ignore")` producing 29 columns (Occupation 15, Credit_Mix 4, Payment_of_Min_Amount 3, Payment_Behaviour 7).
- The imputer and encoder are fitted **only on the training months**, so nothing from validation or monitoring months leaks in.

The resulting model matrix has **50 columns**.

---

## 9. Machine Learning Model and Training Process

The project uses a **chronological split by month**, not a random train-test split:

| Role | Months | Rows |
|---|---|---:|
| Training | January – March | 37,500 |
| Validation (baseline) | April | 12,500 |
| Monitoring | May, June, July, August | 50,000 |

Two candidate models are trained on the training months and compared on the validation month by **macro-F1**; the winner becomes the deployed model.

| Parameter | RandomForest | HistGradientBoosting |
|---|---|---|
| Estimators / iterations | 200 | 300 |
| Max depth | 18 | 8 |
| Learning rate | – | 0.08 |
| Min samples leaf | 3 | 20 (library default) |
| Class weight | `balanced_subsample` | `balanced` |
| Random state | 42 | 42 |
| Parallel jobs | `-1` | – |

Selection result on the validation month:

| Model | Accuracy | Macro-F1 | Balanced acc. | ROC-AUC (OvR) | Log-loss |
|---|---:|---:|---:|---:|---:|
| RandomForest | 70.58% | 69.69% | 72.56% | 82.76% | 1.6603 |
| **HistGradientBoosting (selected)** | **73.45%** | **72.77%** | **74.54%** | **83.62%** | **1.1374** |

The selected model is saved as `artifacts/models/v001/model.joblib` with `metadata.json` (model type, months used, baseline metrics, thresholds, scikit-learn version, data fingerprint). The whole pipeline run (cleaning, both models, monitoring and the retraining simulation) took about 106 seconds in the build environment.

---

## 10. Model Evaluation Metrics

Baseline metrics (validation month, 12,500 rows) from `reports/summary.json`:

| Metric | Score |
|---|---:|
| Accuracy | 73.45% |
| Macro-F1 | 72.77% |
| Balanced accuracy | 74.54% |
| ROC-AUC (one-vs-rest, macro) | 83.62% |
| Log-loss | 1.1374 |

Per-class baseline:

| Class | Precision | Recall |
|---|---:|---:|
| Poor | 72.66% | 79.89% |
| Standard | 78.98% | 69.52% |
| Good | 63.21% | 74.20% |

The baseline is a point-in-time result. The monthly report below covers the 50,000 monitored records (12,500 per month):

| Month | Accuracy | Macro-F1 | 95% CI (macro-F1) | ROC-AUC | Log-loss |
|---|---:|---:|---|---:|---:|
| May | 73.26% | 72.44% | 71.68 – 73.11 | 83.28% | 1.1376 |
| June | 73.37% | 72.66% | 71.82 – 73.44 | 83.51% | 1.1402 |
| July | 67.35% | 66.48% | 65.59 – 67.28 | 78.55% | 1.4539 |
| August | 67.28% | 66.40% | 65.47 – 67.24 | 78.73% | 1.4418 |

The confidence intervals are percentile bootstrap intervals (200 resamples, `mlmon/metrics.py`). Recall by class drops in July and August for all three classes (for example Poor 79.3% → 74.9%, Good 74.5% → about 65%).

---

## 11. Data Drift Detection and Monitoring

Each monitoring month, and all monitoring months combined, is compared with the training reference (months 1–4).

### Numerical drift

- Two-sample Kolmogorov-Smirnov test (statistic and p-value).
- **PSI** (Population Stability Index) with 10 bins taken from the reference quantiles.
- Standardized mean difference, train mean and monitoring mean.

### Categorical drift

- Chi-squared test on the category contingency table.
- **Cramér's V** as the effect size.
- PSI over category proportions.

### Drift decision rule

A feature is `drifted` only when **both** hold:

```text
FDR-adjusted p-value < 0.05      (statistically significant after multiple-test correction)
AND PSI >= 0.10                  (the distribution shift is large enough to matter)
```

PSI severity: `none` < 0.10, `moderate` 0.10–0.25, `high` ≥ 0.25.

### Monitoring counts (all monitoring months vs reference, 25 features)

| Check | Count |
|---|---:|
| Raw p-value < 0.05 | 5 |
| Significant after BH-FDR | 4 |
| **Drifted (FDR + PSI ≥ 0.10)** | **0** |
| High-severity features | 0 |
| Mean PSI | 0.0038 |

Features that are statistically significant but small in effect: `Num_Credit_Inquiries` (PSI 0.074, KS 0.111), `EMI_to_Salary` (PSI 0.009), `Total_EMI_per_month` (PSI 0.004), `Credit_History_Age_Months` (PSI 0.003). `Credit_History_Age_Months` rises by design because the history grows month by month.

### Per month

| Month | Raw significant | FDR significant | Drifted | Mean PSI |
|---|---:|---:|---:|---:|
| May | 4 | 2 | 0 | 0.002 |
| June | 4 | 4 | 0 | 0.003 |
| July | 4 | 4 | 0 | 0.005 |
| August | 6 | 4 | 1 | 0.007 |

### Prediction drift, label drift and data quality

- The predicted class mix and the model's confidence are essentially unchanged across May–August (pred-class PSI ≈ 0.000; mean confidence 85.4% → 85.2%).
- Label drift is negligible (label PSI ≈ 0.000; for example Good rises from 18.5% to 19.3% of true labels).
- **Data quality** is tracked per month as the junk/missing rate of every raw feature and the rate of unseen categories. Highest rates: `Credit_Mix` 20.3%, `Monthly_Inhand_Salary` 14.9%, `Credit_History_Age_Months` 9.0%, `Amount_invested_monthly` 8.8%, `Num_of_Delayed_Payment` 8.3%, `Payment_Behaviour` 7.7%, `Occupation` 7.1%.

### What the results say

- **Inputs did not drift**, but **performance dropped in July and August** (macro-F1 about 72.7% → 66.4%, ROC-AUC 83.5% → 78.7%) for all three classes while predictions and confidence stayed the same.
- That pattern is consistent with **concept/label drift** (the relationship between the same inputs and the labels changed) rather than covariate drift. This is an observation on this dataset and split, not a proven cause.

Data drift is a warning signal, not proof of model failure; here the performance alerts, not the drift tests, detected the problem.

---

## 12. FDR Correction and Effect-Size Gating

Drift tests on tens of thousands of rows make almost every feature "statistically significant" even when the shift is trivial. The reference hotel project reported 75% of features drifted for this reason. This project uses two safeguards:

1. **Benjamini-Hochberg false discovery rate correction** at alpha `0.05`, implemented in `mlmon/drift.py::bh_adjust` (checked in the unit tests against a hand-computed reference).
2. **An effect-size gate:** a feature must also have `PSI >= 0.10`.

On the real data the effect of the two safeguards is: 5 raw-significant → 4 FDR-significant → **0 drifted**. The unit test `test_drift_effect_gate` verifies the behaviour on controlled data: a 1-standard-deviation shift is flagged, a 0.02 shift on 20,000 rows is not.

---

## 13. Degradation Alert System

Each monitoring month is compared with the validation baseline:

- Macro-F1 warning threshold: decrease greater than `0.03`
- ROC-AUC warning threshold: decrease greater than `0.02`
- `Critical` when a decrease is at least **2×** a threshold (`critical_mult`)
- Drop must be **statistically significant**: the upper end of the month's 95% bootstrap CI for macro-F1 must be below the baseline macro-F1
- `Watch` when a drop exceeds the threshold but is within sampling noise, or when at least 25% of features drifted without a performance loss

Status logic:

```text
breach      = F1 change < -0.03  OR  ROC-AUC change < -0.02
significant = macro-F1 CI upper bound < baseline macro-F1
critical    = F1 change <= -0.06 OR ROC-AUC change <= -0.04

breach AND significant AND critical  -> Critical
breach AND significant               -> Warning
breach (not significant)             -> Watch
drift share >= 25%                   -> Watch
otherwise                            -> Stable
```

Verified alert report on the real data:

| Month | Macro-F1 | Change vs baseline | ROC-AUC | Change | Status |
|---|---:|---:|---:|---:|---|
| May | 72.44% | -0.0033 | 83.28% | -0.0033 | Stable |
| June | 72.66% | -0.0011 | 83.51% | -0.0011 | Stable |
| July | 66.48% | -0.0630 | 78.55% | -0.0507 | **Critical** |
| August | 66.40% | -0.0638 | 78.73% | -0.0488 | **Critical** |

Stable months: **2**. Critical months: **2**.

Thresholds are configurable: create `config.json` in the project root, for example `{"f1_drop": 0.02, "psi_moderate": 0.15}`, and re-run the pipeline.

### Retraining simulation

For each monitoring month the pipeline also trains a model on **all earlier months** and scores it on that month:

| Month | Static model macro-F1 | Retrained macro-F1 | Gain | Static ROC-AUC | Retrained ROC-AUC | Training rows |
|---|---:|---:|---:|---:|---:|---:|
| May | 72.44% | 72.62% | +0.0018 | 83.28% | 87.28% | 50,000 |
| June | 72.66% | 74.56% | +0.0190 | 83.51% | 89.54% | 62,500 |
| July | 66.48% | 68.35% | +0.0187 | 78.55% | 84.12% | 75,000 |
| August | 66.40% | 69.68% | +0.0329 | 78.73% | 86.31% | 87,500 |

Retraining recovers part of the loss (up to +0.033 macro-F1 in August) but not all of it. It assumes labels become available immediately, which is optimistic. `python -m mlmon.retrain --through-month N` registers a new model version trained on months 1..N.

---

## 14. Backend Installation and Execution

### Prerequisites

- Python 3.10 or newer
- Node.js 18 or newer and npm for the frontend

### Setup

From the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\activate          # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

### Train and generate the monitoring reports (optional)

The model and reports are already included. To rebuild everything from `data/raw/train.csv`:

```powershell
python -m mlmon.pipeline --data data/raw/train.csv
```

This performs cleaning, the chronological split, model comparison and selection, baseline evaluation, monthly performance, drift tests, alerts, prediction drift, data quality and the retraining simulation. It writes `reports/*.csv`, `reports/summary.json` and a new version under `artifacts/`. Useful flags: `--train-months 3 --val-months 1`, `--fast` (smaller models), `--synthetic --customers 3000` (offline demo without the dataset).

### SQLite database

The database is created automatically at `backend_monitoring.db` in the project root on the first backend start (`Base.metadata.create_all`). It does not drop existing tables or data. To use another database set `DATABASE_URL` to its SQLAlchemy URL (copy `.env.example` to `.env`).

| Table | Purpose |
|---|---|
| `users` | Accounts: full name, email, username, Argon2 password hash |
| `auth_sessions` | Server-side sessions: token stored as SHA-256 hash, 12-hour expiry |
| `prediction_history` | Each prediction: user, label, confidence, probabilities, model version, input payload |
| `monitoring_events` | Results of labelled batches sent to `POST /monitoring/evaluate` |

For production set `ENVIRONMENT=production`, use HTTPS, and configure `CORS_ORIGINS` with the exact trusted frontend origins. Session cookies are HttpOnly, SameSite=Lax, Secure outside development/test, expire after 12 hours and are revocable on logout. There is no password-reset or remember-me flow.

### Run the FastAPI backend

```powershell
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```

Open:

- API documentation: `http://127.0.0.1:8000/docs`
- OpenAPI JSON: `http://127.0.0.1:8000/openapi.json`

### Tests

```powershell
pytest -q
```

`tests/test_core.py` covers the Kaggle schema, cleaning, the BH-FDR implementation, the drift effect-size gate, inference input handling and an end-to-end pipeline run. `tests/test_backend_api.py` covers registration, duplicate registration, correct/incorrect login, protected routes, prediction validation, prediction history, strict-JSON reports and logout; it needs a trained model and skips itself otherwise.

### Docker

```powershell
docker compose up --build
```

Builds the React app and serves UI and API together on `http://localhost:8000`.

### Environment configuration

`.env.example` lists the backend settings:

- `ENVIRONMENT`
- `LOG_LEVEL`
- `CORS_ORIGINS`
- `DATABASE_URL` (defaults to `backend_monitoring.db` in the project root)

---

## 15. Frontend Installation and Execution

From the project root:

```powershell
cd frontend
npm install
npm run dev
```

(`npm ci` also works because `package-lock.json` is included.) The Vite configuration uses port `3000` and proxies `/api` to `http://127.0.0.1:8000`.

Open:

```text
http://127.0.0.1:3000
```

The frontend accepts `VITE_API_BASE_URL`; copy `frontend/.env.example` to `frontend/.env` to override the Vite proxy.

The `/login` and `/signup` pages use the FastAPI authentication endpoints. Session credentials are held only in an HttpOnly cookie; the frontend does not use localStorage for authentication. Registration requires a full name, email, username, and a password of at least 12 characters.

To try the flow, start both servers in separate terminals, open `http://localhost:3000/signup`, create an account, then sign in at `/login`. After signing out, opening a dashboard route redirects back to Login.

### Frontend pages

| Page | Content |
|---|---|
| Dashboard | Baseline cards, monthly trend chart, system status (API, SQLite, model, prediction service), alert counts |
| Predictions | Customer form, predicted label with probabilities, your stored prediction history |
| Model Performance | Baseline metrics, model information, artifact health, candidate-model comparison |
| Monitoring | Monthly trends and table, static-vs-retrained chart, monthly drift, prediction/label drift, data quality |
| Data Drift | PSI charts and tables for numerical and categorical features, raw-significant vs gated counts |
| Degradation Alerts | Stable/Watch/Warning/Critical counts, macro-F1 with CI and ROC-AUC chart, alert history, logged batch evaluations |

### Frontend checks and build

```powershell
npm run typecheck
npm run build
npm run preview
```

The production build is generated in `frontend/dist`. When it exists, the FastAPI backend also serves it on port 8000.

---

## 16. API Endpoints

All application endpoints are served below `/api/v1`.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/v1/health` | API, model artifact and database readiness (public) |
| POST | `/api/v1/auth/register` | Register a user; rejects duplicate email/username |
| POST | `/api/v1/auth/login` | Verify email/username and password; sets an HttpOnly session cookie |
| GET | `/api/v1/auth/me` | Return the authenticated current user |
| POST | `/api/v1/auth/logout` | Revoke the current server-side session and clear the cookie |
| POST | `/api/v1/predictions` | Predict the credit score class from a customer payload |
| GET | `/api/v1/predictions/history` | Your most recent predictions from SQLite |
| GET | `/api/v1/predictions/health` | Prediction service health |
| GET | `/api/v1/models` | Registered model information |
| GET | `/api/v1/models/health` | Model, metadata and reference-sample health |
| GET | `/api/v1/models/metrics` | Baseline (validation) metrics |
| GET | `/api/v1/models/comparison` | RandomForest vs HistGradientBoosting comparison |
| GET | `/api/v1/monitoring/summary` | Monthly monitoring summary (alert table) |
| GET | `/api/v1/monitoring/performance` | Monthly performance report |
| GET | `/api/v1/monitoring/drift` | Monthly drift summary |
| GET | `/api/v1/monitoring/prediction-drift` | Prediction and label drift by month |
| GET | `/api/v1/monitoring/quality` | Data-quality rates by month |
| GET | `/api/v1/monitoring/retrain-simulation` | Static vs retrained model |
| GET | `/api/v1/monitoring/events` | Logged monitoring events from SQLite |
| POST | `/api/v1/monitoring/evaluate` | Score a labelled production batch (≥ 50 rows) |
| GET | `/api/v1/drift` | Monthly drift summary |
| GET | `/api/v1/drift/numerical` | Numerical drift report (monitoring months vs reference) |
| GET | `/api/v1/drift/categorical` | Categorical drift report |
| GET | `/api/v1/alerts` | Degradation alert report, status counts and baseline |
| GET | `/api/v1/degradation/summary` | Degradation summary using the alert report |

All `/api/v1` endpoints except `/health`, `/auth/register` and `/auth/login` require a valid session cookie. Authentication endpoints return `503` if the database is unavailable.

Example prediction request (all fields are optional; missing numerics are median-imputed and missing categoricals become `Unknown`):

```json
{
  "Age": 34,
  "Annual_Income": 52000,
  "Monthly_Inhand_Salary": 4000,
  "Num_Bank_Accounts": 5,
  "Num_Credit_Card": 5,
  "Interest_Rate": 14,
  "Num_of_Loan": 3,
  "Delay_from_due_date": 15,
  "Num_of_Delayed_Payment": 12,
  "Changed_Credit_Limit": 10,
  "Num_Credit_Inquiries": 5,
  "Outstanding_Debt": 900,
  "Credit_Utilization_Ratio": 32,
  "Credit_History_Age_Months": 220,
  "Total_EMI_per_month": 60,
  "Amount_invested_monthly": 80,
  "Monthly_Balance": 300,
  "Type_of_Loan": "Auto Loan, Personal Loan, and Home Equity Loan",
  "Occupation": "Engineer",
  "Credit_Mix": "Standard",
  "Payment_of_Min_Amount": "Yes",
  "Payment_Behaviour": "High_spent_Medium_value_payments"
}
```

Response shape:

```json
{
  "predicted_class": 1,
  "predicted_label": "Standard",
  "confidence": 0.0,
  "probabilities": { "Poor": 0.0, "Standard": 0.0, "Good": 0.0 },
  "model_version": "v001"
}
```

The numeric values in the response above are placeholders; the live values depend on the loaded model.

Example batch evaluation (`POST /api/v1/monitoring/evaluate`): send at least 50 raw rows in the original Kaggle format including `Credit_Score`; the response contains macro-F1/AUC, the change from baseline, a bootstrap CI, per-feature drift results and a status, and the result is logged to `monitoring_events`.

---

## 17. Project Screenshots

Add screenshots to a future `docs/screenshots` folder and replace the placeholders below.

### Dashboard

![Dashboard screenshot](docs/screenshots/dashboard.png)

### Prediction Page

![Prediction screenshot](docs/screenshots/predictions.png)

### Model Performance

![Model performance screenshot](docs/screenshots/model-performance.png)

### Data Drift

![Data drift screenshot](docs/screenshots/data-drift.png)

### Degradation Alerts

![Degradation alerts screenshot](docs/screenshots/degradation-alerts.png)

---

## 19. Limitations

- Monitoring reports are generated in batches by the pipeline rather than by a real-time streaming pipeline; new data enters through a re-run or `POST /monitoring/evaluate`.
- Every customer appears in all 8 months, so the chronological split still shares customers between training and monitoring data. The baseline is probably optimistic, and bootstrap CIs and drift tests treat rows as independent, so they are narrower than they should be.
- The Kaggle dataset is a synthetic competition dataset; the July/August drop cannot be generalised to real credit portfolios, and its cause is not established here.
- Static fields are repaired using each customer's other months, including later months. This is fine for offline analysis but would not be possible in strict online scoring.
- `Num_Loan_Types` is 0 whenever `Type_of_Loan` is blank (11.41% of rows), so blank loan text and "no loan" are not distinguished.
- Validity bounds in `RAW_NUM` (`mlmon/data.py`) are heuristics chosen from the observed distributions.
- Model selection uses a single validation month.
- The retraining simulation assumes labels are available immediately.
- Numerical features are imputed but not scaled (not needed for tree models).
- The alert thresholds can be changed in `config.json` but not through the API.
- No external notification channel (email or messaging) is provided.
- Verification status in the build environment: the pipeline was run on the real `train.csv` and the 6 core tests were run. The FastAPI backend, the SQLite/auth flow, the API tests and the React frontend could not be executed there (packages could not be installed offline); only syntax checks were done. Run `pytest -q` and the two dev servers locally to confirm.
- No screenshot files are currently stored in the repository.

---

## 20. Future Improvements

- Schedule automated pipeline runs and report refreshes.
- Group-aware (customer-level) splitting and cluster-robust confidence intervals.
- Automated retraining triggers and model promotion/rollback on top of the model registry.
- Integrate degradation alerts with Slack, email, or an incident system.
- Role-based access control.
- Automated feature schema validation using `artifacts/feature_schema.json`.
- Frontend component and end-to-end browser tests.
- Upload UI for labelled batches (the API already exists).
- Compare additional classifiers and document cross-validation results.
- Investigate the cause of the July/August concept shift (error analysis per segment).
- Replace CSV reports with a persistent monitoring store.

---


