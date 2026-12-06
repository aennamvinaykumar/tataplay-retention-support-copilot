# Tata Play Subscriber Retention & Support Copilot

This repository contains the synthetic data foundation and later-stage implementation files for the Tata Play subscriber retention and support capstone.

## Overview

This project builds a Tata Play Subscriber Retention & Support Copilot from synthetic subscriber, recharge, ticket, plan, and policy data. It audits and cleans the data, stores trusted tables in SQLite, predicts churn, segments subscribers, ranks revenue at risk, classifies support tickets, answers policy questions with retrieval, and creates validated retention briefs.

## Reproduce

Run these commands from the project root:

```powershell
python -m venv .venv
& ".\.venv\Scripts\Activate.ps1"
pip install -r requirements.txt
python generate_data.py
python src/audit_data.py
python src/clean_data.py
python -m unittest discover -s tests -v
python src/build_database.py
python src/churn_analysis.py
python src/segmentation.py
python src/support_copilot.py
```

The Part D outputs are also available in `outputs/` so the reported results can be reviewed without making live language-model calls.

## Part A: Data Foundation

Part A audits the supplied raw datasets, checks their relationships, applies only documented cleaning decisions, and writes reproducible cleaned CSVs and audit reports.

### Files audited

- `data/raw/subscribers.csv`
- `data/raw/plans.csv`
- `data/raw/recharges.csv`
- `data/raw/tickets.csv`
- `data/raw/policy_eval.csv`
- `data/raw/few_shot_examples.csv`
- `data/policies/*.txt`

No capstone specification document was present in the repository, so the audits use the actual schemas and the documented business meanings visible in `generate_data.py` and the supplied policy text.

### Audited findings

- Subscribers: 2,415 raw rows; 15 exact duplicate rows; 2,400 rows after exact-row removal; 0 duplicate subscriber IDs after cleaning.
- Subscriber ages: 99 missing in the raw file and 6 values outside the valid 10-100 range; invalid ages are converted to missing values without imputation.
- Cities: 22 raw labels were standardized to seven canonical values: Mumbai, Delhi, Bengaluru, Chennai, Hyderabad, Kolkata, and Pune.
- Auto-renew values were normalized from Yes/No, Y/N, and yes/no variants to Yes/No.
- Payment mode contains 116 raw missing values and 114 missing values after removing duplicate subscriber rows.
- `next_cycle_recharge_inr` is missing for 516 raw churned subscriber records and remains missing after cleaning; it was not imputed.
- Recharges: 13,055 raw rows, 60 exact duplicate rows, and 10 unknown-subscriber rows removed, leaving 12,985 rows.
- Non-numeric recharge amounts are rebuilt from the matching subscriber's monthly recharge amount and all recharge amounts are numeric after cleaning.
- Subscriber plan references and ticket subscriber references are valid.
- Tickets: 150 rows; 4 unreadable text values are exactly `"..."` and are preserved.
- Ticket categories are valid: billing, signal, plan_change, and cancellation.
- Plans, few-shot examples, and policy evaluation files have no exact duplicate rows.
- The four policy-evaluation rows with blank `expected_file` and `expected_fact` represent intentionally out-of-domain questions.

### Cleaning decisions

- Raw CSV files are never overwritten.
- Exact duplicate subscriber and recharge rows are removed.
- Recharge rows for unknown subscribers are removed.
- Invalid ages outside 10-100 are converted to `NaN`, not imputed.
- City aliases are mapped to canonical names using explicit mappings observed in the source data.
- Yes/No-like text is canonicalized to `Yes`/`No`.
- Payment mode and next-cycle recharge amounts remain missing where source meaning or data availability is unknown.
- Recharge status and channel labels are normalized to lowercase canonical values.
- Recharge `INR ` prefixes are parsed as numeric amounts; non-numeric amounts are rebuilt from the subscriber's monthly recharge; dates are parsed as dates.
- Outliers and unreadable text are retained and reported rather than removed without justification.
- No churn target values are altered: only valid 0/1 values are accepted.

### Generated outputs

Cleaned datasets:

- `data/clean/subscribers.csv`
- `data/clean/plans.csv`
- `data/clean/recharges.csv`
- `data/clean/tickets.csv`
- `data/clean/policy_eval.csv`
- `data/clean/few_shot_examples.csv`

Audit and cleaning reports:

- `outputs/dataset_shapes.csv`
- `outputs/missing_values.csv`
- `outputs/duplicate_summary.csv`
- `outputs/invalid_values.csv`
- `outputs/categorical_values.csv`
- `outputs/city_normalization.csv`
- `outputs/canonical_city_counts.csv`
- `outputs/referential_integrity.csv`
- `outputs/subscriber_numeric_ranges.csv`
- `outputs/policy_documents.csv`
- `outputs/audit_report.txt`
- `outputs/cleaning_report.txt`

### Reproduce Part A

Run from the project root:

```powershell
& ".\.venv\Scripts\python.exe" src/audit_data.py
& ".\.venv\Scripts\python.exe" src/clean_data.py
& ".\.venv\Scripts\python.exe" -m unittest discover -s tests -v
```

These commands perform audit, cleaning, and focused verification. They do not modify raw data or begin any later project phase.

### Store and query

Part A stores the three cleaned modelling tables in `data/tataplay.db`:

- `subscribers`
- `recharges`
- `plans`

The database is created and the four required SQL queries are run with:

```powershell
& ".\.venv\Scripts\python.exe" src/build_database.py
```

The SQL queries are in `sql/queries.sql`:

- Q1: revenue by plan
- Q2: subscribers with no successful recharge
- Q3: revenue rankings within each city
- Q4: running successful-recharge total for `TP00010`

Checks from the official brief:

- Premium revenue: INR 1,471,199; average recharge: INR 860.35; distinct subscribers: 339.
- Never successfully recharged: 76 subscribers, including 68 with tenure 0.
- `TP00010`: 5 successful recharges; final running total: INR 2,490.




## Part B: Churn Prediction

### Task 1: Frame the Problem

| Question | Answer |
|---|---|
| What decision will this prediction drive? | Identify subscribers who are likely to churn so that retention interventions can be prioritised before they cancel their subscriptions. |
| Who will act on the prediction, and what will they do? | The retention team will use the predictions to prioritise customer outreach and provide appropriate retention offers. |
| What is the exact target column? | `churned` |
| What type of prediction problem is this? | Binary classification. The target has two possible outcomes: `1` (churned) and `0` (not churned). |
| What is the cost of a wrong prediction? | Missing a subscriber who will churn costs ₹1,200. Giving an unnecessary retention deal to a subscriber who would stay costs ₹300. |

### Task 2: Modelling table, split and leakage

The churn target is `churned`. The modelling table contains subscriber features and three recharge-history features calculated from recharge records through March 31, 2026:

- `n_success_6m`
- `n_failed_6m`
- `recency_days`

`recency_days` is missing for 76 subscribers with no successful recharge in the observation window. The leakage columns `closure_request_logged` and `next_cycle_recharge_inr` were identified because they are not known at prediction time.

The data was split with stratification and `random_state=42`:

- Training: 1,440 rows
- Validation: 480 rows
- Test: 480 rows

The Random Forest leakage comparison used the same training and validation subscribers. With leakage columns, validation accuracy was 0.981 and F1 was 0.957. Without leakage columns, validation accuracy was 0.835 and F1 was 0.559. This demonstrates why the leakage columns must not be used in the final model.

### Task 3: Preprocessing without leakage

The final preprocessing pipeline was fitted on training rows only. Numeric columns use median imputation followed by standard scaling. Categorical columns use most-frequent imputation followed by one-hot encoding.

- Training median age: 38.0
- Preprocessed training columns: 31

The test set was not used for imputing, scaling, or encoding.

### Task 4: Baselines and tree depth

The majority baseline, Logistic Regression, unrestricted Decision Tree, and default Random Forest were compared on the validation set. Decision-tree depths from 1 to 10 were also evaluated. The depth results were used to compare training accuracy with validation F1 and identify overfitting.

### Task 5: Cross-validation and grid search

Five-fold stratified cross-validation was run on training rows only using F1 scoring.

Logistic Regression:

- Best `C`: 100
- Mean CV F1: 0.5073
- CV F1 standard deviation: 0.0352

Random Forest:

- Best `max_depth`: 8
- Best `max_features`: 7
- Best `n_estimators`: 50
- Mean CV F1: 0.4933
- CV F1 standard deviation: 0.0817

Logistic Regression was more consistent across folds because its CV F1 standard deviation was lower.

### Task 6: Threshold by cost and final test

The business costs are INR 1,200 for missing a subscriber who churns and INR 300 for offering a deal to a subscriber who would have stayed. Thresholds from 0.10 to 0.90 were tested on the validation set.

The Random Forest had the lowest validation cost:

- Selected threshold: 0.20
- Validation cost: INR 54,000

The test set was used once after selecting the model and threshold:

- Test confusion matrix: `[[254, 123], [11, 92]]`
- Recall: 0.8932
- F1: 0.5786
- Missed churners: 11
- Unnecessary offers: 123
- Total cost: INR 50,100

The final model passes the brief's test requirements: cost at most INR 74,160, recall at least 0.55, and F1 at least 0.50.

### Task 7: Explain, save and score

The top five Random Forest features were:

1. `support_calls_90d` — importance 0.222662
2. `recency_days` — importance 0.097245
3. `tenure_months` — importance 0.078283
4. `hours_watched_per_week` — importance 0.067059
5. `hd_hours_per_week` — importance 0.066667

Selected Logistic Regression coefficient readings:

- `auto_renew_Yes` has a negative coefficient (-1.323716), associated with lower churn risk.
- `support_calls_90d` has a positive coefficient (1.074682), associated with higher churn risk.
- `tenure_months` has a negative coefficient (-0.511159), associated with lower churn risk.

The saved model is `outputs/churn_model.joblib`. It was reloaded successfully and produced identical predictions. The final test scores are stored in `outputs/test_scores.csv`, containing 480 rows.

## Part C: Segments, Spend Model and Revenue at Risk

### Task 1: K-means segmentation

K-means clustering was run on scaled `tenure_months`, `hours_watched_per_week`, and `monthly_recharge_inr` values. K values from 2 through 8 were compared using inertia and silhouette score. K=3 was selected from the allowed choices of 3, 4, and 5 because it provided the strongest silhouette score among those choices and a useful business segmentation.

### Task 2: Segment profiles and assignment

The three segments were named using the official rules:

| Cluster | Name | Subscribers | Mean tenure | Mean hours watched | Mean monthly recharge | Churn rate |
|---:|---|---:|---:|---:|---:|---:|
| 0 | Premium | 651 | 34.19 | 31.73 | INR 872.60 | 11.06% |
| 1 | Standard | 717 | 32.42 | 13.36 | INR 404.24 | 16.04% |
| 2 | At-Risk | 1,032 | 8.15 | 13.40 | INR 464.75 | 31.69% |

`Premium` has the highest mean monthly recharge. `At-Risk` has the highest churn rate. A new subscriber with tenure 4, 15 weekly hours watched, and INR 520 monthly recharge was assigned to cluster 2, `At-Risk`.

The segment assignments are stored in `outputs/segments.csv` with 2,400 rows.

### Task 3: Collinearity and spend model

The following feature pairs had correlations above 0.9:

- `hours_watched_per_week` and `sports_hours_per_week`: 0.947
- `hd_hours_per_week` and `hours_watched_per_week`: 0.979
- `hd_hours_per_week` and `sports_hours_per_week`: 0.927
- `channels_watched` and `hours_watched_per_week`: 0.938
- `channels_watched` and `hd_hours_per_week`: 0.921

The target `next_cycle_recharge_inr` was predicted using 1,508 training rows and 378 test rows. Median imputation and standard scaling were fitted inside each model pipeline.

| Model | R² | RMSE |
|---|---:|---:|
| Linear Regression | 0.992996 | 24.699878 |
| Ridge Regression | 0.993022 | 24.654669 |
| Lasso Regression | 0.993028 | 24.644343 |

Lasso reduced the coefficients of `age`, `tenure_months`, `hours_watched_per_week`, and `channels_watched` to zero. The viewing-related removals are consistent with the strong correlations between the viewing variables.

The coefficient stability test gave a standard deviation of 1.9716 for the Linear Regression `hours_watched_per_week` coefficient and 1.8803 for Ridge. Ridge was slightly more stable across the five 80% training subsamples.

### Task 4: Revenue at risk

Revenue at risk was calculated as:

```text
churn probability × predicted next-cycle recharge
```

The top 15 test subscribers were saved to `outputs/retention_priority.csv`. Thirteen of the 15 subscribers in the priority list had churned, exceeding the official requirement of at least nine.

## Part D: Support Copilot

### Task 1: Reliable offline client

The client uses the supplied offline `mock_llm.py` and model name `openai/gpt-4o-mini`. It handles successful responses, detects the `length` finish reason, raises clear errors for status 400, 401, and 404, and retries status 429 with exponential backoff. The required demonstrations passed: missing authorization returned 401, the wrong URL returned 404, the token limit was detected, the memory test returned the stored name, and 30 successful logical calls required 33 underlying calls because three rate limits were retried.

### Task 2: Prompts and few-shot classification

The ticket classifier was evaluated on 146 readable tickets using the weak, strong zero-shot, and strong few-shot prompts. The results were:

| Prompt | Valid predictions | Correct predictions |
|---|---:|---:|
| Weak | 0 | Not applicable |
| Strong zero-shot | 146 | 123 |
| Strong few-shot | 146 | 142 |

The few-shot prompt used the 13 supplied labelled examples and produced the strongest classification result.

### Task 3: Validated extraction

The `TicketRecord` Pydantic model validates subscriber ID, category, urgency from 1 to 5, and the Boolean refund field. Across all 150 tickets:

- 118 were valid on the first attempt.
- 28 became valid after one retry.
- 4 became `manual_review` after the allowed retries.

The extraction results are stored in `outputs/ticket_extractions.jsonl`.

### Task 4: Policy assistant

The five policy documents were split into 13 chunks using size 400 and overlap 60. The chunks were stored in an in-memory ChromaDB collection using cosine distance. A rejection threshold of 0.32 was used: below the threshold, the assistant returned the exact fallback sentence without calling the model.

The 16-question evaluation handled all questions correctly: 16 of 16 file/fallback checks and 16 of 16 fact checks passed. The evaluation is stored in `outputs/rag_eval.csv`.

### Task 5: Retention briefs

Retention briefs were generated for the 15 subscribers in `outputs/retention_priority.csv`. Failed recharges were read through SQL, saved churn probabilities were recomputed and matched, three policy chunks were retrieved for each subscriber, and every generated JSON brief was validated with Pydantic.

- Briefs generated: 15
- Saved-probability checks passed: 15
- Retention-offer consistency checks passed: 15

The final briefs are stored in `outputs/retention_briefs.jsonl`.

## Limitations and Next Steps

- The datasets are synthetic and do not represent real Tata Play subscribers.
- The analysis uses one observation window and one churn month.
- The language model is a deterministic offline mock, not a production language model.
- The top-15 revenue-at-risk list uses test subscribers whose outcomes are already known, so it is an evaluation demonstration rather than an unseen future deployment list.
- The retrieval margin between answerable and unanswerable questions is narrow, so a production system would need further threshold testing and monitoring.

