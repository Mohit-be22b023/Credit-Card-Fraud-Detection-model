# Credit-Card-Fraud-Detection-model

# Credit Card Fraud Detection

End-to-end machine learning pipeline for detecting fraudulent credit card transactions in a severely imbalanced dataset (**0.168% fraud**), built with a strict focus on preventing data leakage and on evaluation metrics that survive extreme class imbalance.

**Final model:** XGBoost + SMOTE — **PR-AUC 0.8255**, **ROC-AUC 0.9631**, **F1 0.8462** on a held-out test set touched exactly once.

---

## Table of Contents

- [Problem](#problem)
- [Dataset](#dataset)
- [Results](#results)
- [Project Structure](#project-structure)
- [Methodology](#methodology)
- [Key Findings](#key-findings)
- [Installation & Usage](#installation--usage)
- [Tech Stack](#tech-stack)

---

## Problem

Card issuers lose money in two directions at once. Fraud that slips through is a direct write-off. But an over-aggressive filter is expensive too — every false alarm means a declined transaction, an interrupted customer, and a manual review.

The operating constraint is the imbalance: only **0.173%** of transactions are fraudulent, roughly **1 in 578**. A model predicting "legitimate" for every transaction would be **99.83% accurate** and catch **zero** fraud.

**Accuracy is therefore excluded as a selection metric throughout this project.** PR-AUC is primary, with Recall and F1 as tie-breakers.

---

## Dataset

European cardholder transactions from September 2013. Features `V1`–`V28` are PCA components released in place of the original fields for confidentiality; only `Time` and `Amount` are on their original scales.

| | |
|---|---|
| Raw transactions | 284,807 |
| Raw fraud cases | 492 (0.1727%) |
| Missing values | 0 |
| Duplicate rows | 1,081 |
| Total fraudulent value | 60,127.97 |
| Mean fraud amount | 122.21 (vs 88.29 legitimate) |

### Cleaning

Two de-duplication passes, both **before** the train/test split:

| Pass | Rows removed | Fraud lost | Reason |
|---|---|---|---|
| 1 — exact duplicates | 1,081 | 19 | Identical recorded transactions |
| 2 — post feature-engineering | 2,804 | **0** | Rows identical on every field once raw `Time` is dropped |

**Final: 280,922 transactions, 473 frauds (0.1684%), 31 features.**

The second pass matters. Raw `Time` is elapsed seconds since the file's first transaction — an artifact of how the CSV was assembled, not a deployable feature. It was replaced with `Hour` (hour of day) and `Log_Amount` was added to tame the right skew. Dropping `Time` exposes rows that are now identical on every remaining field: recurring low-value charges. Left in place, the same feature vector would appear in both train and test. Removing them cost zero fraud cases.

---

## Results

### Model comparison (validation set, threshold 0.5, ranked by PR-AUC)

| # | Model | PR-AUC | Recall | Precision | F1 |
|---|---|---|---|---|---|
| **1** | **XGBoost + SMOTE** | **0.8578** | 0.7979 | 0.9146 | 0.8523 |
| 2 | XGBoost + ScalePosWeight | 0.8461 | 0.7766 | **0.9481** | 0.8538 |
| 3 | RandomForest + ClassWeight | 0.8443 | 0.7234 | 0.9444 | 0.8193 |
| 4 | RandomForest + SMOTE | 0.8435 | 0.7979 | 0.9146 | 0.8523 |
| 5 | LightGBM + ClassWeight | 0.8358 | 0.7447 | 0.9459 | 0.8333 |
| 6 | LightGBM + SMOTE | 0.7860 | 0.7660 | 0.9000 | 0.8276 |
| 7 | LogisticRegression + SMOTE | 0.7175 | **0.9043** | 0.0577 | 0.1085 |
| 8 | LogisticRegression + ClassWeight | 0.7072 | **0.9043** | 0.0622 | 0.1164 |

The Logistic Regression baseline is the instructive one. It achieves the **highest recall of any model (90.4%)** and is simultaneously **useless in production** — at 5.8% precision it raises 1,388 false alarms to catch 85 frauds, roughly 16 wasted investigations per real case. This is precisely why recall alone cannot select a model, and why PR-AUC is the primary metric.

### Final test-set performance

Scored **once**, on 56,185 transactions containing 95 frauds.

| Metric | Value |
|---|---|
| Precision | **0.8851** |
| Recall | **0.8105** |
| F1 Score | **0.8462** |
| ROC-AUC | 0.9631 |
| PR-AUC | **0.8255** |
| Accuracy | 0.9995 *(reference only)* |

**Confusion matrix**

| | Predicted Legit | Predicted Fraud |
|---|---|---|
| **Actual Legit** | 56,080 | 10 |
| **Actual Fraud** | 18 | 77 |

- **77 of 95** frauds detected
- **10** false alarms out of 56,090 legitimate transactions — a **0.018%** false-alarm rate
- **87 alerts** total on 56,185 transactions (**0.155%** of traffic)
- PR-AUC of 0.8255 against a random baseline of 0.00169 — a **~488x** lift over chance

**Business impact:** 10,912.65 of 12,679.63 fraudulent value blocked (**86.1%**), with 1,766.98 still lost.

---

## Key Findings

### 1. Threshold optimization did not generalize — and that is a result worth reporting

Three threshold strategies were evaluated on the validation set:

| Strategy | Threshold | Precision | Recall | F1 | Alerts |
|---|---|---|---|---|---|
| Default | 0.500 | 0.9146 | 0.7979 | 0.8523 | 82 |
| Max F1 | 0.665 | 0.9737 | 0.7872 | **0.8706** | 76 |
| Recall ≥ 85% | 0.070 | 0.6557 | 0.8511 | 0.7407 | 122 |
| Min expected cost | 0.025 | 0.4767 | 0.8723 | 0.6165 | 172 |

The recall-constrained threshold (0.070) was selected and carried to the test set. It **failed to transfer**:

| Threshold | Precision | Recall | F1 | TP | FP | FN |
|---|---|---|---|---|---|---|
| 0.500 | **0.8851** | 0.8105 | **0.8462** | 77 | **10** | 18 |
| 0.070 | 0.6417 | 0.8105 | 0.7163 | 77 | 43 | 18 |

Recall is **identical** at both cutoffs. Lowering the threshold added 33 false positives and bought zero additional fraud detection. The 85% recall observed on validation was fitted to just **94 fraud cases** — too few to estimate a stable operating point.

**Conclusion: the default 0.5 threshold is retained.** Reported metrics are the 0.5 figures above. This is the honest outcome, and the reason the test set is scored only after the threshold is frozen: had the threshold been chosen after seeing test results, this failure would have been invisible.

### 2. SMOTE gave a marginal edge, not a transformation

| Strategy | Precision | Recall | F1 | PR-AUC |
|---|---|---|---|---|
| Class weights | 0.7252 | 0.7872 | 0.6557 | **0.8084** |
| SMOTE | 0.6967 | **0.8165** | **0.6602** | 0.8012 |

Averaged across all four algorithms the two strategies are within noise of each other. SMOTE buys recall and gives up precision, as expected from interpolating near the class boundary. It won for XGBoost specifically (0.8578 vs 0.8461 PR-AUC) — a real but modest margin. Anyone claiming SMOTE is transformative on this dataset is overselling it.

### 3. Fraud sits in the tails of a handful of PCA components

Strongest linear signals: `V17` (−0.326), `V14` (−0.303), `V12` (−0.261), `V10` (−0.217), `V16` (−0.197). Class-conditional density plots show fraud distributions displaced far from the tight legitimate peak. The model is detecting **behavioural deviation**, not memorizing merchants — which is what generalizes to new fraud patterns.

### 4. Amount is a weak signal on its own

Fraud averages 122.21 vs 88.29 legitimate — but the fraud **median** is *lower* (9.25 vs 22.00). Fraud is bimodal: many small card-testing transactions plus a tail of large ones. **Any rules engine using a simple amount threshold will underperform badly.**

### 5. Fraud rate spikes overnight

Fraud rate peaks at **1.72% around 02:00** — roughly **10x** the overall 0.173% baseline — while legitimate volume collapses. Raw fraud counts stay low; the *rate* spikes because the denominator disappears.

---

## Project Structure

Eleven notebooks, one responsibility each. Run in order in the same kernel.

```
├── 01_setup_and_data_loading.ipynb        Imports, RANDOM_STATE=42, folder setup
├── 02_exploratory_data_analysis.ipynb     Structure, imbalance, amount/time/correlation
├── 03_preprocessing_and_splitting.ipynb   De-duplication, feature engineering, split, leakage audit
├── 04_class_imbalance_handling.ipynb      Class weights vs SMOTE, resampling audit
├── 05_model_training.ipynb                8 models: 4 algorithms x 2 imbalance strategies
├── 06_model_evaluation.ipynb              Validation metrics, ROC/PR curves, model selection
├── 07_hyperparameter_tuning.ipynb         RandomizedSearchCV, scoring = PR-AUC
├── 08_threshold_optimization.ipynb        Threshold sweep, 3 selection strategies
├── 09_final_test_evaluation.ipynb         Test set scored ONCE, business impact
├── 10_shap_explainability.ipynb           Global importance, beeswarm, local waterfall
└── 11_final_report_and_recommendations.ipynb  Auto-generated report and metrics
```

Outputs land under `fraud_detection_project/` — 16 figures, all trained models, and CSV/JSON/Markdown reports.

---

## Methodology

### Leakage prevention

Every guardrail is asserted in code, not just described:

| Risk | Guardrail |
|---|---|
| Duplicates spanning train and test | De-duplication **before** splitting, twice |
| Scaler learning from validation/test | `StandardScaler.fit()` sees training data only |
| Split losing the minority class | **Stratified** split at every step |
| Resampling contaminating evaluation | SMOTE fitted on the training split only |
| SMOTE leaking across CV folds | SMOTE inside an `imblearn.Pipeline`, re-fitted per fold |
| Threshold tuned on test data | Threshold frozen on validation before test is touched |

Notebooks 03 and 04 each end with an audit cell that asserts these conditions and fails loudly otherwise.

### Split

Stratified, fraud rate preserved to within 0.002 percentage points:

| Split | Rows | Fraud | Fraud % |
|---|---|---|---|
| Train | 168,553 | 284 | 0.1685% |
| Validation | 56,184 | 94 | 0.1673% |
| Test | 56,185 | 95 | 0.1691% |

> This run used a 60/20/20 split. The notebooks default to 70/15/15 via `TEST_SIZE` and `VAL_SIZE` in notebook 01. The larger validation and test sets are the better choice here — with only 473 frauds total, more held-out positives means more stable estimates.

### Class imbalance

- **Class weights:** `w_fraud = 296.75` for scikit-learn models, `scale_pos_weight = 592.50` for XGBoost. One misclassified fraud now costs as much as 592 misclassified legitimate transactions.
- **SMOTE:** 167,985 synthetic fraud samples generated, growing the training set from 168,553 to 336,538 rows and balancing it exactly 50/50. **Applied to the training split only** — validation and test retain their natural fraud rates.

### Evaluation

| Metric | What it answers |
|---|---|
| **PR-AUC** | *(primary)* Ranking quality, ignoring the true-negative mass |
| **Recall** | Of all real fraud, how much did we catch? Drives direct loss |
| **Precision** | Of what we flagged, how much was real? Drives review workload |
| **F1** | Harmonic tie-breaker |
| ROC-AUC | Reported, but flattered by 56,080 easy true negatives |
| Accuracy | Reported for reference; **never** used to select anything |

---

## Installation & Usage

```bash
git clone https://github.com/<your-username>/credit-card-fraud-detection.git
cd credit-card-fraud-detection
pip install -r requirements.txt
```

Download the dataset from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place `creditcard.csv` in the project root, then set the path in notebook 01:

```python
DATA_PATH = "creditcard.csv"   # also accepts the Kaggle .zip
```

Run notebooks `01` → `11` in order, in the same kernel.

**Runtime:** roughly 30–90 minutes, dominated by notebook 05 (training 8 models, ~10–25 min) and notebook 07 (`RandomizedSearchCV`, ~15–45 min). For a fast first pass, set `N_ITER = 10` in notebook 07.

---

## Tech Stack

`pandas` · `numpy` · `scikit-learn` · `imbalanced-learn` · `xgboost` · `lightgbm` · `shap` · `matplotlib` · `seaborn` · `joblib`

`RANDOM_STATE = 42` throughout for reproducibility.

---

## Deployment Recommendations

1. **Risk bands, not a binary decline.** Score at authorization and route by band — hold and step up authentication above 0.5, queue for same-day analyst review in the 0.15–0.5 range, allow silently below. The middle band recovers part of the 18 missed frauds without adding to the decline rate customers feel.
2. **Treat the threshold as a business dial, re-validated on real volume.** The threshold sweep quantifies the exact trade. But as shown above, thresholds fitted to fewer than 100 positives do not transfer — re-derive on production volume, not on this validation set.
3. **Attach SHAP explanations to every alert.** Cuts investigation time and produces the audit trail regulators expect for automated decisioning.
4. **Monitor for drift.** Track weekly PR-AUC, precision at the live threshold, alert volume, and population stability of `V17`, `V14`, `V12`. Precision decay at a fixed threshold surfaces drift before loss numbers do.
5. **Close the feedback loop.** Analyst dispositions are labelled data and the cheapest available source of model improvement.
6. **State the residual risk.** The model still misses 18 of 95 frauds (1,766.98 in value). Fraud detection is loss reduction, not elimination — pair with velocity rules and device fingerprinting.

---

## License

MIT
