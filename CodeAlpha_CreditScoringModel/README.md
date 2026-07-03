# 💳 CodeAlpha_CreditScoringModel

Predicting loan applicant creditworthiness using classical ML — built for the **CodeAlpha Machine Learning Internship (Task 1)**.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![scikit--learn](https://img.shields.io/badge/scikit--learn-1.8-orange)
![Status](https://img.shields.io/badge/status-complete-brightgreen)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

---

## 📌 Task Brief

> **Objective:** Predict an individual's creditworthiness using past financial data.
> **Approach:** Logistic Regression, Decision Trees, or Random Forest.
> **Key Features:** Feature engineering from financial history · evaluation via Precision, Recall, F1-Score, ROC-AUC.

This repo covers the brief end-to-end — and goes one step further by **diagnosing and fixing a missing-label issue in the source dataset** before any modeling happened (see below), and benchmarking **four** algorithms instead of one.

## 🗂️ Repository Structure

```
CodeAlpha_CreditScoringModel/
├── credit_scoring_model.ipynb        # Main deliverable — full pipeline, executed with outputs
├── credit_scoring_pipeline.py        # Same pipeline as a standalone, runnable .py script
├── prepare_data.py                   # Re-attaches verified target labels (see "About the Dataset")
├── model_comparison_results.csv      # Final metrics table for all 4 models
├── requirements.txt
├── data/
│   ├── german_credit_data_raw.csv          # Original Kaggle CSV (no labels)
│   ├── german_credit_data_uci_full.csv     # Source-of-truth UCI data (with labels)
│   └── german_credit_data_labeled.csv      # Final dataset used for modeling
└── figures/                          # All saved chart images (PNG)
```

## ⚠️ About the Dataset (read this first)

The supplied CSV is the well-known Kaggle **"German Credit Risk"** extract — 1,000 applicants described by `Age, Sex, Job, Housing, Saving accounts, Checking account, Credit amount, Duration, Purpose`. It is missing the ground-truth **target column** (good/bad credit risk), which several public notebooks on this exact dataset either ignore or paper over with an invented label.

Instead, `prepare_data.py`:
1. Pulls the original **UCI Statlog German Credit dataset** (Hofmann, 1994, CC BY 4.0) — the same 1,000 applicants, in raw coded form, *with* the true class label.
2. **Verifies row-for-row alignment** between the two files using three independent numeric fingerprints (`Age`, `Credit amount`, `Duration`) — confirmed **0 mismatches across all 1,000 rows** before trusting the merge.
3. Re-attaches the verified label as `Risk` (`1` = Bad credit risk, `0` = Good credit risk).

This means every metric reported below reflects real outcomes, not synthetic ones.

## 🛠️ Feature Engineering

| Feature | Why it matters |
|---|---|
| `Monthly_Burden` (Credit amount ÷ Duration) | Approximates monthly installment load — a classic underwriting signal |
| `Credit_per_Year_Age` (Credit amount ÷ Age) | Loan size relative to financial maturity |
| `Age_Group` (binned) | Captures non-linear age effects |
| `Saving_Score` / `Checking_Score` (ordinal) | Encodes account-status richness from `Saving accounts` / `Checking account` |
| Missing `Saving accounts` / `Checking account` | Imputed as `"none"` (a real category, not random noise — confirmed via EDA to be informative) |

## 🤖 Models Compared

Each model runs inside a leak-safe `scikit-learn` `Pipeline` (`ColumnTransformer` → classifier), evaluated with an 80/20 stratified split **and** 5-fold stratified cross-validation.

| Model | CV ROC-AUC | Test Accuracy | Test Precision | Test Recall | Test F1 | Test ROC-AUC |
|---|---|---|---|---|---|---|
| **Random Forest** 🏆 | 0.763 ± 0.048 | 0.725 | 0.533 | 0.667 | 0.593 | **0.781** |
| Gradient Boosting | 0.759 ± 0.047 | 0.790 | 0.680 | 0.567 | 0.618 | 0.774 |
| Decision Tree | 0.671 ± 0.063 | 0.620 | 0.422 | 0.717 | 0.531 | 0.726 |
| Logistic Regression | 0.680 ± 0.029 | 0.625 | 0.412 | 0.583 | 0.483 | 0.658 |

*(Full table in `model_comparison_results.csv`; charts in `/figures`.)*

## 💡 Key Insights

- The dataset is imbalanced (**70% Good / 30% Bad**), so ROC-AUC and Recall matter more here than raw accuracy.
- **Checking-account status, monthly installment burden, loan amount and duration** are the strongest predictors across every model — directly matching the brief's "payment history / debts" guidance.
- A genuinely counter-intuitive, dataset-documented pattern: applicants with **no checking account on record** show the *lowest* bad-risk rate, while those with only a *little* money show the highest. Tree-based models (Random Forest, Gradient Boosting) capture this non-linear effect better than plain Logistic Regression — which is reflected directly in their higher ROC-AUC.
- Given the standard German-credit cost matrix (a missed bad loan costs ~5× more than a wrongly-rejected good one), a production system should tune the decision threshold rather than default to 0.5.

## ▶️ How to Run

```bash
git clone https://github.com/<your-username>/CodeAlpha_CreditScoringModel.git
cd CodeAlpha_CreditScoringModel
pip install -r requirements.txt

python3 prepare_data.py              # rebuilds data/german_credit_data_labeled.csv
python3 credit_scoring_pipeline.py   # reproduces all figures + model_comparison_results.csv

# or just open the notebook — it already has all outputs saved:
jupyter notebook credit_scoring_model.ipynb
```

## 🧰 Tech Stack

Python · pandas · NumPy · scikit-learn · Matplotlib · Seaborn · Jupyter

## 🙋 About This Project

Built for **Task 1: Credit Scoring Model** of the [CodeAlpha](https://www.codealpha.tech) Machine Learning Internship.

## 📄 License

This project is released under the MIT License. The underlying dataset (Hofmann, H., 1994, *Statlog (German Credit Data)*, UCI Machine Learning Repository) is licensed under CC BY 4.0.
