"""
prepare_data.py
----------------
The Kaggle 'German Credit Risk' CSV supplied for this task (german_credit_data_raw.csv)
is a decoded/simplified extract of the UCI Statlog (German Credit Data) dataset, but it
ships WITHOUT the ground-truth target label (good/bad credit risk).

This script re-attaches the correct target by aligning, row-for-row, against the
original UCI Statlog source (Hofmann, H. 1994, UCI ML Repository, CC BY 4.0),
verified to match on Age, Credit amount and Duration for all 1000 rows (0 mismatches).
"""
import pandas as pd

RAW_PATH = "data/german_credit_data_raw.csv"
UCI_PATH = "data/german_credit_data_uci_full.csv"
OUT_PATH = "data/german_credit_data_labeled.csv"

uci_cols = [
    "checking_status", "duration", "credit_history", "purpose", "credit_amount",
    "savings_status", "employment", "installment_commitment", "personal_status",
    "other_parties", "residence_since", "property_magnitude", "age",
    "other_payment_plans", "housing", "existing_credits", "job",
    "num_dependents", "own_telephone", "foreign_worker", "class",
]

raw = pd.read_csv(RAW_PATH, index_col=0)
uci = pd.read_csv(UCI_PATH, header=None, names=uci_cols)

assert len(raw) == len(uci) == 1000

# sanity-check alignment before trusting the merge
mismatch = (
    (raw["Credit amount"].values != uci["credit_amount"].values).sum()
    + (raw["Duration"].values != uci["duration"].values).sum()
    + (raw["Age"].values != uci["age"].values).sum()
)
assert mismatch == 0, f"Row alignment check failed ({mismatch} mismatches) — aborting merge."

# class: 1 = good credit, 2 = bad credit  ->  Risk: 1 = Bad (at risk), 0 = Good
raw = raw.reset_index(drop=True)
raw["Risk"] = (uci["class"] == 2).astype(int)
raw["Risk_label"] = raw["Risk"].map({0: "Good", 1: "Bad"})

raw.to_csv(OUT_PATH, index=False)
print(f"Saved labeled dataset -> {OUT_PATH}")
print(raw["Risk_label"].value_counts())
print(f"Rows: {len(raw)}, Bad-risk rate: {raw['Risk'].mean():.1%}")
