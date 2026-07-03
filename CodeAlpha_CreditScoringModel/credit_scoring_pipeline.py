"""
credit_scoring_pipeline.py
---------------------------
CodeAlpha Machine Learning Internship — Task 1: Credit Scoring Model

Predicts whether a loan applicant is a GOOD or BAD credit risk using the
German Credit dataset, comparing Logistic Regression, Decision Tree,
Random Forest and Gradient Boosting classifiers.

Run:  python3 credit_scoring_pipeline.py
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    roc_curve, confusion_matrix, classification_report
)

RANDOM_STATE = 42
sns.set_theme(style="whitegrid", palette="deep", font_scale=1.05)
PALETTE = {"Good": "#2E86AB", "Bad": "#E0626E"}
FIG_DIR = "figures"

# --------------------------------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------------------------------
df = pd.read_csv("data/german_credit_data_labeled.csv")
print(f"Dataset shape: {df.shape}")
print(df.head())

# --------------------------------------------------------------------------
# 2. FEATURE ENGINEERING
# --------------------------------------------------------------------------
df["Saving accounts"] = df["Saving accounts"].fillna("none")
df["Checking account"] = df["Checking account"].fillna("none")

df["Monthly_Burden"] = (df["Credit amount"] / df["Duration"]).round(2)

df["Age_Group"] = pd.cut(
    df["Age"], bins=[17, 25, 35, 45, 60, 100],
    labels=["18-25", "26-35", "36-45", "46-60", "60+"]
)

df["Credit_per_Year_Age"] = (df["Credit amount"] / df["Age"]).round(2)

saving_order = {"none": 0, "little": 1, "moderate": 2, "quite rich": 3, "rich": 4}
checking_order = {"none": 0, "little": 1, "moderate": 2, "rich": 3}
df["Saving_Score"] = df["Saving accounts"].map(saving_order)
df["Checking_Score"] = df["Checking account"].map(checking_order)

numeric_features = [
    "Age", "Job", "Credit amount", "Duration", "Monthly_Burden",
    "Credit_per_Year_Age", "Saving_Score", "Checking_Score"
]
categorical_features = ["Sex", "Housing", "Purpose", "Age_Group"]

X = df[numeric_features + categorical_features]
y = df["Risk"]  # 1 = Bad credit risk, 0 = Good credit risk

# --------------------------------------------------------------------------
# 3. EDA PLOTS
# --------------------------------------------------------------------------
fig, axes = plt.subplots(2, 3, figsize=(17, 9))

# Target distribution
counts = df["Risk_label"].value_counts()
axes[0, 0].pie(counts, labels=counts.index, autopct="%1.1f%%", startangle=90,
               colors=[PALETTE[l] for l in counts.index], wedgeprops={"edgecolor": "white", "linewidth": 2})
axes[0, 0].set_title("Target Distribution: Credit Risk", fontweight="bold")

# Age by risk
sns.kdeplot(data=df, x="Age", hue="Risk_label", fill=True, alpha=0.4,
            palette=PALETTE, ax=axes[0, 1], common_norm=False)
axes[0, 1].set_title("Age Distribution by Risk", fontweight="bold")

# Credit amount by risk
sns.kdeplot(data=df, x="Credit amount", hue="Risk_label", fill=True, alpha=0.4,
            palette=PALETTE, ax=axes[0, 2], common_norm=False)
axes[0, 2].set_title("Credit Amount Distribution by Risk", fontweight="bold")

# Duration by risk
sns.boxplot(data=df, x="Risk_label", y="Duration", palette=PALETTE, ax=axes[1, 0])
axes[1, 0].set_title("Loan Duration by Risk", fontweight="bold")
axes[1, 0].set_xlabel("")

# Checking account by risk
order = ["none", "little", "moderate", "rich"]
ct = pd.crosstab(df["Checking account"], df["Risk_label"], normalize="index").reindex(order) * 100
ct.plot(kind="bar", stacked=True, color=[PALETTE["Bad"], PALETTE["Good"]][::-1], ax=axes[1, 1], legend=True)
axes[1, 1].set_title("Bad-Risk Rate by Checking Account Status", fontweight="bold")
axes[1, 1].set_ylabel("% of applicants")
axes[1, 1].set_xlabel("Checking account")
axes[1, 1].legend(title="Risk", loc="upper right")

# Purpose by risk rate
purpose_risk = df.groupby("Purpose")["Risk"].mean().sort_values(ascending=False) * 100
sns.barplot(x=purpose_risk.values, y=purpose_risk.index, ax=axes[1, 2], color="#E0626E")
axes[1, 2].set_title("Bad-Risk Rate (%) by Loan Purpose", fontweight="bold")
axes[1, 2].set_xlabel("Bad-risk rate (%)")

plt.tight_layout()
plt.savefig(f"{FIG_DIR}/eda_overview.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved figures/eda_overview.png")

# Correlation heatmap (numeric features + target)
plt.figure(figsize=(8, 6))
corr = df[numeric_features + ["Risk"]].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, square=True,
            cbar_kws={"shrink": 0.8}, linewidths=0.5)
plt.title("Feature Correlation Matrix", fontweight="bold", fontsize=13)
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/correlation_heatmap.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved figures/correlation_heatmap.png")

# --------------------------------------------------------------------------
# 4. TRAIN / TEST SPLIT + PREPROCESSING
# --------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)
print(f"\nTrain size: {X_train.shape[0]}  |  Test size: {X_test.shape[0]}")

preprocessor = ColumnTransformer([
    ("num", StandardScaler(), numeric_features),
    ("cat", OneHotEncoder(handle_unknown="ignore", drop="first"), categorical_features),
])

# --------------------------------------------------------------------------
# 5. MODELS
# --------------------------------------------------------------------------
models = {
    "Logistic Regression": LogisticRegression(class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE),
    "Decision Tree": DecisionTreeClassifier(class_weight="balanced", max_depth=5, min_samples_leaf=15, random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(n_estimators=300, class_weight="balanced", max_depth=8, min_samples_leaf=5, random_state=RANDOM_STATE),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=3, random_state=RANDOM_STATE),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
results = []
fitted_pipelines = {}
roc_data = {}

for name, clf in models.items():
    pipe = Pipeline([("prep", preprocessor), ("clf", clf)])

    cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
    pipe.fit(X_train, y_train)
    fitted_pipelines[name] = pipe

    y_pred = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:, 1]

    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_data[name] = (fpr, tpr)

    results.append({
        "Model": name,
        "CV ROC-AUC (mean)": cv_auc.mean(),
        "CV ROC-AUC (std)": cv_auc.std(),
        "Test Accuracy": accuracy_score(y_test, y_pred),
        "Test Precision": precision_score(y_test, y_pred),
        "Test Recall": recall_score(y_test, y_pred),
        "Test F1-Score": f1_score(y_test, y_pred),
        "Test ROC-AUC": roc_auc_score(y_test, y_proba),
    })

results_df = pd.DataFrame(results).sort_values("Test ROC-AUC", ascending=False).reset_index(drop=True)
results_df.to_csv("model_comparison_results.csv", index=False)
print("\n" + "=" * 70)
print("MODEL COMPARISON (sorted by Test ROC-AUC)")
print("=" * 70)
print(results_df.round(3).to_string(index=False))

best_model_name = results_df.iloc[0]["Model"]
best_pipe = fitted_pipelines[best_model_name]
print(f"\nBest model: {best_model_name}")

# --------------------------------------------------------------------------
# 6. ROC CURVE COMPARISON
# --------------------------------------------------------------------------
plt.figure(figsize=(7.5, 6.5))
colors = ["#2E86AB", "#E0626E", "#6A994E", "#F4A259"]
for (name, (fpr, tpr)), c in zip(roc_data.items(), colors):
    auc_val = results_df.loc[results_df["Model"] == name, "Test ROC-AUC"].values[0]
    plt.plot(fpr, tpr, label=f"{name} (AUC = {auc_val:.3f})", color=c, linewidth=2.2)
plt.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1, label="Random guess")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve — Model Comparison", fontweight="bold", fontsize=13)
plt.legend(loc="lower right", fontsize=9.5)
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/roc_comparison.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved figures/roc_comparison.png")

# --------------------------------------------------------------------------
# 7. METRIC COMPARISON BAR CHART
# --------------------------------------------------------------------------
plot_df = results_df.melt(
    id_vars="Model",
    value_vars=["Test Accuracy", "Test Precision", "Test Recall", "Test F1-Score", "Test ROC-AUC"],
    var_name="Metric", value_name="Score"
)
plt.figure(figsize=(11, 5.5))
sns.barplot(data=plot_df, x="Metric", y="Score", hue="Model", palette=colors)
plt.ylim(0, 1)
plt.title("Model Performance Across Metrics (Test Set)", fontweight="bold", fontsize=13)
plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/metric_comparison.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved figures/metric_comparison.png")

# --------------------------------------------------------------------------
# 8. CONFUSION MATRIX (best model)
# --------------------------------------------------------------------------
y_pred_best = best_pipe.predict(X_test)
cm = confusion_matrix(y_test, y_pred_best)
plt.figure(figsize=(5.5, 4.8))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=["Good", "Bad"], yticklabels=["Good", "Bad"], linewidths=1, linecolor="white")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title(f"Confusion Matrix — {best_model_name}", fontweight="bold", fontsize=12)
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/confusion_matrix_best.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved figures/confusion_matrix_best.png")
print("\n" + classification_report(y_test, y_pred_best, target_names=["Good", "Bad"]))

# --------------------------------------------------------------------------
# 9. FEATURE IMPORTANCE (Random Forest) + COEFFICIENTS (Logistic Regression)
# --------------------------------------------------------------------------
ohe = fitted_pipelines["Random Forest"].named_steps["prep"].named_transformers_["cat"]
cat_names = list(ohe.get_feature_names_out(categorical_features))
all_feature_names = numeric_features + cat_names

rf_importances = pd.Series(
    fitted_pipelines["Random Forest"].named_steps["clf"].feature_importances_,
    index=all_feature_names, name="Importance"
).sort_values(ascending=False).head(12)

lr_coefs = pd.Series(
    fitted_pipelines["Logistic Regression"].named_steps["clf"].coef_[0],
    index=all_feature_names, name="Coefficient"
).sort_values()
lr_top = pd.concat([lr_coefs.head(6), lr_coefs.tail(6)])

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
sns.barplot(x=rf_importances.values, y=rf_importances.index, ax=axes[0], color="#2E86AB")
axes[0].set_title("Random Forest — Top Feature Importances", fontweight="bold")
axes[0].set_xlabel("Importance")

colors_lr = ["#E0626E" if v > 0 else "#2E86AB" for v in lr_top.values]
sns.barplot(x=lr_top.values, y=lr_top.index, ax=axes[1], palette=colors_lr)
axes[1].set_title("Logistic Regression — Coefficients\n(red = increases bad-risk odds)", fontweight="bold")
axes[1].set_xlabel("Coefficient")
axes[1].axvline(0, color="black", linewidth=0.8)

plt.tight_layout()
plt.savefig(f"{FIG_DIR}/feature_importance.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved figures/feature_importance.png")

print("\nPipeline complete.")
