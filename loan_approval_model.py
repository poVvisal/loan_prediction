# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.7
#   kernelspec:
#     display_name: base
#     language: python
#     name: python3
# ---

# %% [markdown] id="27c0d306"
# # Loan Approval Prediction: End-to-End Machine Learning Project
#
# **CLD 375: Cloud Machine Learning Foundation and Data Engineering** · Fall 2026  
# **Author:** Visal · **Last updated:** November 25, 2026
#
# ---
#
# ## Table of Contents
#
# 1. [Overview & Setup](#1-overview--setup)
# 2. [Data Audit & Cleaning](#2-data-audit--cleaning)
# 3. [Exploratory Data Analysis](#3-exploratory-data-analysis)
# 4. [Preprocessing Pipeline, Split & 50/50 Random Undersampling](#4-preprocessing-pipeline-split--5050-random-undersampling)
# 5. [Model Selection & Benchmarking](#5-model-selection--benchmarking)
# 6. [Hyperparameter Tuning & Stacking](#6-hyperparameter-tuning--stacking)
# 7. [Test Evaluation & Error Analysis](#7-test-evaluation--error-analysis)
# 8. [Deployment Export & Conclusions](#8-deployment-export--conclusions)
#
# ---

# %% [markdown] id="ecf3e461"
# ## 1. Overview & Setup
#
# ### Problem Statement
# Retail banks evaluate thousands of loan applications and require fast, consistent underwriting decisions. Classification errors carry asymmetric business costs: a **false positive** (approving an applicant who should have been rejected) exposes the bank to direct credit default loss, whereas a **false negative** (rejecting a qualified applicant) results in lost interest revenue and customer attrition. This project develops a supervised binary classifier predicting **Approved / Rejected** from applicant demographics, income, loan structure, credit bureau score, and collateral assets to support consistent automated triage and targeted manual review.
#
# ### Dataset Selection Rationale
# `loan_approval_dataset.csv` (Kaggle, 4,269 applications, 12 features + 1 binary target) fits retail credit-risk classification well because it spans the key underwriting dimensions used in lending: credit history (`cibil_score`), annual income, requested loan size and duration, dependents, employment and education status, and four collateral asset categories. Its realistic approval balance (62.2% approved, 37.8% rejected) and clean tabular structure map directly to a JSON REST API contract.
#
# ### Executive Summary
# - **Data & Balanced Training:** 4,269 applications and 11 predictive features (`loan_id` removed) split 80/20 stratified into 3,415 training rows and 854 untouched real-prior test rows (`62.18%` approved / `37.82%` rejected). Inside training only, **random undersampling** balances the majority (`Approved`) class to an exact **50/50 split** (`2,580` real training rows: `1,290` Approved / `1,290` Rejected), processed inside a leak-free scikit-learn `ColumnTransformer` (imputation, binary one-hot encoding, standard scaling).
# - **Modeling Workflow:** Leak-free 5-fold cross-validation (`BalancedStratifiedKFold`: 50/50 training folds, untouched 62.2/37.8 validation folds) across a stratified 50/50 baseline and 6 candidate classifiers → `GridSearchCV` tuning of the top 3 models (`Decision Tree`, `Gradient Boosting`, `Random Forest`) refitted strictly on 50/50 data → **stacking meta-classifier** with a `LogisticRegression` meta-learner.
# - **Headline Performance:** On the untouched 854-application real-prior test set, the balanced stacking ensemble achieves **98.13% accuracy**, **0.9868 precision**, **0.9831 recall**, **0.9849 F1**, **0.9987 ROC-AUC**, and **0.9992 PR-AUC** (16 total errors: **7 false positives**, **9 false negatives**), placing **#1 on 5-fold CV** (`0.9829 F1`, `0.9975 ROC-AUC`), cutting False Positives from 8 to 7 (`FPR` `2.48%` → `2.17%`), and balancing FPR/FNR relative to the 62/37 baseline.
# - **Deployment:** Exported as a single pure scikit-learn `joblib` `Pipeline` (`loan_pipeline.joblib`, `1.87 MB`, zero `imbalanced-learn` runtime dependency) for FastAPI inference on **AWS EC2**.
#
# ### Configuration & Environment Setup
# All constants, directory paths, visual helpers, and dataset loading live in this cell for end-to-end reproducibility. The loader prefers a local `loan_approval_dataset.csv` next to the notebook (or via the `LOAN_CSV` environment variable) and falls back to fetching the public Kaggle dataset (`architsharma01/loan-approval-prediction-dataset`) via `kagglehub`.

# %% colab={"base_uri": "https://localhost:8080/"} executionInfo={"elapsed": 13522, "status": "ok", "timestamp": 1795672904921, "user": {"displayName": "Visal Pov", "userId": "03683547320682918581"}, "user_tz": -420} id="18743165" outputId="39a28d30-dfd4-4f60-cf62-9956fe159996"
from pathlib import Path
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import seaborn as sns
import joblib
import scipy
import sklearn

from IPython.display import display

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
)
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# Filter FutureWarning deprecation notices while keeping convergence and pipeline warnings visible
warnings.filterwarnings("ignore", category=FutureWarning)

# Visual theme and color palette
PALETTE_PRIMARY  = "#2563eb"
PALETTE_APPROVED = "#10b981"
PALETTE_REJECTED = "#ef4444"
PALETTE_ACCENT   = "#7c3aed"
PALETTE_AMBER    = "#f59e0b"
PALETTE_TEAL     = "#06b6d4"
PALETTE_SLATE    = "#334155"

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#cbd5e1",
    "axes.titlepad": 12,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.labelweight": "semibold",
    "grid.color": "#e2e8f0",
    "grid.linestyle": "--",
    "grid.alpha": 0.7,
    "figure.dpi": 120,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})


def style_table(
    frame: pd.DataFrame,
    caption: str | None = None,
    precision: int = 4,
    gradient_cols: list[str] | None = None,
    cmap: str = "Blues",
):
    """Format a DataFrame with consistent typography and optional column shading."""
    styler = frame.style.format(precision=precision, na_rep="-")
    if caption:
        styler = styler.set_caption(caption)
    styler = styler.set_table_styles([
        {"selector": "caption", "props": [
            ("font-size", "13px"), ("font-weight", "700"),
            ("text-align", "left"), ("padding", "6px 0 8px 0"),
            ("color", "#60a5fa"),
        ]},
        {"selector": "th.col_heading", "props": [
            ("background-color", "#1e293b"), ("color", "#f8fafc"),
            ("font-weight", "600"), ("padding", "8px 10px"),
            ("border-bottom", "2px solid #3b82f6"), ("text-align", "left"),
        ]},
        {"selector": "th.row_heading", "props": [
            ("font-weight", "600"), ("padding", "6px 10px"),
            ("border-bottom", "1px solid rgba(148, 163, 184, 0.25)"),
        ]},
        {"selector": "td", "props": [
            ("padding", "6px 10px"),
            ("border-bottom", "1px solid rgba(148, 163, 184, 0.20)"),
        ]},
        {"selector": "tbody tr:nth-child(even)", "props": [
            ("background-color", "rgba(148, 163, 184, 0.08)"),
        ]},
        {"selector": "tbody tr:hover", "props": [
            ("background-color", "rgba(59, 130, 246, 0.14)"),
        ]},
    ])
    if gradient_cols:
        valid_cols = [
            c for c in gradient_cols
            if c in frame.columns and pd.api.types.is_numeric_dtype(frame[c])
        ]
        if valid_cols:
            styler = styler.background_gradient(subset=valid_cols, cmap=cmap)
    return styler


def style_3d_axis(ax, elev: float = 22, azim: float = 132):
    """Apply consistent viewing angle, panes, and gridlines to 3D axes."""
    ax.view_init(elev=elev, azim=azim)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor((0.96, 0.97, 0.99, 0.85))
        axis.pane.set_edgecolor("#cbd5e1")
        axis._axinfo["grid"]["color"] = (0.80, 0.84, 0.90, 0.65)
        axis._axinfo["grid"]["linestyle"] = "--"
    ax.tick_params(labelsize=8.5, pad=3)


# Project configuration
RANDOM_STATE = 42
TEST_SIZE    = 0.20
CV_FOLDS     = 5
CSV_NAME     = "loan_approval_dataset.csv"

DATA_DIR  = Path(".").resolve()
IMAGE_DIR = DATA_DIR / "images"
MODEL_DIR = DATA_DIR / "model"
IMAGE_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

# Resolve dataset path: prefer local CSV (env var or workspace), fall back to KaggleHub
def resolve_dataset_path() -> Path:
    env_csv = os.environ.get("LOAN_CSV")
    for candidate in filter(None, [Path(env_csv) if env_csv else None, DATA_DIR / CSV_NAME, Path(CSV_NAME)]):
        if candidate.is_file():
            return candidate.resolve()
    import kagglehub

    dataset_dir = Path(kagglehub.dataset_download("architsharma01/loan-approval-prediction-dataset"))
    print("Path to KaggleHub dataset files:", dataset_dir)
    return (
        dataset_dir / CSV_NAME
        if (dataset_dir / CSV_NAME).exists()
        else next(dataset_dir.glob("*.csv"))
    )


DATA_PATH = resolve_dataset_path()

print(f"Data path  : {DATA_PATH}")
print(f"Image dir  : {IMAGE_DIR}")
print(f"Model dir  : {MODEL_DIR}")
print(f"Python {sys.version.split()[0]} | scikit-learn {sklearn.__version__} | pandas {pd.__version__} | numpy {np.__version__}")

# %% [markdown] id="3da20d74"
# ---
#
# ## 2. Data Audit & Cleaning
#
# All raw-data inspection and deterministic cleaning operations are performed *before* splitting the dataset so every record follows a consistent domain schema:
#
# 1. **Whitespace normalization:** The raw CSV contains leading spaces in column headers and categorical strings (such as `" Graduate"` and `" Approved"`). Stripping whitespace ensures training categories match clean production JSON payloads.
# 2. **Completeness and duplicate audit:** Verify missing values and check for duplicate applicant profiles (excluding `loan_id`) that could cause train/test leakage.
# 3. **Domain range enforcement:** Collateral asset valuations cannot be negative; any values `< 0` are clipped to `0`.
# 4. **Identifier removal and binary target encoding:** Drop `loan_id` (a sequential row index with no predictive meaning) and map `loan_status` (`Approved` → `1`, `Rejected` → `0`).
# 5. **IQR outlier audit:** Inspect numeric tails statistically and visually to distinguish legitimate high-net-worth applicants from corrupted entries.

# %% colab={"base_uri": "https://localhost:8080/", "height": 306} executionInfo={"elapsed": 352, "status": "ok", "timestamp": 1795672905288, "user": {"displayName": "Visal Pov", "userId": "03683547320682918581"}, "user_tz": -420} id="W9c_8Ukkujtk" outputId="6dbc20ca-7b42-49a0-dc8f-3141021407f4"
df = pd.read_csv(DATA_PATH)
print("Loaded:", DATA_PATH, "| raw shape:", df.shape)
display(style_table(df.head(), caption="Raw Dataset Preview (First 5 Applications)", precision=0))

# %% colab={"base_uri": "https://localhost:8080/", "height": 803} executionInfo={"elapsed": 86, "status": "ok", "timestamp": 1795672905378, "user": {"displayName": "Visal Pov", "userId": "03683547320682918581"}, "user_tz": -420} id="0eb29c7d" outputId="348cf28b-931b-4b09-b2a9-ef47e567ef78"
# Strip whitespace from column names and string columns
df.columns = df.columns.str.strip()
for col in df.select_dtypes(include=["object", "string"]).columns:
    df[col] = df[col].str.strip()

column_details = pd.DataFrame([
    ("loan_id",                  "Identifier",  "Unique application number (row index, dropped before modeling)"),
    ("no_of_dependents",         "Numeric",     "Number of people financially dependent on the applicant"),
    ("education",                "Categorical", "Applicant education: Graduate / Not Graduate"),
    ("self_employed",            "Categorical", "Is the applicant self-employed: Yes / No"),
    ("income_annum",             "Numeric",     "Applicant annual income"),
    ("loan_amount",              "Numeric",     "Loan amount requested"),
    ("loan_term",                "Numeric",     "Loan duration in years (2-20 in this dataset)"),
    ("cibil_score",              "Numeric",     "Credit score, valid range 300-900 (higher is better)"),
    ("residential_assets_value", "Numeric",     "Value of residential property owned"),
    ("commercial_assets_value",  "Numeric",     "Value of commercial property owned"),
    ("luxury_assets_value",      "Numeric",     "Value of luxury assets owned"),
    ("bank_asset_value",         "Numeric",     "Value of bank assets / savings"),
    ("loan_status",              "Target",      "Outcome: Approved / Rejected"),
], columns=["Column", "Type", "Meaning"]).set_index("Column")
column_details["Pandas dtype"]  = df.dtypes.astype(str)
column_details["Missing"]       = df.isna().sum()
column_details["Unique values"] = df.nunique()
column_details["Example"]       = df.iloc[0]
display(style_table(column_details, caption="Dataset Schema & Completeness Audit", precision=0))

# %% colab={"base_uri": "https://localhost:8080/"} executionInfo={"elapsed": 19, "status": "ok", "timestamp": 1795672905402, "user": {"displayName": "Visal Pov", "userId": "03683547320682918581"}, "user_tz": -420} id="e4becf66" outputId="d9824aba-c0dc-4209-de7b-abe9fa36613a"
# Audit missing values, duplicate profiles, category levels, and negative numeric values
print("Total missing values             :", int(df.isna().sum().sum()))
print("Duplicate rows (ignoring loan_id):", int(df.drop(columns="loan_id").duplicated().sum()))

print("\nCleaned category values:")
for c in ["education", "self_employed", "loan_status"]:
    print(f"  {c}: {df[c].unique().tolist()}")

num_cols_all = df.select_dtypes(include="number").columns.drop("loan_id")
neg = (df[num_cols_all] < 0).sum()
print("\nNegative values per numeric column:")
print(neg[neg > 0].to_string() if (neg > 0).any() else "  None")
print("Smallest residential_assets_value (before clipping):", df["residential_assets_value"].min())

# Deterministic cleaning: clip impossible negative assets, drop ID, encode target
asset_cols = [
    "residential_assets_value",
    "commercial_assets_value",
    "luxury_assets_value",
    "bank_asset_value",
]
df[asset_cols] = df[asset_cols].clip(lower=0)
df = df.drop(columns=["loan_id"])
df["loan_status"] = df["loan_status"].map({"Approved": 1, "Rejected": 0})
assert df["loan_status"].notna().all(), "Unexpected values found in loan_status"
print("\nCleaned shape:", df.shape)

# %% colab={"base_uri": "https://localhost:8080/", "height": 405} executionInfo={"elapsed": 35, "status": "ok", "timestamp": 1795672905438, "user": {"displayName": "Visal Pov", "userId": "03683547320682918581"}, "user_tz": -420} id="b2a6bac4" outputId="1e1b8a86-386f-496a-b74e-aaf80c2b39ed"
display(style_table(
    df.describe().T.round(1),
    caption="Summary Statistics After Deterministic Cleaning",
    precision=1,
))

# %% [markdown] id="f5876bd7"
# **Data Audit Findings:**
# - **Completeness & Uniqueness:** The dataset contains **4,269 complete rows** with **0 missing values** and **0 duplicate profiles**, eliminating any risk of identical applicants appearing in both train and test splits.
# - **Domain Violation Corrected:** Exactly **28 applications** (0.66% of the dataset) contained negative `residential_assets_value` entries down to `-100,000`. Because physical property valuation cannot be negative, flooring all four asset columns at `0` resolves these recording anomalies without discarding otherwise valid applications.
# - **Distribution Scales:** Predictor magnitudes span six orders of magnitude, from `no_of_dependents` (`0–5`) and `loan_term` (`2–20` years) up to `loan_amount` (mean `15.13M`, max `39.50M`) and `luxury_assets_value` (mean `15.13M`, max `39.20M`). This large scale disparity directly motivates feature standardization in Section 4 for linear, distance-based, and kernel classifiers.
#
# ### Outlier Audit (Tukey IQR Rule)
#
# To detect extreme numeric observations systematically, we apply the **Interquartile Range (IQR) rule**. Let $Q_1$ and $Q_3$ denote the 25th and 75th percentiles of a feature:
#
# $$\text{IQR} = Q_3 - Q_1, \qquad \text{Lower Fence} = Q_1 - 1.5 \times \text{IQR}, \qquad \text{Upper Fence} = Q_3 + 1.5 \times \text{IQR}$$
#
# Observations outside $[\text{Lower Fence},\ \text{Upper Fence}]$ are flagged for visual inspection using box plots so we can distinguish genuine high-wealth profiles from data corruption.

# %% colab={"base_uri": "https://localhost:8080/", "height": 387} executionInfo={"elapsed": 99, "status": "ok", "timestamp": 1795672905540, "user": {"displayName": "Visal Pov", "userId": "03683547320682918581"}, "user_tz": -420} id="bf0775fa" outputId="5b349f67-3f21-4d3f-8128-421d0cc44e0c"
num_check = ["no_of_dependents", "income_annum", "loan_amount", "loan_term", "cibil_score"] + asset_cols

rows = []
for c in num_check:
    q1, q3 = df[c].quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n_out = int(((df[c] < lo) | (df[c] > hi)).sum())
    rows.append({
        "feature": c,
        "lower fence": lo,
        "upper fence": hi,
        "min": df[c].min(),
        "max": df[c].max(),
        "outliers": n_out,
        "% of rows": round(100 * n_out / len(df), 2),
    })
iqr_df = pd.DataFrame(rows).set_index("feature")
display(style_table(
    iqr_df,
    caption="IQR Outlier Audit Across Numeric Features",
    precision=2,
    gradient_cols=["% of rows"],
    cmap="Oranges",
))

# %% colab={"base_uri": "https://localhost:8080/"} executionInfo={"elapsed": 67, "status": "ok", "timestamp": 1795672905610, "user": {"displayName": "Visal Pov", "userId": "03683547320682918581"}, "user_tz": -420} id="efc1a16a" outputId="12f39dea-12be-40a0-dd3c-5688b80f711d"
print("CIBIL score range:", df["cibil_score"].min(), "-", df["cibil_score"].max(),
      "(valid range: 300-900)")
print("loan_term values :", sorted(int(v) for v in df["loan_term"].unique()))
print("dependents values:", sorted(int(v) for v in df["no_of_dependents"].unique()))

# %% colab={"base_uri": "https://localhost:8080/", "height": 548} executionInfo={"elapsed": 4959, "status": "ok", "timestamp": 1795672910568, "user": {"displayName": "Visal Pov", "userId": "03683547320682918581"}, "user_tz": -420} id="6d98cfee" outputId="da206ff3-51d5-43be-ef2a-c504db83a054"
fig, axes = plt.subplots(3, 3, figsize=(15, 10))
box_colors = sns.color_palette("crest", n_colors=len(num_check))
for ax, c, col in zip(axes.ravel(), num_check, box_colors):
    sns.boxplot(
        y=df[c], ax=ax, color=col, width=0.45,
        flierprops=dict(marker="o", markerfacecolor=PALETTE_REJECTED, markeredgecolor="white", markersize=4.5, alpha=0.75),
        medianprops=dict(color="#0f172a", linewidth=2),
        boxprops=dict(alpha=0.85, edgecolor="#1e293b", linewidth=1.1),
    )
    n_out = int(iqr_df.loc[c, "outliers"])
    ax.set_title(f"{c} (outliers: {n_out})", fontsize=10)
    ax.set_ylabel("")
plt.suptitle("Numeric Feature Distributions and Outlier Audit", y=1.01, fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(IMAGE_DIR / "01_outlier_boxplots.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown] id="ccb8a472"
# **Outlier Decision (Retain All Genuine Extremes):**
# - Only three asset features contain IQR-flagged upper-tail values, all representing a very small fraction of records: `residential_assets_value` (**52 rows, 1.22%**, max `29.1M` vs. upper fence `24.95M`), `commercial_assets_value` (**37 rows, 0.87%**, max `19.4M` vs. upper fence `17.05M`), and `bank_asset_value` (**5 rows, 0.12%**, max `14.7M` vs. upper fence `14.30M`).
# - Every bounded domain feature sits strictly within expected bounds: `cibil_score` spans `300–900`, `loan_term` uses clean 2-year increments from `2` to `20`, and `no_of_dependents` spans `0–5`.
# - **Business Rationale:** Right-skewed asset distributions are normal in retail banking because affluent borrowers hold disproportionately larger collateral portfolios. Removing these records would distort underwriting behavior for high-value clients, while tree ensembles naturally isolate tail values without being distorted by extreme magnitudes.
#
# ---
#
# ## 3. Exploratory Data Analysis
#
# Four analytical questions guide our feature selection and model family choices:
#
# 1. How balanced is the target class (`Approved` vs. `Rejected`), and how strongly does `cibil_score` separate outcomes?
# 2. What correlation and multicollinearity structure exists among numeric predictors?
# 3. Do categorical attributes (`education`, `self_employed`) and `loan_term` meaningfully shift approval probability?
# 4. Which features carry linear vs. non-linear predictive signal, and should all 11 predictors be retained?
#
# ### 3.1 Class Balance and Credit Score Separation

# %% colab={"base_uri": "https://localhost:8080/", "height": 304} executionInfo={"elapsed": 3746, "status": "ok", "timestamp": 1795672914318, "user": {"displayName": "Visal Pov", "userId": "03683547320682918581"}, "user_tz": -420} id="00325c7e" outputId="d1a48bb0-a4a6-4caa-c65e-07f7bad5a065"
status_name = df["loan_status"].map({1: "Approved", 0: "Rejected"})
counts = status_name.value_counts().reindex(["Approved", "Rejected"])

fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.6))

# Class distribution
wedges, texts, autotexts = ax[0].pie(
    counts.values,
    labels=counts.index,
    colors=[PALETTE_APPROVED, PALETTE_REJECTED],
    startangle=90,
    explode=(0.04, 0),
    autopct=lambda p: f"{p:.1f}%\n({int(round(p * len(df) / 100)):,})",
    pctdistance=0.72,
    wedgeprops=dict(width=0.56, edgecolor="white", linewidth=2.2),
    textprops=dict(fontsize=10, fontweight="bold"),
)
for at in autotexts:
    at.set_color("white")
    at.set_fontsize(9.5)
ax[0].axis("equal")
ax[0].set_title("Target Class Distribution")

# CIBIL score distribution by outcome
sns.histplot(
    data=df.assign(Status=status_name), x="cibil_score", hue="Status",
    bins=30, kde=True, alpha=0.55, edgecolor="white", linewidth=0.5,
    palette={"Approved": PALETTE_APPROVED, "Rejected": PALETTE_REJECTED},
    ax=ax[1],
)
ax[1].axvline(550, color=PALETTE_SLATE, linestyle="--", linewidth=1.4, label="Visual split (~550)")
ax[1].set_title("CIBIL Score Distribution by Loan Outcome")
ax[1].set_xlabel("CIBIL Score")
ax[1].set_ylabel("Applications")
plt.tight_layout()
plt.savefig(IMAGE_DIR / "02_class_balance_cibil.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown] id="1781bd22"
# **Findings & Insights (Class Balance and Credit Threshold):**
# - **Moderate Class Imbalance:** Out of 4,269 applications, **2,656 (62.2%)** are `Approved` and **1,613 (37.8%)** are `Rejected`. Because a trivial majority-class predictor already achieves 62.2% accuracy, raw accuracy alone is insufficient; we therefore stratify every split and prioritize **F1-score**, **ROC-AUC**, and **PR-AUC** during evaluation.
# - **Dominant Non-Linear Credit Cutoff:** The CIBIL distribution exhibits a striking regime shift near **`cibil_score = 550`**. Across the dataset, applicants with `cibil_score >= 550` ($n = 2,484$) achieve a **99.5% approval rate**, whereas applicants with `cibil_score < 550` ($n = 1,785$) are approved only **10.4%** of the time. This steep step-function boundary strongly favors decision-tree and ensemble models over purely linear classifiers.
# - **Remaining Sub-550 Approvals:** The 10.4% of sub-550 applicants who still receive approval confirm that `cibil_score` is not the sole underwriting rule; secondary interactions (such as short repayment terms and collateral ratios) govern edge cases.
#
# ### 3.2 Correlation Structure
#
# The **Pearson correlation coefficient** $r \in [-1, 1]$ measures the strength and direction of the *linear* association between two numeric variables $X$ and $Y$:
#
# $$r_{X, Y} = \frac{\sum_{i=1}^{n} (x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum_{i=1}^{n} (x_i - \bar{x})^2} \sqrt{\sum_{i=1}^{n} (y_i - \bar{y})^2}}$$
#
# Values near $\pm 1$ indicate strong linear dependence (potential multicollinearity among predictors), whereas values near $0$ indicate the absence of a linear trend (though strong non-linear or interaction effects may still exist).

# %% colab={"base_uri": "https://localhost:8080/", "height": 701} executionInfo={"elapsed": 2436, "status": "ok", "timestamp": 1795672916748, "user": {"displayName": "Visal Pov", "userId": "03683547320682918581"}, "user_tz": -420} id="bae6a2b9" outputId="301b7914-bcdf-4d2b-99b4-0000aca6e86f"
corr = df.corr(numeric_only=True)
mask = np.triu(np.ones_like(corr, dtype=bool))

plt.figure(figsize=(9.5, 7.5))
sns.heatmap(
    corr, mask=mask, annot=True, fmt=".2f", annot_kws={"size": 8.5, "weight": "semibold"},
    cmap="RdBu_r", center=0, vmin=-1, vmax=1, square=True,
    linewidths=0.8, linecolor="white", cbar_kws={"shrink": 0.82, "label": "Pearson r"},
)
plt.title("Numeric Feature Correlation Matrix")
plt.tight_layout()
plt.savefig(IMAGE_DIR / "03_correlation_heatmap.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown] id="b9176dc4"
# **Findings & Insights (Correlation & Multicollinearity):**
# - **Strong Target Correlations:** Only two features exhibit notable linear correlation with `loan_status`: `cibil_score` ($r = +0.77$) and `loan_term` ($r = -0.11$). All income and asset variables show near-zero standalone linear correlation ($|r| \le 0.02$).
# - **Wealth & Borrowing Collinearity Block:** `income_annum` is tightly correlated with `luxury_assets_value` ($r = 0.93$), `loan_amount` ($r = 0.93$), and `bank_asset_value` ($r = 0.85$), and `loan_amount` is likewise correlated with `luxury_assets_value` ($r = 0.86$). This reflects realistic lending economics: higher-income applicants request larger loans and accumulate greater assets proportionally.
# - **Modeling Implication:** While strong multicollinearity can inflate coefficient variance in unregularized linear models, L2-regularized `LogisticRegression` and tree-based ensembles (`Decision Tree`, `Random Forest`, `Gradient Boosting`) handle correlated features reliably. Crucially, the near-zero univariate correlation of `income_annum` and `loan_amount` masks their joint affordability ratio (`loan_amount / income_annum`), which non-linear models can learn from both columns together.
#
# ### 3.3 Categorical Features and Loan Term

# %% colab={"base_uri": "https://localhost:8080/", "height": 236} executionInfo={"elapsed": 6, "status": "ok", "timestamp": 1795672916758, "user": {"displayName": "Visal Pov", "userId": "03683547320682918581"}, "user_tz": -420} id="7bce154c" outputId="d210c5dd-448f-4a0a-cc61-8633f775e631"
term_rate    = df.groupby("loan_term")["loan_status"].mean()
overall_rate = df["loan_status"].mean()

cat_summary = pd.concat([
    df.groupby("education")["loan_status"].agg(Applications="count", Approval_Rate="mean")
      .assign(Feature="education").reset_index().rename(columns={"education": "Group"}),
    df.groupby("self_employed")["loan_status"].agg(Applications="count", Approval_Rate="mean")
      .assign(Feature="self_employed").reset_index().rename(columns={"self_employed": "Group"}),
], ignore_index=True)[["Feature", "Group", "Applications", "Approval_Rate"]].set_index(["Feature", "Group"])
display(style_table(
    cat_summary,
    caption="Approval Rate by Categorical Features",
    precision=4,
    gradient_cols=["Approval_Rate"],
    cmap="Greens",
))

# %% colab={"base_uri": "https://localhost:8080/", "height": 374} executionInfo={"elapsed": 729, "status": "ok", "timestamp": 1795672917489, "user": {"displayName": "Visal Pov", "userId": "03683547320682918581"}, "user_tz": -420} id="e0a38e00" outputId="9f578f5c-3c73-43da-90bf-7cb5691984e5"
x_pos = np.arange(len(term_rate))
bar_colors = [PALETTE_APPROVED if v >= overall_rate else PALETTE_PRIMARY for v in term_rate.values]

fig, ax = plt.subplots(figsize=(9.5, 4.4))
ax.bar(x_pos, term_rate.values, color=bar_colors, width=0.62, alpha=0.88, edgecolor="white", linewidth=1)
ax.plot(x_pos, term_rate.values, color=PALETTE_SLATE, marker="o", linewidth=1.6, markersize=5, zorder=4)
ax.fill_between(
    x_pos, overall_rate, term_rate.values,
    where=(term_rate.values >= overall_rate), interpolate=True,
    color=PALETTE_APPROVED, alpha=0.16, label="Above baseline",
)
ax.fill_between(
    x_pos, overall_rate, term_rate.values,
    where=(term_rate.values < overall_rate), interpolate=True,
    color=PALETTE_REJECTED, alpha=0.14, label="Below baseline",
)
ax.axhline(
    overall_rate, color=PALETTE_REJECTED, linestyle="--", linewidth=1.8,
    label=f"Overall baseline ({overall_rate:.1%})",
)
for xi, v in zip(x_pos, term_rate.values):
    ax.text(xi, v + 0.018, f"{v:.1%}", ha="center", va="bottom", fontsize=9, fontweight="semibold")
ax.set_xticks(x_pos)
ax.set_xticklabels(term_rate.index.astype(int))
ax.set_ylim(0, min(1.06, term_rate.max() + 0.14))
ax.set_title("Loan Approval Rate by Loan Term")
ax.set_xlabel("Loan Term (years)")
ax.set_ylabel("Approval Rate")
ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True)
plt.tight_layout()
plt.savefig(IMAGE_DIR / "04_loan_term_approval_rate.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown] id="86074a80"
# **Findings & Insights (Categorical Parity and Duration Risk):**
# - **Demographic Parity:** Both categorical features are nearly evenly split and exhibit virtually identical approval rates: `Graduate` (**62.45%**, $n = 2,144$) vs. `Not Graduate` (**61.98%**, $n = 2,125$), and `self_employed = Yes` (**62.23%**, $n = 2,150$) vs. `No` (**62.20%**, $n = 2,119$). The under-0.5 percentage point difference indicates that lending decisions in this dataset are governed by creditworthiness and repayment terms rather than education or employment type.
# - **Sharp Short-Term Loan Premium:** `loan_term` exhibits a pronounced non-linear step change rather than a smooth downward slope. Short-duration loans of **2 years (78.0%)** and **4 years (81.9%)** sit **15.8 to 19.7 percentage points above** the 62.2% dataset baseline. Every duration from **6 to 20 years** falls below baseline, clustering narrowly between **52.5% (10 years)** and **60.9% (18 years)**.
# - **Underwriting Interpretation:** Shorter maturity periods limit the bank's exposure window to macroeconomic shocks or borrower income disruption, making lenders far more willing to approve borderline credit scores when repayment completes within 2 to 4 years.
#
# ### 3.4 3D Credit Landscape & Feature Relevance
#
# To inspect how the two strongest signals (`cibil_score` and `loan_term`) interact with requested `loan_amount`, we visualize a 900-application stratified view in 3D space before quantifying univariate relevance with both Pearson correlation and **Mutual Information (MI)**.
#
# **Mutual Information** $I(X; Y)$ measures the reduction in uncertainty (entropy) about target $Y$ gained by observing feature $X$, capturing *any* linear or non-linear statistical dependency (measured in nats when using the natural logarithm):
#
# $$I(X; Y) = \sum_{x \in \mathcal{X}} \sum_{y \in \mathcal{Y}} p(x, y) \ln \left( \frac{p(x, y)}{p(x)\,p(y)} \right)$$
#
# Unlike Pearson $r$, $I(X; Y) \ge 0$ is strictly zero if and only if $X$ and $Y$ are statistically independent.

# %% colab={"base_uri": "https://localhost:8080/", "height": 804} executionInfo={"elapsed": 1090, "status": "ok", "timestamp": 1795672918583, "user": {"displayName": "Visal Pov", "userId": "03683547320682918581"}, "user_tz": -420} id="3995d4ac" outputId="b6b80ab8-93a9-4811-d9ec-35fbf9f0007e"
sample_3d = df.sample(n=min(900, len(df)), random_state=RANDOM_STATE)
approved_3d = sample_3d[sample_3d["loan_status"] == 1]
rejected_3d = sample_3d[sample_3d["loan_status"] == 0]

fig = plt.figure(figsize=(10.5, 6.8))
ax = fig.add_subplot(111, projection="3d")
ax.scatter(
    approved_3d["cibil_score"], approved_3d["loan_term"], approved_3d["loan_amount"] / 1e6,
    c=PALETTE_APPROVED, marker="o", s=24, alpha=0.58, edgecolors="white", linewidth=0.3,
    label="Approved",
)
ax.scatter(
    rejected_3d["cibil_score"], rejected_3d["loan_term"], rejected_3d["loan_amount"] / 1e6,
    c=PALETTE_REJECTED, marker="D", s=26, alpha=0.68, edgecolors="white", linewidth=0.3,
    label="Rejected",
)
ax.set_xlabel("CIBIL Score", labelpad=8)
ax.set_ylabel("Loan Term (years)", labelpad=8)
ax.set_zlabel("Loan Amount (Millions)", labelpad=8)
ax.set_title("Applicant Distribution by CIBIL Score, Loan Term, and Loan Amount", pad=14)
style_3d_axis(ax, elev=22, azim=132)
ax.legend(loc="upper left", bbox_to_anchor=(0.02, 0.96), frameon=True, markerscale=1.3)
plt.tight_layout()
plt.savefig(IMAGE_DIR / "05_3d_credit_landscape.png", dpi=150, bbox_inches="tight")
plt.show()

# %% colab={"base_uri": "https://localhost:8080/", "height": 415} executionInfo={"elapsed": 7, "status": "ok", "timestamp": 1795672918601, "user": {"displayName": "Visal Pov", "userId": "03683547320682918581"}, "user_tz": -420} id="06f11686" outputId="b60ad69b-9ce2-42e7-e401-7bbfdb5fc2d4"
target   = "loan_status"
features = [c for c in df.columns if c != target]

enc = df[features].copy()
enc["education"]     = (enc["education"] == "Graduate").astype(int)
enc["self_employed"] = (enc["self_employed"] == "Yes").astype(int)

discrete_cols = ["education", "self_employed", "no_of_dependents", "loan_term"]
relevance = pd.DataFrame({
    "correlation with target": enc.corrwith(df[target]),
    "mutual information": mutual_info_classif(
        enc, df[target],
        discrete_features=enc.columns.isin(discrete_cols),
        random_state=RANDOM_STATE,
    ),
}, index=features).sort_values("mutual information", ascending=False).round(4)
display(style_table(
    relevance,
    caption="Feature Relevance: Pearson Correlation vs. Mutual Information",
    precision=4,
    gradient_cols=["mutual information"],
    cmap="Blues",
))

# %% colab={"base_uri": "https://localhost:8080/", "height": 300} executionInfo={"elapsed": 886, "status": "ok", "timestamp": 1795672919547, "user": {"displayName": "Visal Pov", "userId": "03683547320682918581"}, "user_tz": -420} id="77df2107" outputId="02778d36-dc15-4a81-fb3a-3fd4aee060e8"
fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))

mi_sorted = relevance["mutual information"].sort_values()
mi_colors = sns.color_palette("Blues", n_colors=len(mi_sorted))
ax[0].barh(mi_sorted.index, mi_sorted.values, color=mi_colors, edgecolor="#1e293b", linewidth=0.4)
for idx, val in enumerate(mi_sorted.values):
    ax[0].text(val + 0.008, idx, f"{val:.4f}", va="center", fontsize=8.5)
ax[0].set_xlim(0, mi_sorted.max() * 1.18)
ax[0].set_title("Mutual Information with Loan Status")
ax[0].set_xlabel("Mutual Information (nats)")

corr_sorted = relevance["correlation with target"].sort_values()
corr_colors = [PALETTE_APPROVED if v >= 0 else PALETTE_REJECTED for v in corr_sorted.values]
ax[1].barh(corr_sorted.index, corr_sorted.values, color=corr_colors, alpha=0.88, edgecolor="#1e293b", linewidth=0.4)
ax[1].axvline(0, color=PALETTE_SLATE, linewidth=1)
for idx, val in enumerate(corr_sorted.values):
    offset = 0.018 if val >= 0 else -0.018
    ax[1].text(val + offset, idx, f"{val:+.3f}", va="center", ha="left" if val >= 0 else "right", fontsize=8.5)
ax[1].set_xlim(min(-0.25, corr_sorted.min() - 0.14), corr_sorted.max() + 0.16)
ax[1].set_title("Pearson Correlation with Loan Status")
ax[1].set_xlabel("Pearson r")

plt.tight_layout()
plt.savefig(IMAGE_DIR / "06_feature_relevance.png", dpi=150, bbox_inches="tight")
plt.show()

# %% colab={"base_uri": "https://localhost:8080/"} executionInfo={"elapsed": 18, "status": "ok", "timestamp": 1795672919570, "user": {"displayName": "Visal Pov", "userId": "03683547320682918581"}, "user_tz": -420} id="228eb647" outputId="daf359cf-f610-4549-ceb2-d8f0178da665"
print("Target  :", target)
print("Features:", features, f"({len(features)})")
print("\nFeature pairs with |correlation| > 0.8 (possible redundancy):")
cm = enc.corr().abs().where(np.triu(np.ones((len(features),) * 2, dtype=bool), k=1))
high_corr = cm.stack().loc[lambda s: s > 0.8].round(3)
print(high_corr.to_string() if not high_corr.empty else "  None")

# %% [markdown] id="1ffafd32"
# **Feature Selection Decision (Retain All 11 Predictors):**
# - The 3D credit landscape visually confirms two clean decision structures: a vertical plane around `cibil_score ≈ 550` separating the bulk of approvals from rejections, plus a cluster of approved green points below 550 concentrated at short loan terms (`2–4` years).
# - Both univariate metrics rank `cibil_score` (`MI = 0.5042`, $r = +0.7705$) and `loan_term` (`MI = 0.0193`, $r = -0.1130$) as the primary individual signals, while `income_annum`, `loan_amount`, and asset fields register near-zero univariate relevance (`MI <= 0.0069`).
# - **Why Retain Low-Univariate Features?** Univariate statistics evaluate one feature at a time and are blind to multi-feature interactions. Underwriting affordability depends on *ratios* such as loan-to-income (`loan_amount / income_annum`) and collateral coverage, which tree ensembles recover through nested splits (verified later by permutation importance in Section 7.3, where `loan_amount` and `income_annum` rank #3 and #4). With 4,269 observations and only 11 predictors ($n/p \approx 388$), retaining all features incurs negligible overfitting risk.
#
# ---
#
# ## 4. Preprocessing Pipeline, Split & 50/50 Random Undersampling
#
# We partition the dataset using a **stratified 80 / 20 train/test split** (`3,415` training rows, `854` held-out test rows). **Stratification** preserves the real-world class ratio (`62.23%` train vs. `62.18%` test) across partitions, ensuring our held-out evaluation measures realistic production performance.
#
# To eliminate majority-class bias during model fitting without introducing synthetic records or extra serving dependencies, we apply **random undersampling of the majority (`Approved`) class** to an exact **50 / 50** split **exclusively on training data**:
#
# - **Leak-Free Cross-Validation (`BalancedStratifiedKFold`):** Inside 5-fold stratified cross-validation, *only* each fold's training split is randomly undersampled to 50/50 (`1,032` Approved + `1,032` Rejected = `2,064` rows), while every validation fold remains at the untouched real-world `62.2% / 37.8%` distribution (`683` rows).
# - **Final Model Training (`X_train_bal`, `y_train_bal`):** All tuned individual models and the stacking meta-classifier are fitted on the exact 50/50 undersampled training set (`1,290` Approved + `1,290` Rejected = `2,580` real rows, dropping `835` Approved training rows). The held-out test set (`854` rows, `62.18% / 37.82%`) is never resampled or touched until final verification.
# - **Pure scikit-learn Deployment:** Because undersampling happens strictly at training time, the serialized `loan_pipeline.joblib` remains a pure scikit-learn `Pipeline` with zero `imbalanced-learn` runtime dependency.
#
# All statistical transformations are encapsulated inside a scikit-learn `ColumnTransformer` fitted exclusively on balanced training folds to prevent **data leakage**:
#
# - **Defensive Imputation (`SimpleImputer`):** Even though the historical CSV has 0 missing values, embedding `most_frequent` (categorical) and `median` (numeric) imputers inside the serialized pipeline ensures production API payloads with `null` fields degrade gracefully rather than raising runtime exceptions.
# - **Categorical Encoding (`OneHotEncoder`):** `drop="if_binary"` encodes binary categories (`education`, `self_employed`) into single indicator columns (`0/1`), avoiding collinear dummy-variable traps while `handle_unknown="ignore"` protects against unseen categories at inference time.
# - **Numeric Standardization (`StandardScaler`):** Centers and scales each numeric feature using training-set mean $\mu_{\text{train}}$ and standard deviation $\sigma_{\text{train}}$:
#
# $$z_{ij} = \frac{x_{ij} - \mu_{\text{train}, j}}{\sigma_{\text{train}, j}}$$
#
# Standardization is essential for distance-based (`KNN`), kernel-based (`SVM`), and regularized linear (`Logistic Regression`) learners so high-magnitude monetary features (in tens of millions) do not dominate small-scale integer features (`loan_term`, `no_of_dependents`).

# %% colab={"base_uri": "https://localhost:8080/"} executionInfo={"elapsed": 12, "status": "ok", "timestamp": 1795672919587, "user": {"displayName": "Visal Pov", "userId": "03683547320682918581"}, "user_tz": -420} id="fa300681" outputId="8ccd3ec0-a7c3-4c6b-82c1-87b754ecb713"
def undersample_indices(y_arr, random_state: int = RANDOM_STATE) -> np.ndarray:
    """Return shuffled positional indices with the majority class randomly undersampled to 50/50."""
    y_np = np.asarray(y_arr)
    rng = np.random.default_rng(random_state)
    pos_idx = np.flatnonzero(y_np == 1)
    neg_idx = np.flatnonzero(y_np == 0)
    n_min = min(len(pos_idx), len(neg_idx))
    pos_keep = rng.choice(pos_idx, size=n_min, replace=False) if len(pos_idx) > n_min else pos_idx
    neg_keep = rng.choice(neg_idx, size=n_min, replace=False) if len(neg_idx) > n_min else neg_idx
    kept = np.concatenate([pos_keep, neg_keep])
    rng.shuffle(kept)
    return kept


def undersample_majority(X_in: pd.DataFrame, y_in: pd.Series, random_state: int = RANDOM_STATE):
    """Randomly undersample the majority class to an exact 50/50 split using only real rows."""
    idx = undersample_indices(y_in, random_state=random_state)
    return X_in.iloc[idx].copy(), y_in.iloc[idx].copy()


class BalancedStratifiedKFold:
    """Stratified K-Fold splitter that undersamples ONLY each training fold to 50/50
    while keeping every validation fold at the real-world class distribution."""

    def __init__(self, n_splits: int = 5, shuffle: bool = True, random_state: int = 42):
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state

    def split(self, X, y, groups=None):
        skf = StratifiedKFold(
            n_splits=self.n_splits, shuffle=self.shuffle, random_state=self.random_state
        )
        y_np = np.asarray(y)
        for fold_i, (tr_idx, val_idx) in enumerate(skf.split(X, y_np)):
            bal_rel = undersample_indices(y_np[tr_idx], random_state=self.random_state + fold_i)
            yield tr_idx[bal_rel], val_idx

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits


X, y = df[features], df[target]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE,
)
X_train_bal, y_train_bal = undersample_majority(X_train, y_train, random_state=RANDOM_STATE)

split_summary = pd.DataFrame([
    {
        "Partition": "Full Train (Original 62/37)",
        "Rows": len(y_train),
        "Approved (1)": int((y_train == 1).sum()),
        "Rejected (0)": int((y_train == 0).sum()),
        "Approval Rate": round(float(y_train.mean()), 4),
    },
    {
        "Partition": "Balanced Train (50/50 Undersampled)",
        "Rows": len(y_train_bal),
        "Approved (1)": int((y_train_bal == 1).sum()),
        "Rejected (0)": int((y_train_bal == 0).sum()),
        "Approval Rate": round(float(y_train_bal.mean()), 4),
    },
    {
        "Partition": "Held-Out Test (Untouched Real Prior)",
        "Rows": len(y_test),
        "Approved (1)": int((y_test == 1).sum()),
        "Rejected (0)": int((y_test == 0).sum()),
        "Approval Rate": round(float(y_test.mean()), 4),
    },
]).set_index("Partition")
display(style_table(split_summary, caption="Train / Balanced-Train / Held-Out Test Split Summary", precision=4))

# %% id="f4a07001"
# Figure 07: Data Split & 50/50 Random Undersampling Process (matching Figure 02 donut & palette style)
full_app, full_rej = int((y == 1).sum()), int((y == 0).sum())
tr_app, tr_rej     = int((y_train == 1).sum()), int((y_train == 0).sum())
bal_app, bal_rej   = int((y_train_bal == 1).sum()), int((y_train_bal == 0).sum())
te_app, te_rej     = int((y_test == 1).sum()), int((y_test == 0).sum())
dropped_app        = tr_app - bal_app

fig = plt.figure(figsize=(15.4, 5.1))
gs = fig.add_gridspec(1, 3, width_ratios=[1.85, 1.0, 1.0], wspace=0.22)
ax_bar = fig.add_subplot(gs[0, 0])
ax_d1  = fig.add_subplot(gs[0, 1])
ax_d2  = fig.add_subplot(gs[0, 2])

stages = [
    "1. Full Dataset\n(62.2 / 37.8)",
    "2. 80% Train\n(Before Balance)",
    "3. Balanced Train\n(50.0 / 50.0)",
    "4. 20% Held-Out\nTest (Untouched)",
]
x_st = np.arange(len(stages))
rej_vals  = np.array([full_rej, tr_rej, bal_rej, te_rej])
app_vals  = np.array([full_app, tr_app, bal_app, te_app])
drop_vals = np.array([0, 0, dropped_app, 0])

w = 0.56
ax_bar.bar(x_st, rej_vals, width=w, color=PALETTE_REJECTED, edgecolor="white", linewidth=1.2, label="Rejected (0)")
ax_bar.bar(x_st, app_vals, width=w, bottom=rej_vals, color=PALETTE_APPROVED, edgecolor="white", linewidth=1.2, label="Approved (1)")
ax_bar.bar(
    x_st, drop_vals, width=w, bottom=rej_vals + app_vals,
    color="#e2e8f0", edgecolor="#64748b", linewidth=1.1, hatch="///", alpha=0.85,
    label="Dropped Approved (train only)",
)

for xi, (rv, av, dv) in enumerate(zip(rej_vals, app_vals, drop_vals)):
    ax_bar.text(xi, rv / 2, f"{rv:,}", ha="center", va="center", color="white", fontsize=8.8, fontweight="bold")
    ax_bar.text(xi, rv + av / 2, f"{av:,}", ha="center", va="center", color="white", fontsize=8.8, fontweight="bold")
    if dv > 0:
        ax_bar.text(xi, rv + av + dv / 2, f"-{dv:,}", ha="center", va="center", color="#334155", fontsize=8.5, fontweight="bold")
        ax_bar.text(xi, rv + av + dv + 95, f"Kept: {rv + av:,}", ha="center", va="bottom", color="#0f172a", fontsize=9, fontweight="bold")
    else:
        ax_bar.text(xi, rv + av + 95, f"{rv + av:,}", ha="center", va="bottom", color="#0f172a", fontsize=9, fontweight="bold")

# Process flow annotations placed cleanly above bars with white pill backgrounds
ax_bar.annotate(
    "80/20 stratified", xy=(0.76, 3860), xytext=(0.48, 4480),
    arrowprops=dict(arrowstyle="->", color=PALETTE_SLATE, lw=1.4, connectionstyle="arc3,rad=-0.18"),
    ha="center", va="center", fontsize=8.0, fontweight="semibold", color=PALETTE_SLATE,
    bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#cbd5e1", alpha=0.95),
)
ax_bar.annotate(
    "Undersample majority", xy=(1.76, 3440), xytext=(1.46, 3980),
    arrowprops=dict(arrowstyle="->", color=PALETTE_PRIMARY, lw=1.4, connectionstyle="arc3,rad=-0.18"),
    ha="center", va="center", fontsize=8.0, fontweight="semibold", color=PALETTE_PRIMARY,
    bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#bfdbfe", alpha=0.95),
)

ax_bar.set_xticks(x_st)
ax_bar.set_xticklabels(stages, fontsize=8.8)
ax_bar.set_ylim(0, 5050)
ax_bar.set_ylabel("Applications")
ax_bar.set_title("Step-by-Step Split & Random Undersampling Process", pad=12)
ax_bar.legend(loc="upper right", frameon=True, fontsize=8.2)


def draw_balance_donut(ax, counts_pair, title):
    total = sum(counts_pair)
    wedges, texts, autotexts = ax.pie(
        counts_pair,
        labels=["Approved", "Rejected"],
        colors=[PALETTE_APPROVED, PALETTE_REJECTED],
        startangle=90,
        explode=(0.03, 0),
        autopct=lambda p: f"{p:.1f}%\n({int(round(p * total / 100)):,})",
        pctdistance=0.72,
        wedgeprops=dict(width=0.56, edgecolor="white", linewidth=2.2),
        textprops=dict(fontsize=9.2, fontweight="bold"),
    )
    for at in autotexts:
        at.set_color("white")
        at.set_fontsize(8.8)
    ax.axis("equal")
    ax.set_title(title, pad=10)


draw_balance_donut(ax_d1, [bal_app, bal_rej], f"Balanced Train Set\n(50/50 · n={bal_app + bal_rej:,})")
draw_balance_donut(ax_d2, [te_app, te_rej], f"Held-Out Test Set\n(Real Prior · n={te_app + te_rej:,})")

fig.suptitle("Train / Test Stratification and 50/50 Training-Only Undersampling", y=1.05, fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(IMAGE_DIR / "07_undersampling_split_process.png", dpi=150, bbox_inches="tight")
plt.show()

# %% id="f4a08001"
# Figure 08: Leak-Free 5-Fold BalancedStratifiedKFold CV Process Schematic
cv_preview = BalancedStratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
fold_labels, tr_a_list, tr_r_list, dr_a_list, va_a_list, va_r_list = [], [], [], [], [], []
y_tr_np = np.asarray(y_train)
n_tr_total = len(y_tr_np)

for fi, (tr_idx, val_idx) in enumerate(cv_preview.split(X_train, y_train), start=1):
    tr_a = int((y_tr_np[tr_idx] == 1).sum())
    tr_r = int((y_tr_np[tr_idx] == 0).sum())
    va_a = int((y_tr_np[val_idx] == 1).sum())
    va_r = int((y_tr_np[val_idx] == 0).sum())
    dr_a = n_tr_total - (tr_a + tr_r + va_a + va_r)
    fold_labels.append(f"Fold {fi}")
    tr_a_list.append(tr_a)
    tr_r_list.append(tr_r)
    dr_a_list.append(dr_a)
    va_a_list.append(va_a)
    va_r_list.append(va_r)

y_pos = np.arange(CV_FOLDS)[::-1]
tr_a_arr = np.array(tr_a_list)
tr_r_arr = np.array(tr_r_list)
dr_a_arr = np.array(dr_a_list)
va_a_arr = np.array(va_a_list)
va_r_arr = np.array(va_r_list)

fig, ax = plt.subplots(figsize=(12.6, 4.9))
bh = 0.56
l0 = np.zeros(CV_FOLDS)
l1 = tr_a_arr
l2 = l1 + tr_r_arr
l3 = l2 + dr_a_arr
l4 = l3 + va_a_arr

ax.barh(y_pos, tr_a_arr, left=l0, height=bh, color=PALETTE_APPROVED, edgecolor="white", linewidth=1.2, label="Train Fold — Approved (50%)")
ax.barh(y_pos, tr_r_arr, left=l1, height=bh, color=PALETTE_REJECTED, edgecolor="white", linewidth=1.2, label="Train Fold — Rejected (50%)")
ax.barh(y_pos, dr_a_arr, left=l2, height=bh, color="#e2e8f0", edgecolor="#64748b", linewidth=1.0, hatch="///", alpha=0.85, label="Dropped Approved (train fold only)")
ax.barh(y_pos, va_a_arr, left=l3, height=bh, color=PALETTE_PRIMARY, edgecolor="white", linewidth=1.2, label="Val Fold — Approved (62.2%)")
ax.barh(y_pos, va_r_arr, left=l4, height=bh, color=PALETTE_AMBER, edgecolor="white", linewidth=1.2, label="Val Fold — Rejected (37.8%)")

for yi, ta, tr, da, va, vr in zip(y_pos, tr_a_arr, tr_r_arr, dr_a_arr, va_a_arr, va_r_arr):
    ax.text(ta / 2, yi, f"{ta:,}", ha="center", va="center", color="white", fontsize=8.8, fontweight="bold")
    ax.text(ta + tr / 2, yi, f"{tr:,}", ha="center", va="center", color="white", fontsize=8.8, fontweight="bold")
    ax.text(ta + tr + da / 2, yi, f"-{da:,}", ha="center", va="center", color="#334155", fontsize=8.4, fontweight="bold")
    ax.text(ta + tr + da + va / 2, yi, f"{va:,}", ha="center", va="center", color="white", fontsize=8.6, fontweight="bold")
    ax.text(ta + tr + da + va + vr / 2, yi, f"{vr:,}", ha="center", va="center", color="white", fontsize=8.4, fontweight="bold")

# Region dividers and column headers
ax.axvline(float(l2.mean()), color=PALETTE_SLATE, linestyle="--", linewidth=1.2, alpha=0.7)
ax.axvline(float(l3.mean()), color=PALETTE_PRIMARY, linestyle="--", linewidth=1.4, alpha=0.85)
ax.text(float(l2.mean()) / 2, CV_FOLDS - 0.35, "50/50 Undersampled Train Fold (~2,064 rows)",
        ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#0f172a")
ax.text(float(l2.mean() + l3.mean()) / 2, CV_FOLDS - 0.35, "Dropped\n(~668)",
        ha="center", va="bottom", fontsize=8.4, fontweight="semibold", color="#475569")
ax.text(float(l3.mean() + n_tr_total) / 2, CV_FOLDS - 0.35, "Untouched Val Fold\n(683 rows · 62/37)",
        ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=PALETTE_PRIMARY)

ax.set_yticks(y_pos)
ax.set_yticklabels(fold_labels, fontsize=9.5, fontweight="semibold")
ax.set_xlim(0, n_tr_total + 40)
ax.set_ylim(-0.6, CV_FOLDS + 0.35)
ax.set_xlabel("Training-Set Applications Partitioned per Fold (Total X_train = 3,415)")
ax.set_title("Leak-Free 5-Fold BalancedStratifiedKFold Cross-Validation Process", pad=16)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, frameon=True, fontsize=8.8)
plt.tight_layout()
plt.savefig(IMAGE_DIR / "08_balanced_cv_folds_process.png", dpi=150, bbox_inches="tight")
plt.show()

cat_cols = ["education", "self_employed"]
num_cols = [c for c in X.columns if c not in cat_cols]

cat_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("ohe", OneHotEncoder(handle_unknown="ignore", drop="if_binary")),
])
num_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])
preprocessor = ColumnTransformer([
    ("cat", cat_pipe, cat_cols),
    ("num", num_pipe, num_cols),
])

print("\nCategorical columns:", cat_cols)
print("Numeric columns    :", num_cols)

# %% colab={"base_uri": "https://localhost:8080/"} executionInfo={"elapsed": 12, "status": "ok", "timestamp": 1795672919601, "user": {"displayName": "Visal Pov", "userId": "03683547320682918581"}, "user_tz": -420} id="684fb7f8" outputId="6d3dbd90-3039-4ebf-f0cb-e37ad47947cb"
# Verify transformed feature matrix shape, missing values, and encoded feature names on balanced training set
pre_check = clone(preprocessor)
X_train_t = pre_check.fit_transform(X_train_bal)
out_names = pre_check.get_feature_names_out()

print("Transformed X_train_bal shape:", X_train_t.shape)
print("Any NaNs after transform     :", bool(np.isnan(X_train_t).any()))
print("Output feature names         :", list(out_names))

# %% colab={"base_uri": "https://localhost:8080/", "height": 387} executionInfo={"elapsed": 7, "status": "ok", "timestamp": 1795672919609, "user": {"displayName": "Visal Pov", "userId": "03683547320682918581"}, "user_tz": -420} id="a32d1f14" outputId="46203232-71b2-4e28-f86d-da5422da7222"
X_train_t_df = pd.DataFrame(X_train_t, columns=out_names)
num_out_cols = [c for c in out_names if c.startswith("num__")]
num_df = X_train_t_df[num_out_cols].rename(
    columns=lambda c: c.removeprefix("num__").replace("_", " ").title()
)

scale_check = pd.DataFrame({
    "Mean":   num_df.mean().round(4) + 0.0,
    "Std":    num_df.std(ddof=0).round(4) + 0.0,
    "Min":    num_df.min(),
    "Median": num_df.median(),
    "Max":    num_df.max(),
})
scale_check.index.name = "Numeric Feature"

display(style_table(scale_check, caption="Post-Scaling Sanity Check (Train Numeric Features)", precision=4))

# %% [markdown] id="f32a485a"
# **Preprocessing Verification Findings:**
# - The fitted `ColumnTransformer` preserves an exact `(2580, 11)` balanced training matrix (`1,290` Approved / `1,290` Rejected) with **0 NaN values**: 2 binary indicators (`cat__education_Not Graduate`, `cat__self_employed_Yes`) plus 9 standardized numeric columns.
# - Every numeric feature achieves **Mean = 0.0000** and **Std = 1.0000** on `X_train_bal`. The standardized `Min`/`Max` range highlights distribution symmetry vs. skewness: uniform-like features (`Income Annum` `[-1.77, +1.73]`, `Cibil Score` `[-1.54, +1.93]`) stay roughly symmetric, while right-skewed asset classes (`Residential Assets Value`, `Commercial Assets Value`, `Bank Asset Value`) reach `+3.03` to `+3.36` standard deviations above the mean.
# - All model benchmarking (Section 5), hyperparameter tuning (Section 6.1), and meta-classifier fitting (Section 6.2) train exclusively on 50/50 undersampled training folds; validation folds and the 854-row held-out test set remain untouched at the real-world `62.2% / 37.8%` prior.
#
# ---
#
# ## 5. Model Selection & Benchmarking
#
# To ensure model selection is grounded in disciplined evidence, we benchmark **6 diverse classifiers** against a naive **`DummyClassifier` (stratified 50/50 baseline)** using **leak-free 5-fold balanced cross-validation** (`BalancedStratifiedKFold`) on the training set. (On an exact 50/50 training fold, `strategy="most_frequent"` breaks ties by predicting only `Rejected`, yielding `F1 = 0.0`; `strategy="stratified"` therefore serves as the clean random-chance anchor.)
#
# - **Balanced Stratified $K$-Fold Cross-Validation ($K = 5$):** Partitions `X_train` into 5 stratified folds, then randomly undersamples *only* each fold's training split to an exact 50/50 balance (`~2,064` rows) while evaluating on the untouched real-world validation fold (`~683` rows, `62.2% / 37.8%`). Reporting **$\text{mean} \pm \text{std}$** across folds quantifies both expected generalization and variance stability.
# - **Overfitting Diagnostic (`F1 Gap`):** Computing `return_train_score=True` lets us measure the train-validation gap:
#
# $$\Delta_{\text{overfit}} = \text{F1}_{\text{train}} - \text{F1}_{\text{CV}}$$
#
# Large positive gaps reveal variance/memorization, whereas low training and CV scores together indicate underfitting (high bias).
#
# | Model | Family / Role |
# |---|---|
# | Baseline (Stratified 50/50) | Random-chance 50/50 anchor (`DummyClassifier`) |
# | Logistic Regression | L2-regularized linear classifier |
# | K-Nearest Neighbors | Distance-based non-linear classifier |
# | Support Vector Machine (RBF) | Radial kernel non-linear margin classifier |
# | Decision Tree | Single axis-aligned rule-based tree |
# | Random Forest | Bagged ensemble of decorrelated decision trees |
# | Gradient Boosting | Sequential residual-correcting boosted trees |

# %% colab={"base_uri": "https://localhost:8080/", "height": 482} executionInfo={"elapsed": 19537, "status": "ok", "timestamp": 1795672939148, "user": {"displayName": "Visal Pov", "userId": "03683547320682918581"}, "user_tz": -420} id="c7dc5f24" outputId="422f7d2d-e76d-41d6-e014-37cd5ad21ca7"
models = {
    "Baseline (Stratified 50/50)": DummyClassifier(strategy="stratified", random_state=RANDOM_STATE),
    "Logistic Regression":         LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
    "KNN":                         KNeighborsClassifier(n_neighbors=11),
    "SVM":                         SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE),
    "Decision Tree":               DecisionTreeClassifier(random_state=RANDOM_STATE),
    "Random Forest":               RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1),
    "Gradient Boosting":           GradientBoostingClassifier(random_state=RANDOM_STATE),
}

cv = BalancedStratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]
pretty  = {
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1",
    "roc_auc": "ROC-AUC",
}

num_rows, fmt_rows = [], []
for name, m in models.items():
    t0 = time.time()
    res = cross_validate(
        Pipeline([("pre", clone(preprocessor)), ("model", m)]),
        X_train, y_train, cv=cv, scoring=scoring,
        return_train_score=True, n_jobs=-1,
    )
    elapsed = round(time.time() - t0, 1)

    train_f1 = res["train_f1"].mean()
    cv_f1    = res["test_f1"].mean()

    num_row = {"Model": name}
    fmt_row = {"Model": name}
    for s in scoring:
        mean_val = res[f"test_{s}"].mean()
        std_val  = res[f"test_{s}"].std()
        num_row[pretty[s]]            = mean_val
        num_row[f"{pretty[s]} (std)"] = std_val
        fmt_row[pretty[s]]            = f"{mean_val:.4f} ± {std_val:.4f}"

    num_row["Train F1"]          = train_f1
    num_row["F1 Gap (Train-CV)"] = train_f1 - cv_f1
    num_row["Time (s)"]          = elapsed

    fmt_row["Train F1"]          = f"{train_f1:.4f}"
    fmt_row["F1 Gap (Train-CV)"] = f"{train_f1 - cv_f1:+.4f}"
    fmt_row["Time (s)"]          = elapsed

    num_rows.append(num_row)
    fmt_rows.append(fmt_row)

cv_results = pd.DataFrame(num_rows).set_index("Model").sort_values("F1", ascending=False).round(4)
cv_display = pd.DataFrame(fmt_rows).set_index("Model").loc[cv_results.index]
display(style_table(cv_display, caption="5-Fold Stratified Cross-Validation Benchmark (Mean ± Std)", precision=4))

# %% colab={"base_uri": "https://localhost:8080/", "height": 866} executionInfo={"elapsed": 773, "status": "ok", "timestamp": 1795672939922, "user": {"displayName": "Visal Pov", "userId": "03683547320682918581"}, "user_tz": -420} id="186b377f" outputId="3260dbbb-513f-4fa5-f363-fdf2b2491872"
plot_metrics  = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
metric_colors = [PALETTE_PRIMARY, PALETTE_TEAL, PALETTE_AMBER, PALETTE_APPROVED, PALETTE_ACCENT]

# Exclude majority baseline from z-scale so model differences remain legible
is_base     = cv_results.index.str.contains("baseline", case=False)
ml_cv       = cv_results.loc[~is_base].sort_values("F1", ascending=False)
base_row    = cv_results.loc[is_base].iloc[0] if is_base.any() else None
models_list = list(ml_cv.index)

z_min   = float(ml_cv[plot_metrics].min().min())
z_floor = max(0.0, np.floor((z_min - 0.01) * 100) / 100)

fig = plt.figure(figsize=(13.0, 7.4))
ax  = fig.add_subplot(111, projection="3d")
ax.set_box_aspect((max(1.55, len(models_list) * 0.27), 1.45, 0.90), zoom=0.86)

for mi, m_name in enumerate(models_list):
    is_winner = (mi == 0)
    for ki, met in enumerate(plot_metrics):
        val = float(ml_cv.loc[m_name, met])
        dz  = max(val - z_floor, 0.001)
        ax.bar3d(
            mi - 0.20, ki - 0.20, z_floor, 0.40, 0.40, dz,
            color=metric_colors[ki],
            alpha=0.96 if is_winner else 0.78,
            edgecolor="#0f172a" if is_winner else "white",
            linewidth=1.0 if is_winner else 0.45,
            shade=True,
        )

x_labels = [f"{m}\n(F1: {ml_cv.loc[m, 'F1']:.4f})" for m in models_list]
ax.set_xticks(range(len(models_list)))
ax.set_xticklabels(x_labels, rotation=18, ha="right", fontsize=8.8)
ax.set_yticks(range(len(plot_metrics)))
ax.set_yticklabels(plot_metrics, fontsize=9.2)
ax.tick_params(axis="x", pad=6)
ax.tick_params(axis="z", pad=5)

ax.set_zlim(z_floor, 1.002)
ax.zaxis.set_major_formatter(plt.FormatStrFormatter("%.3f" if (1.0 - z_floor) <= 0.08 else "%.2f"))
ax.set_zlabel("CV Score", labelpad=10, fontweight="bold")
style_3d_axis(ax, elev=26, azim=-50)

fig.suptitle("5-Fold Cross-Validation Performance by Model and Metric",
             y=0.96, fontsize=13.5, fontweight="bold")
if base_row is not None:
    fig.text(
        0.5, 0.915,
        f"Stratified 50/50 baseline excluded from z-scale "
        f"(F1: {base_row['F1']:.4f}, Accuracy: {base_row['Accuracy']:.4f}, ROC-AUC: {base_row['ROC-AUC']:.4f})",
        ha="center", fontsize=9.2, color="#475569", style="italic",
    )

legend_handles = [Patch(facecolor=c, edgecolor="white", label=m) for m, c in zip(plot_metrics, metric_colors)]
leg = fig.legend(
    handles=legend_handles, loc="lower center", bbox_to_anchor=(0.5, 0.02),
    ncol=len(plot_metrics), frameon=True, title="Metrics (Top Model Outlined)",
)
fig.subplots_adjust(top=0.89, bottom=0.16)

plt.savefig(
    IMAGE_DIR / "09_model_comparison_3d.png", dpi=150,
    bbox_inches="tight", bbox_extra_artists=[ax.zaxis.label, leg], pad_inches=0.25,
)
plt.show()

# %% [markdown] id="ff7828f3"
# **Benchmark Findings & Insights:**
# - **Substantial Lift Over Baseline:** The naive stratified 50/50 anchor predicts randomly with equal class probabilities, achieving `Accuracy = 0.4922`, `Recall = 0.4908`, `F1 = 0.5461`, and random-chance ranking (`ROC-AUC = 0.4927`). All six trained models surpass it decisively by `+0.368` to `+0.431` F1.
# - **Clear Separation Between Tree-Based and Smooth Classifiers:** The three tree-based families occupy the top tier with tight fold stability: **`Decision Tree` (`F1 = 0.9772 ± 0.0045`, `ROC-AUC = 0.9724 ± 0.0051`)**, **`Gradient Boosting` (`F1 = 0.9764 ± 0.0062`, `ROC-AUC = 0.9972 ± 0.0011`)**, and **`Random Forest` (`F1 = 0.9761 ± 0.0052`, `ROC-AUC = 0.9969 ± 0.0016`)**. Smooth/distance learners trail by `3.5` to `6.3` percentage points (`SVM`: `0.9409`, `Logistic Regression`: `0.9333`, `KNN`: `0.9144`). This performance gap directly mirrors our EDA finding: retail credit policy follows sharp axis-aligned thresholds (`cibil_score ≈ 550`, `loan_term <= 4`) and ratio interactions that decision splits capture far more accurately than linear hyperplanes or Euclidean neighborhoods.
# - **Bias-Variance Diagnosis:** `Logistic Regression` exhibits a slightly negative gap (`-0.0088`) because the validation fold's higher 62.2% positive prevalence yields higher positive-class precision than the 50/50 training fold while the linear model underfits the step boundary (high bias). Conversely, unpruned `Decision Tree` (`Train F1 = 1.0000`, gap `+0.0228`), `Random Forest` (`Train F1 = 1.0000`, gap `+0.0239`), and `Gradient Boosting` (`Train F1 = 0.9958`, gap `+0.0194`) leave clear headroom for hyperparameter tuning.
#
# ---
#
# ## 6. Hyperparameter Tuning & Stacking
#
# ### 6.1 Shortlist Top 3 Models & Hyperparameter Tuning (`GridSearchCV`)
# We shortlist the top three non-baseline classifiers by cross-validated **F1** (`Decision Tree`, `Gradient Boosting`, and `Random Forest`) and optimize their structural and regularization hyperparameters via exhaustive 5-fold **`GridSearchCV`** over `BalancedStratifiedKFold` targeting F1, then refit each winning estimator strictly on `X_train_bal, y_train_bal` (50/50).

# %% colab={"base_uri": "https://localhost:8080/", "height": 292} executionInfo={"elapsed": 10, "status": "ok", "timestamp": 1795672939934, "user": {"displayName": "Visal Pov", "userId": "03683547320682918581"}, "user_tz": -420} id="271d6918" outputId="efd80154-28b8-4875-bb42-8e9d238b9caa"
top3 = [m for m in cv_results.index if "baseline" not in m.lower()][:3]
print("Top 3 models shortlisted by CV F1:", top3)
display(style_table(
    cv_display.loc[top3, ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "Train F1"]],
    caption="Shortlisted Top 3 Models for Hyperparameter Tuning",
))

# %% colab={"background_save": true} id="a351d405"
grids = {
    "Logistic Regression": {
        "model__C": [0.1, 1, 10],
    },
    "KNN": {
        "model__n_neighbors": [5, 11, 21],
        "model__weights": ["uniform", "distance"],
    },
    "SVM": {
        "model__C": [1, 10],
        "model__gamma": ["scale", 0.1],
    },
    "Decision Tree": {
        "model__max_depth": [None, 6, 10, 14],
        "model__min_samples_leaf": [1, 3, 5],
    },
    "Random Forest": {
        "model__n_estimators": [100, 200, 300],
        "model__max_depth": [None, 6, 10],
        "model__min_samples_leaf": [1, 3],
    },
    "Gradient Boosting": {
        "model__n_estimators": [100, 200],
        "model__learning_rate": [0.05, 0.1],
        "model__max_depth": [2, 3, 4],
    },
}

tuned, tuned_estimators, tune_rows = {}, {}, []
for name in top3:
    base_pipe = Pipeline([("pre", clone(preprocessor)), ("model", clone(models[name]))])
    gs = GridSearchCV(
        base_pipe, grids[name], cv=cv, scoring="f1", refit=False, n_jobs=-1,
    )
    gs.fit(X_train, y_train)
    tuned[name] = gs

    # Refit strictly on the 50/50 undersampled training set (never on imbalanced X_train)
    best_pipe = clone(base_pipe).set_params(**gs.best_params_)
    best_pipe.fit(X_train_bal, y_train_bal)
    tuned_estimators[name] = best_pipe

    before_f1 = cv_results.loc[name, "F1"]
    after_f1  = round(gs.best_score_, 4)
    tune_rows.append({
        "Model": name,
        "CV F1 before": before_f1,
        "CV F1 after tuning": after_f1,
        "Delta F1": round(after_f1 - before_f1, 4),
        "Best parameters": {k.replace("model__", ""): v for k, v in gs.best_params_.items()},
    })

tune_table = pd.DataFrame(tune_rows).set_index("Model")
pd.set_option("display.max_colwidth", 120)
best_single_name = max(tuned, key=lambda n: tuned[n].best_score_)
print("Best individual model after tuning:", best_single_name)
display(style_table(
    tune_table,
    caption="GridSearchCV Hyperparameter Tuning Summary (5-Fold CV F1)",
    precision=4,
    gradient_cols=["CV F1 after tuning"],
    cmap="Greens",
))

# %% [markdown] id="9e8836c3"
# **Hyperparameter Tuning Findings:**
# - **`Gradient Boosting` (`0.9764` → `0.9815`, `+0.0051`):** Halving `learning_rate` to `0.05`, doubling trees (`n_estimators = 200`), and increasing `max_depth` from `3` to `4` allowed finer sequential interaction modeling (such as `cibil_score` × `loan_term` × `loan_amount / income_annum`), making it the top individual CV model.
# - **`Decision Tree` (`0.9772` → `0.9809`, `+0.0037`):** Enforcing `min_samples_leaf = 5` (`max_depth = None`) pruned noisy single-sample leaves, cutting its overfitting gap by more than half (`+0.0228` down to `+0.0091`) while lifting CV F1 by `0.37` percentage points.
# - **`Random Forest` (`0.9761` → `0.9763`, `+0.0002`):** Achieved its best CV F1 with a leaner `n_estimators = 100` (`max_depth = None`, `min_samples_leaf = 1`), trimming model size while keeping strong ranking power (`ROC-AUC = 0.9970`).
#
# ### 6.2 Stacking Meta-Classifier & Meta-Learner Weights
#
# **Stacked generalization (stacking)** combines complementary learners through a two-level architecture rather than committing to one model family:
#
# 1. **Level-0 (Base Learners):** The three tuned tree models from Section 6.1 (`Decision Tree`, `Gradient Boosting`, and `Random Forest`).
# 2. **Out-of-Fold (OOF) Probability Generation:** Each base learner is fitted across 5 stratified folds of the 50/50 balanced training set (`X_train_bal`, `2,580` rows) to produce unseen validation probabilities $p_m(x_i) = P_m(y_i = 1 \mid x_i)$. Using OOF predictions prevents the meta-learner from over-weighting base models that memorize training data.
# 3. **Level-1 (Meta-Learner):** A regularized `LogisticRegression` learns combination weights $w_1, w_2, w_3$ and intercept $b$ over the three base probabilities:
#
# $$P_{\text{meta}}(\text{Approved} \mid \mathbf{p}) = \sigma\!\left(w_1 p_{\text{DT}} + w_2 p_{\text{GB}} + w_3 p_{\text{RF}} + b\right), \qquad \sigma(u) = \frac{1}{1 + e^{-u}}$$
#
# 4. **Single Deployable Artifact:** Wrapping `preprocessor` and `StackingClassifier` inside one pure scikit-learn `Pipeline` guarantees identical transformations during training, cross-validation, and EC2 API serving.

# %% colab={"background_save": true} id="32d427af"
slug = lambda n: n.lower().replace(" ", "_")
base_models = [(slug(n), clone(tuned_estimators[n].named_steps["model"])) for n in top3]

stack_clf = StackingClassifier(
    estimators=base_models,
    final_estimator=LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
    stack_method="predict_proba",
    cv=StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE),
    n_jobs=-1,
)
stack_model = Pipeline([("pre", clone(preprocessor)), ("model", stack_clf)])
stack_model.fit(X_train_bal, y_train_bal)

meta = stack_model.named_steps["model"].final_estimator_
weights = pd.Series(
    meta.coef_[0], index=[n for n, _ in base_models], name="meta-learner weight",
).round(3)
print("Base models  :", [n for n, _ in base_models])
print("Meta-learner :", type(meta).__name__)
print("\nLearned meta-learner weights:")
print(weights.to_string())
print("intercept:", round(float(meta.intercept_[0]), 3))

# %% id="f6a10001"
# Figure 10: Two-Stage Tuning & Stacking Architecture Process (Level-0 CV Lift -> Level-1 Meta Weights)
fig, ax = plt.subplots(1, 2, figsize=(13.6, 4.9), gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.32})

# Left Panel: Level-0 GridSearchCV Before vs. After CV F1
y_idx = np.arange(len(top3))
bar_h = 0.34
f1_before = [float(tune_table.loc[m, "CV F1 before"]) for m in top3]
f1_after  = [float(tune_table.loc[m, "CV F1 after tuning"]) for m in top3]
f1_deltas = [float(tune_table.loc[m, "Delta F1"]) for m in top3]

ax[0].barh(y_idx + bar_h / 2, f1_before, height=bar_h, color="#94a3b8", edgecolor="white", linewidth=1.0, label="Default (5-Fold CV F1)")
ax[0].barh(y_idx - bar_h / 2, f1_after, height=bar_h, color=PALETTE_PRIMARY, edgecolor="white", linewidth=1.0, label="Tuned via GridSearchCV")

x_lo = max(0.95, np.floor((min(f1_before) - 0.006) * 200) / 200)
x_hi = min(1.00, max(f1_after) + 0.011)
for yi, b_val, a_val, d_val in zip(y_idx, f1_before, f1_after, f1_deltas):
    ax[0].text(b_val + 0.0005, yi + bar_h / 2, f"{b_val:.4f}", va="center", ha="left", fontsize=8.4, color="#475569")
    ax[0].text(
        a_val + 0.0005, yi - bar_h / 2, f"{a_val:.4f} ({d_val:+.4f})",
        va="center", ha="left", fontsize=8.6, fontweight="bold",
        color=PALETTE_APPROVED if d_val > 0 else PALETTE_SLATE,
    )

ax[0].set_yticks(y_idx)
ax[0].set_yticklabels(top3, fontsize=9.5, fontweight="semibold")
ax[0].invert_yaxis()
ax[0].set_xlim(x_lo, x_hi)
ax[0].set_xlabel("5-Fold BalancedStratifiedKFold CV F1")
ax[0].set_title("Stage 1 (Level-0): GridSearchCV Tuning Lift", pad=10)
ax[0].legend(loc="lower right", frameon=True, fontsize=8.5)

# Right Panel: Level-1 LogisticRegression Meta-Learner Weights
w_sorted = weights.sort_values(ascending=True)
w_labels = [n.replace("_", " ").title() for n in w_sorted.index]
w_colors = [PALETTE_TEAL, PALETTE_ACCENT, PALETTE_APPROVED][:len(w_sorted)]
bars_w = ax[1].barh(w_labels, w_sorted.values, height=0.50, color=w_colors, edgecolor="#1e293b", linewidth=0.6)
for idx_w, val_w in enumerate(w_sorted.values):
    ax[1].text(val_w + 0.10, idx_w, f"{val_w:+.3f}", va="center", ha="left", fontsize=9.5, fontweight="bold", color="#0f172a")

intercept_val = float(meta.intercept_[0])
p_mid = 1.0 / (1.0 + np.exp(-(float(w_sorted.sum()) * 0.5 + intercept_val)))
ax[1].text(
    0.97, 0.10,
    f"Meta-Learner: LogisticRegression\n"
    f"Fitted on 5-fold OOF probs (50/50)\n"
    f"Intercept b = {intercept_val:+.3f}\n"
    f"P(Approved | base=0.50) = {p_mid:.3f}",
    transform=ax[1].transAxes, ha="right", va="bottom", fontsize=8.3,
    bbox=dict(boxstyle="round,pad=0.45", facecolor="#f8fafc", edgecolor="#cbd5e1", linewidth=1.0),
)
ax[1].set_xlim(0, float(w_sorted.max()) * 1.28)
ax[1].set_xlabel("Learned Logistic Meta-Learner Coefficient (w)")
ax[1].set_title("Stage 2 (Level-1): Stacking Meta-Learner Weights", pad=10)

fig.suptitle("Two-Stage Modeling Process: Base Tuning → OOF Stacking Combination", y=1.02, fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(IMAGE_DIR / "10_tuning_and_stacking_process.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown] id="73a75355"
# **Meta-Learner Weight Interpretation:** Trained on 50/50 out-of-fold probabilities, the meta-learner assigns its largest weight to `random_forest = 4.699`, followed by `gradient_boosting = 3.091` and the single pruned tree (`decision_tree = 2.044`), anchored by an intercept of `-4.763`. When all three base models output $p = 0.50$, the linear score is $(2.044 + 3.091 + 4.699) \times 0.50 - 4.763 = +0.154$ ($\sigma(+0.154) \approx 0.538$), keeping the ensemble decision boundary centered close to `0.50` while leveraging Random Forest's strong probability calibration.
#
# ### 6.3 Inference Walkthrough: Base Probabilities to Final Decision

# %% colab={"background_save": true} id="b513761d"
Xs = X_test.iloc[:5]
Z  = stack_model.named_steps["pre"].transform(Xs)
base_probs = np.column_stack(
    [est.predict_proba(Z)[:, 1] for est in stack_model.named_steps["model"].estimators_]
)
walk = pd.DataFrame(
    base_probs, columns=[f"P(approved) {n}" for n, _ in base_models], index=Xs.index,
).round(3)
walk["meta-learner P(approved)"] = meta.predict_proba(base_probs)[:, 1].round(3)
walk["final prediction"] = np.where(walk["meta-learner P(approved)"] >= 0.5, "Approved", "Rejected")
walk["actual"]           = y_test.iloc[:5].map({1: "Approved", 0: "Rejected"}).values
assert (stack_model.predict(Xs) == (walk["final prediction"] == "Approved").astype(int)).all()
display(style_table(
    walk,
    caption="Stacking Inference Walkthrough (First 5 Held-Out Applications)",
    precision=3,
    gradient_cols=["meta-learner P(approved)"],
    cmap="RdYlGn",
))

# %% [markdown] id="c11cb94f"
# **Walkthrough Insight:** On clear applications (`3176`, `477`, `4023`, `134`), all three base models agree decisively and the meta-learner outputs sharp probabilities (`0.009–0.010` for rejections; `0.992–0.994` for approvals). Application `2856` previews an instructive false positive examined in Section 7.2: despite strong agreement across all three learners (`1.000`, `0.996`, `0.950` → `0.992`) driven by a high `cibil_score` of `674`, the ground-truth outcome was `Rejected` alongside a high loan-to-income ratio (`3.78`).
#
# ### 6.4 Tuned Individual Models vs. Stacking Meta-Classifier

# %% colab={"background_save": true} id="411fac43"
compare_models = {f"{n} (tuned)": tuned_estimators[n] for n in top3}
compare_models["Meta-Classifier (Stacking)"] = stack_model

cv_rows, cv_fmt_rows, test_rows = {}, {}, {}
for name, pipe in compare_models.items():
    r = cross_validate(
        clone(pipe), X_train, y_train, cv=cv, scoring=scoring,
        return_train_score=True, n_jobs=-1,
    )
    cv_rows[name] = {
        **{"CV " + pretty[k]: r[f"test_{k}"].mean() for k in scoring},
        "Train F1": r["train_f1"].mean(),
    }
    cv_fmt_rows[name] = {
        **{"CV " + pretty[k]: f"{r[f'test_{k}'].mean():.4f} ± {r[f'test_{k}'].std():.4f}" for k in scoring},
        "Train F1": f"{r['train_f1'].mean():.4f}",
    }

    p  = pipe.predict(X_test)
    pr = pipe.predict_proba(X_test)[:, 1]
    test_rows[name] = {
        "Accuracy":  accuracy_score(y_test, p),
        "Precision": precision_score(y_test, p),
        "Recall":    recall_score(y_test, p),
        "F1":        f1_score(y_test, p),
        "ROC-AUC":   roc_auc_score(y_test, pr),
        "PR-AUC":    average_precision_score(y_test, pr),
    }

cv_compare     = pd.DataFrame(cv_rows).T.round(4)
cv_compare_fmt = pd.DataFrame(cv_fmt_rows).T.loc[cv_compare.sort_values("CV F1", ascending=False).index]
test_compare   = pd.DataFrame(test_rows).T.round(4)

print("5-fold cross-validation on training set (model selection basis):")
display(style_table(cv_compare_fmt, caption="Tuned Models vs. Stacking Meta-Classifier: 5-Fold CV"))

# %% colab={"background_save": true} id="53d38543"
print("Held-out test set verification (evaluated once after fitting):")
best_single_f1 = test_compare.drop(index="Meta-Classifier (Stacking)")["F1"].max()
stack_f1       = test_compare.loc["Meta-Classifier (Stacking)", "F1"]
print(f"Best single tuned model test F1 : {best_single_f1:.4f}")
print(f"Meta-classifier test F1         : {stack_f1:.4f}   (difference {stack_f1 - best_single_f1:+.4f})")
display(style_table(
    test_compare.sort_values("F1", ascending=False),
    caption="Tuned Models vs. Stacking Meta-Classifier: Held-Out Test Set",
    precision=4,
    gradient_cols=["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"],
    cmap="Greens",
))

# %% colab={"background_save": true} id="ciL6y4MKrfO1"
meta_metrics = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"]
meta_colors  = [PALETTE_PRIMARY, PALETTE_TEAL, PALETTE_AMBER, PALETTE_APPROVED, PALETTE_ACCENT, "#ec4899"]
meta_models  = list(test_compare.sort_values("F1", ascending=False).index)

# Compute z-axis lower bound in 0.005 increments
z_min        = float(test_compare[meta_metrics].min().min())
z_floor_meta = np.floor((z_min - 0.005) * 200) / 200

fig = plt.figure(figsize=(12.5, 7.2))
ax = fig.add_subplot(111, projection="3d")
ax.set_box_aspect((1.35, 1.65, 0.85))

for mi, m_name in enumerate(meta_models):
    is_winner = (mi == 0)
    for ki, met in enumerate(meta_metrics):
        val = float(test_compare.loc[m_name, met])
        dz  = max(val - z_floor_meta, 0.001)
        ax.bar3d(
            mi - 0.19, ki - 0.19, z_floor_meta, 0.38, 0.38, dz,
            color=meta_colors[ki],
            alpha=0.95 if is_winner else 0.72,
            edgecolor="#0f172a" if is_winner else "white",
            linewidth=0.9 if is_winner else 0.4,
            shade=True,
        )

x_labels = [f"{m}\n(F1: {test_compare.loc[m, 'F1']:.4f})" for m in meta_models]
ax.set_xticks(range(len(meta_models)))
ax.set_xticklabels(x_labels, rotation=14, ha="right", fontsize=8.5)
ax.set_yticks(range(len(meta_metrics)))
ax.set_yticklabels(meta_metrics, fontsize=9)
ax.tick_params(axis="x", pad=6)
ax.tick_params(axis="z", pad=4)
ax.set_zlim(z_floor_meta, 1.002)
ax.set_zlabel("Test Score", labelpad=10)
ax.set_title("Held-Out Test Performance: Tuned Models vs. Stacking Ensemble", pad=16, fontweight="bold")
style_3d_axis(ax, elev=28, azim=-52)

legend_handles = [Patch(facecolor=c, edgecolor="white", label=m) for m, c in zip(meta_metrics, meta_colors)]
fig.legend(
    handles=legend_handles, loc="lower center", bbox_to_anchor=(0.5, 0.02),
    ncol=len(meta_metrics), frameon=True, title="Metrics (Top Model Outlined)",
)
fig.subplots_adjust(top=0.90, bottom=0.14)
plt.savefig(IMAGE_DIR / "11_meta_comparison_3d.png", dpi=150, bbox_inches="tight", pad_inches=0.2)
plt.show()

# %% colab={"background_save": true} id="VDOI7-vNrqm-"
df_plot   = test_compare.loc[meta_models, meta_metrics].astype(float)
col_min   = df_plot.min(axis=0)
col_ptp   = (df_plot.max(axis=0) - col_min).replace(0, 1.0)
norm_vals = (df_plot - col_min) / col_ptp

fig, ax = plt.subplots(figsize=(10.5, 4.4))
im = ax.imshow(norm_vals.values, cmap="YlGnBu", aspect="auto", vmin=-0.15, vmax=1.15)

for i, m_name in enumerate(meta_models):
    for j, met in enumerate(meta_metrics):
        val     = df_plot.iloc[i, j]
        is_best = np.isclose(val, df_plot[met].max(), atol=1e-6)
        color   = "white" if norm_vals.iloc[i, j] > 0.62 else "#0f172a"
        label   = f"{val:.4f}*" if is_best else f"{val:.4f}"
        ax.text(j, i, label, ha="center", va="center", color=color,
                fontsize=10, fontweight="bold" if is_best else "normal")

ax.add_patch(plt.Rectangle((-0.5, -0.5), len(meta_metrics), 1,
                           fill=False, edgecolor="#0f172a", linewidth=2.2, clip_on=False))

ax.set_xticks(range(len(meta_metrics)))
ax.set_xticklabels(meta_metrics, fontsize=10, fontweight="bold")
ax.xaxis.tick_top()
ax.set_yticks(range(len(meta_models)))
ax.set_yticklabels(meta_models, fontsize=10)
ax.set_xticks(np.arange(-0.5, len(meta_metrics), 1), minor=True)
ax.set_yticks(np.arange(-0.5, len(meta_models), 1), minor=True)
ax.grid(False, which="major")
ax.grid(which="minor", color="white", linestyle="-", linewidth=2.5)
ax.tick_params(which="minor", length=0)
for spine in ax.spines.values():
    spine.set_visible(False)

cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02, aspect=25)
cbar.set_label("Relative score per metric\n(0 = worst, 1 = best)", fontsize=9)
cbar.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
cbar.set_ticklabels(["0.00 (worst)", "0.25", "0.50", "0.75", "1.00 (best)"])
cbar.ax.tick_params(labelsize=8)
cbar.outline.set_visible(False)

ax.set_title("Held-Out Test Comparison by Metric (Bold* = Column Best)",
             pad=28, fontsize=11.5, fontweight="bold")
plt.tight_layout()
plt.savefig(IMAGE_DIR / "12_meta_comparison_2d.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown] id="c1a5b201"
# ### 6.5 Impact of Class Balancing: 62/37 Imbalanced vs. 50/50 Balanced
#
# To quantify the exact trade-off of training on 50/50 randomly undersampled data instead of the raw 62.2% / 37.8% split, we fit an identical reference stacking pipeline on the original imbalanced `X_train` (`3,415` rows) and evaluate both models side-by-side on the **same untouched 854-row held-out test set**.

# %% id="c1a5b202"
imbalanced_stack_model = clone(stack_model)
imbalanced_stack_model.fit(X_train, y_train)

balance_rows = []
for label, mdl, n_tr, split_desc in [
    ("62/37 Imbalanced (Baseline)", imbalanced_stack_model, len(y_train), "62.2% / 37.8%"),
    ("50/50 Balanced (Undersampled)", stack_model, len(y_train_bal), "50.0% / 50.0%"),
]:
    pred_i = mdl.predict(X_test)
    prob_i = mdl.predict_proba(X_test)[:, 1]
    tn_i, fp_i, fn_i, tp_i = confusion_matrix(y_test, pred_i).ravel()
    balance_rows.append({
        "Training Regime": label,
        "Train Rows": n_tr,
        "Train Split": split_desc,
        "Accuracy": accuracy_score(y_test, pred_i),
        "Precision": precision_score(y_test, pred_i),
        "Recall": recall_score(y_test, pred_i),
        "F1": f1_score(y_test, pred_i),
        "ROC-AUC": roc_auc_score(y_test, prob_i),
        "PR-AUC": average_precision_score(y_test, prob_i),
        "FP": int(fp_i),
        "FN": int(fn_i),
        "FPR": fp_i / (fp_i + tn_i),
        "FNR": fn_i / (fn_i + tp_i),
    })

balancing_comparison = pd.DataFrame(balance_rows).set_index("Training Regime")
delta_metrics = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC", "FP", "FN", "FPR", "FNR"]
delta_row = {
    "Train Rows": int(balancing_comparison.iloc[1]["Train Rows"] - balancing_comparison.iloc[0]["Train Rows"]),
    "Train Split": "-",
    **{
        m: (
            int(balancing_comparison.iloc[1][m] - balancing_comparison.iloc[0][m])
            if m in ("FP", "FN")
            else float(balancing_comparison.iloc[1][m] - balancing_comparison.iloc[0][m])
        )
        for m in delta_metrics
    },
}
balancing_comparison_display = pd.concat([
    balancing_comparison,
    pd.DataFrame([delta_row], index=["Delta (50/50 - 62/37)"]),
])
display(style_table(
    balancing_comparison_display,
    caption="Before vs. After Class Balancing on Identical Held-Out Test Set (n=854)",
    precision=4,
))

# %% id="f6b13001"
# Figure 13: 3D Metric Comparison — 62/37 Imbalanced vs. 50/50 Balanced (echoing Figures 09 & 11)
bal_metrics = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"]
bal_colors  = [PALETTE_PRIMARY, PALETTE_TEAL, PALETTE_AMBER, PALETTE_APPROVED, PALETTE_ACCENT, "#ec4899"]
bal_regimes = list(balancing_comparison.index)

z_min_bal   = float(balancing_comparison[bal_metrics].min().min())
z_floor_bal = np.floor((z_min_bal - 0.006) * 200) / 200

fig = plt.figure(figsize=(11.8, 6.8))
ax = fig.add_subplot(111, projection="3d")
ax.set_box_aspect((1.05, 1.75, 0.85))

for ri, reg in enumerate(bal_regimes):
    is_balanced = (ri == 1)
    for ki, met in enumerate(bal_metrics):
        val = float(balancing_comparison.loc[reg, met])
        dz  = max(val - z_floor_bal, 0.001)
        ax.bar3d(
            ri - 0.18, ki - 0.20, z_floor_bal, 0.36, 0.40, dz,
            color=bal_colors[ki],
            alpha=0.95 if is_balanced else 0.68,
            edgecolor="#0f172a" if is_balanced else "white",
            linewidth=1.0 if is_balanced else 0.45,
            shade=True,
        )

x_bal_labels = [
    f"{reg.split(' (')[0]}\n(n={int(balancing_comparison.loc[reg, 'Train Rows']):,})"
    for reg in bal_regimes
]
ax.set_xticks(range(len(bal_regimes)))
ax.set_xticklabels(x_bal_labels, rotation=16, ha="right", fontsize=9.0, fontweight="semibold")
ax.set_yticks(range(len(bal_metrics)))
ax.set_yticklabels(bal_metrics, fontsize=9.2)
ax.tick_params(axis="x", pad=8)
ax.tick_params(axis="y", pad=4)
ax.tick_params(axis="z", pad=5)
ax.set_zlim(z_floor_bal, 1.002)
ax.zaxis.set_major_formatter(plt.FormatStrFormatter("%.3f"))
ax.set_zlabel("Held-Out Test Score", labelpad=10, fontweight="bold")
ax.set_title("Impact of 50/50 Undersampling Across Test Metrics (Identical n=854 Test Set)", pad=16, fontweight="bold")
style_3d_axis(ax, elev=26, azim=-48)

legend_handles = [Patch(facecolor=c, edgecolor="white", label=m) for m, c in zip(bal_metrics, bal_colors)]
fig.legend(
    handles=legend_handles, loc="lower center", bbox_to_anchor=(0.5, 0.02),
    ncol=len(bal_metrics), frameon=True, title="Metrics (50/50 Balanced Model Outlined)",
)
fig.subplots_adjust(top=0.90, bottom=0.14)
plt.savefig(IMAGE_DIR / "13_balancing_comparison_3d.png", dpi=150, bbox_inches="tight", pad_inches=0.2)
plt.show()

# %% id="f6b14001"
# Figure 14: 2D Error Count & Rate Trade-Off (62/37 Imbalanced vs. 50/50 Balanced)
imb_row = balancing_comparison.iloc[0]
bal_row = balancing_comparison.iloc[1]

fig, ax = plt.subplots(1, 2, figsize=(12.4, 4.7))
x_err = np.arange(2)
bw = 0.34

# Left panel: False Positives vs. False Negatives (Counts)
imb_cnt = [int(imb_row["FP"]), int(imb_row["FN"])]
bal_cnt = [int(bal_row["FP"]), int(bal_row["FN"])]
ax[0].bar(x_err - bw / 2, imb_cnt, width=bw, color="#94a3b8", edgecolor="white", linewidth=1.2, label="62/37 Imbalanced (3,415 train)")
ax[0].bar(x_err + bw / 2, bal_cnt, width=bw, color=PALETTE_PRIMARY, edgecolor="white", linewidth=1.2, label="50/50 Balanced (2,580 train)")

for xi, (ic, bc) in enumerate(zip(imb_cnt, bal_cnt)):
    ax[0].text(xi - bw / 2, ic + 0.22, f"{ic}", ha="center", va="bottom", fontsize=9.5, fontweight="semibold", color="#475569")
    delta_c = bc - ic
    d_col = PALETTE_APPROVED if (xi == 0 and delta_c < 0) else PALETTE_AMBER
    ax[0].text(xi + bw / 2, bc + 0.22, f"{bc} ({delta_c:+d})", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=d_col)

ax[0].set_xticks(x_err)
ax[0].set_xticklabels(["False Positives (FP)\nDefault Risk", "False Negatives (FN)\nLost Qualified Loans"], fontsize=9.2)
ax[0].set_ylim(0, max(max(imb_cnt), max(bal_cnt)) + 2.6)
ax[0].set_ylabel("Misclassified Applications (out of 854)")
ax[0].set_title("Test Error Counts: FP vs. FN Trade-Off", pad=10)
ax[0].legend(loc="upper left", frameon=True, fontsize=8.5)

# Right panel: Error Rates (FPR vs. FNR %) showing symmetry improvement
imb_rate = [float(imb_row["FPR"]) * 100, float(imb_row["FNR"]) * 100]
bal_rate = [float(bal_row["FPR"]) * 100, float(bal_row["FNR"]) * 100]
ax[1].bar(x_err - bw / 2, imb_rate, width=bw, color="#94a3b8", edgecolor="white", linewidth=1.2, label="62/37 Imbalanced")
ax[1].bar(x_err + bw / 2, bal_rate, width=bw, color=PALETTE_PRIMARY, edgecolor="white", linewidth=1.2, label="50/50 Balanced")

for xi, (ir, br) in enumerate(zip(imb_rate, bal_rate)):
    ax[1].text(xi - bw / 2, ir + 0.08, f"{ir:.2f}%", ha="center", va="bottom", fontsize=9.2, fontweight="semibold", color="#475569")
    ax[1].text(xi + bw / 2, br + 0.08, f"{br:.2f}%", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#0f172a")

gap_imb = abs(imb_rate[0] - imb_rate[1])
gap_bal = abs(bal_rate[0] - bal_rate[1])
ax[1].text(
    0.97, 0.94,
    f"|FPR - FNR| asymmetry:\n"
    f"  62/37: {gap_imb:.2f} pp\n"
    f"  50/50: {gap_bal:.2f} pp\n"
    f"Precision: {imb_row['Precision']:.4f} -> {bal_row['Precision']:.4f}",
    transform=ax[1].transAxes, ha="right", va="top", fontsize=8.5,
    bbox=dict(boxstyle="round,pad=0.45", facecolor="#f8fafc", edgecolor="#cbd5e1", linewidth=1.0),
)
ax[1].set_xticks(x_err)
ax[1].set_xticklabels(["False Positive Rate (FPR)\nFP / Actual Rejected", "False Negative Rate (FNR)\nFN / Actual Approved"], fontsize=9.2)
ax[1].set_ylim(0, max(max(imb_rate), max(bal_rate)) + 1.05)
ax[1].set_ylabel("Error Rate (%)")
ax[1].set_title("Class Error Rates: Symmetric FPR / FNR Balance", pad=10)
ax[1].legend(loc="upper left", frameon=True, fontsize=8.5)

fig.suptitle("62/37 Imbalanced vs. 50/50 Balanced Error Trade-Off (Held-Out Test Set, n=854)", y=1.02, fontsize=12.8, fontweight="bold")
plt.tight_layout()
plt.savefig(IMAGE_DIR / "14_balancing_errors_2d.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown] id="2a0728ba"
# **Model Selection & Class-Balancing Findings:**
# - **Cross-Validation Winner:** Under leak-free 5-fold `BalancedStratifiedKFold` CV (50/50 train folds, 62.2/37.8 validation folds), `Meta-Classifier (Stacking)` places **#1 overall** (`CV Accuracy = 0.9789 ± 0.0042`, `CV F1 = 0.9829 ± 0.0035`, `CV ROC-AUC = 0.9975 ± 0.0013`) with the lowest F1 fold variance of any model, surpassing `Gradient Boosting (tuned)` (`0.9815 ± 0.0049`), `Decision Tree (tuned)` (`0.9809 ± 0.0040`), and `Random Forest (tuned)` (`0.9763 ± 0.0051`).
# - **Held-Out Generalization:** On the untouched 854-row test set, `Meta-Classifier (Stacking)` achieves the **best probability ranking across all models** (`ROC-AUC = 0.9987`, `PR-AUC = 0.9992`), alongside `Accuracy = 0.9813`, `Precision = 0.9868`, `Recall = 0.9831`, and `F1 = 0.9849` (within `0.0009` — a single applicant out of 854 — of `Gradient Boosting (tuned)` at `0.9858`).
# - **62/37 vs. 50/50 Trade-Off:** Comparing identical stacking architectures on the same 854-row test set shows the expected prior shift from 50/50 undersampling (`2,580` vs. `3,415` training rows): **Precision increases (`0.9851` → `0.9868`, `+0.0017`)** and **False Positives drop (`8` → `7`, `FPR` `2.48%` → `2.17%`)**, while Recall moves from `0.9944` to `0.9831` (`FN` `3` → `9`, `FNR` `0.56%` → `1.69%`). Ranking power remains virtually unchanged (`ROC-AUC` `0.9988` → `0.9987`, `PR-AUC` `0.9993` → `0.9992`), confirming that balanced training removes majority-class approval skew without degrading discrimination.
# - **Adoption Decision:** Because the balanced stacking ensemble wins 5-fold CV, delivers top held-out ROC-AUC and PR-AUC, lowers false-positive credit risk, and blends boosted, bagged, and pruned trees inside one pure scikit-learn `Pipeline`, we adopt it as our production `v1.1.0` classifier.
#
# ---
#
# ## 7. Test Evaluation & Error Analysis
#
# ### 7.1 Comprehensive Evaluation: Confusion Matrix, ROC & Precision-Recall Curves
#
# Using the four confusion-matrix outcomes (**TP**: correctly approved, **TN**: correctly rejected, **FP**: risky applicant wrongly approved, **FN**: qualified applicant wrongly rejected), we evaluate the final stacking model across complementary threshold-dependent and threshold-free metrics:
#
# $$\text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}}, \qquad \text{Recall (TPR)} = \frac{\text{TP}}{\text{TP} + \text{FN}}, \qquad F_1 = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$
#
# $$\text{FPR} = \frac{\text{FP}}{\text{FP} + \text{TN}}, \qquad \text{FNR} = \frac{\text{FN}}{\text{FN} + \text{TP}}$$
#
# - **ROC-AUC** integrates $\text{TPR}$ against $\text{FPR}$ across every decision threshold (`0.50` = random ranking, `1.00` = perfect separation).
# - **PR-AUC (Average Precision)** integrates $\text{Precision}$ against $\text{Recall}$, providing a stricter check on positive-class (`Approved`) trustworthiness under class imbalance (no-skill baseline = positive prevalence, `0.62`).

# %% colab={"background_save": true} id="7db2f741"
final_model = stack_model
final_name  = "Meta-Classifier (Stacking: " + " + ".join(top3) + " -> LogReg)"
y_pred = final_model.predict(X_test)
y_prob = final_model.predict_proba(X_test)[:, 1]

metrics = {
    "model":             final_name,
    "training_strategy": "random_undersampling_50_50",
    "accuracy":          accuracy_score(y_test, y_pred),
    "precision":         precision_score(y_test, y_pred),
    "recall":            recall_score(y_test, y_pred),
    "f1":                f1_score(y_test, y_pred),
    "roc_auc":           roc_auc_score(y_test, y_prob),
    "pr_auc":            average_precision_score(y_test, y_prob),
}
print("Final model:", metrics["model"])
print("Training   :", metrics["training_strategy"])
print(pd.Series({k: v for k, v in metrics.items() if isinstance(v, (float, np.floating))}).round(4).to_string())
print()
print(classification_report(y_test, y_pred, target_names=["Rejected", "Approved"], digits=4))

tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
print(f"TN={tn}  FP={fp}  FN={fn}  TP={tp}")
print(f"False Positive Rate (FPR): {fp / (fp + tn):.4f}  |  False Negative Rate (FNR): {fn / (fn + tp):.4f}")

# %% colab={"background_save": true} id="045f59c7"
cm_mat = confusion_matrix(y_test, y_pred)
cm_pct = cm_mat / cm_mat.sum(axis=1, keepdims=True)
cm_tags = [["TN", "FP"], ["FN", "TP"]]
cm_labels = np.array([
    [f"{cm_tags[i][j]}\n{cm_mat[i, j]}\n({cm_pct[i, j]:.1%})" for j in range(2)]
    for i in range(2)
])

fig, ax = plt.subplots(figsize=(5.6, 4.8))
sns.heatmap(
    cm_mat, annot=cm_labels, fmt="", cmap="Blues", cbar=False, square=True,
    xticklabels=["Rejected", "Approved"], yticklabels=["Rejected", "Approved"],
    linewidths=2.0, linecolor="white",
    annot_kws={"size": 11.5, "weight": "bold"}, ax=ax,
)

for spine in ax.spines.values():
    spine.set_visible(True)
    spine.set_color("#cbd5e1")
    spine.set_linewidth(1.2)

ax.set_xlabel("Predicted label", labelpad=8)
ax.set_ylabel("True label", labelpad=8)
ax.set_title("Test Set Confusion Matrix (Counts and Row %)", pad=12, fontweight="bold")
plt.tight_layout()
plt.savefig(IMAGE_DIR / "15_confusion_matrix.png", dpi=150, bbox_inches="tight")
plt.show()

# %% colab={"background_save": true} id="CoOf45fithq7"
fpr_arr, tpr_arr, _  = roc_curve(y_test, y_prob)
prec_arr, rec_arr, _ = precision_recall_curve(y_test, y_prob)

# Operating point at threshold = 0.50
fpr_op  = cm_mat[0, 1] / cm_mat[0].sum()
tpr_op  = cm_mat[1, 1] / cm_mat[1].sum()
prec_op = cm_mat[1, 1] / cm_mat[:, 1].sum()

fig, ax = plt.subplots(1, 2, figsize=(12.2, 4.8))

# ROC Curve
ax[0].plot(fpr_arr, tpr_arr, color=PALETTE_PRIMARY, linewidth=2.2,
           label=f"Meta-Classifier (AUC = {metrics['roc_auc']:.4f})")
ax[0].fill_between(fpr_arr, tpr_arr, alpha=0.16, color=PALETTE_PRIMARY)
ax[0].plot([0, 1], [0, 1], color=PALETTE_SLATE, linestyle="--", alpha=0.5, label="Chance (AUC = 0.50)")
ax[0].scatter([fpr_op], [tpr_op], color=PALETTE_REJECTED, s=55, zorder=5,
              edgecolors="white", linewidth=1.0, label="Threshold = 0.50")
ax[0].set_xlim(-0.015, 1.015)
ax[0].set_ylim(-0.015, 1.025)
ax[0].set_xlabel("False Positive Rate")
ax[0].set_ylabel("True Positive Rate")
ax[0].legend(loc="lower right", frameon=True)
ax[0].set_title("ROC Curve (Test Set)", fontweight="bold")

# Precision-Recall Curve
ax[1].plot(rec_arr, prec_arr, color=PALETTE_ACCENT, linewidth=2.2,
           label=f"Meta-Classifier (PR-AUC = {metrics['pr_auc']:.4f})")
ax[1].fill_between(rec_arr, prec_arr, alpha=0.16, color=PALETTE_ACCENT)
ax[1].axhline(y_test.mean(), color=PALETTE_SLATE, linestyle="--", alpha=0.5,
              label=f"No-skill ({y_test.mean():.2f})")
ax[1].scatter([tpr_op], [prec_op], color=PALETTE_REJECTED, s=55, zorder=5,
              edgecolors="white", linewidth=1.0, label="Threshold = 0.50")
ax[1].set_xlim(-0.015, 1.015)
ax[1].set_ylim(0.0, 1.035)
ax[1].set_xlabel("Recall")
ax[1].set_ylabel("Precision")
ax[1].legend(loc="lower left", frameon=True)
ax[1].set_title("Precision-Recall Curve (Test Set)", fontweight="bold")

plt.tight_layout()
plt.savefig(IMAGE_DIR / "16_roc_pr_curves.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown] id="56778e29"
# **Evaluation Findings & Business Risk Interpretation:**
# - **Overall Accuracy & Balanced Error Profile:** Across 854 unseen applications at the real-world `62.2% / 37.8%` prior, the 50/50-trained stacking ensemble correctly classifies **838 applicants (98.13%)** with **16 total errors**: **316 True Negatives** (97.8% of rejections caught), **522 True Positives** (98.3% of qualified approvals captured), **7 False Positives** (`FPR = 2.17%`), and **9 False Negatives** (`FNR = 1.69%`).
# - **Asymmetric Risk Alignment:** Unlike the 62/37 baseline (where majority-class bias pushed recall to `0.9944` above precision `0.9851` with `8` FP vs. `3` FN), 50/50 balanced training raises precision (`0.9868`) above recall (`0.9831`) and trims False Positives (`7` vs. `8`) while balancing class error rates (`FPR = 2.17%` vs. `FNR = 1.69%`, macro F1 = `0.9801`).
# - **Near-Ideal Ranking Power:** Both `ROC-AUC = 0.9987` and `PR-AUC = 0.9992` remain pinned to the upper corner of their respective plots, proving that balanced training preserves full probability separation across custom underwriting risk tiers (auto-approve, manual review, auto-reject).
#
# ### 7.2 Error Analysis: Inspecting False Positives & Decision Boundary
#
# Because false positives represent direct credit default exposure, we audit all 7 wrongly approved test applicants (`actual = Rejected`, `predicted = Approved`), compare their median financial profile against correctly rejected applications (`TN`), and project all test errors onto the model's 3D and 2D approval probability surfaces over (`cibil_score`, `loan_term`).

# %% colab={"background_save": true} id="df61befe"
fp_mask = (y_test == 0) & (y_pred == 1)
fn_mask = (y_test == 1) & (y_pred == 0)
tn_mask = (y_test == 0) & (y_pred == 0)

print(f"Total test errors: {int(fp_mask.sum() + fn_mask.sum())} / {len(y_test)} "
      f"(False Positives: {int(fp_mask.sum())}, False Negatives: {int(fn_mask.sum())})")

if fp_mask.any():
    fp_cases = X_test.loc[fp_mask].copy()
    fp_cases["loan_to_income"] = (fp_cases["loan_amount"] / fp_cases["income_annum"].replace(0, np.nan)).round(2)
    fp_cases["predicted_prob"] = y_prob[fp_mask].round(4)
    display(style_table(
        fp_cases.sort_values("predicted_prob", ascending=False),
        caption="False Positive Cases: Rejected Loans Approved by Model",
        precision=2,
        gradient_cols=["predicted_prob"],
        cmap="Reds",
    ))
else:
    print("Zero false positives on the held-out test set.")

# %% colab={"background_save": true} id="f9b48cdd"
if fp_mask.any():
    tn_cases = X_test.loc[tn_mask].copy()
    tn_cases["loan_to_income"] = (tn_cases["loan_amount"] / tn_cases["income_annum"].replace(0, np.nan)).round(2)
    fp_vs_tn = pd.DataFrame({
        "False Positives (median)": fp_cases[["cibil_score", "loan_term", "income_annum", "loan_amount", "loan_to_income"]].median(),
        "True Negatives (median)":  tn_cases[["cibil_score", "loan_term", "income_annum", "loan_amount", "loan_to_income"]].median(),
    }).round(2)
    display(style_table(
        fp_vs_tn,
        caption="False Positives vs. Correctly Rejected Applications (Median Profile)",
        precision=2,
    ))

# %% colab={"background_save": true} id="Zf6QtywPpyY3"
# Evaluate stacking approval probabilities across a (cibil_score, loan_term) grid
cibil_grid = np.linspace(df["cibil_score"].min(), df["cibil_score"].max(), 35)
term_grid  = np.linspace(df["loan_term"].min(), df["loan_term"].max(), 19)
CC, TT     = np.meshgrid(cibil_grid, term_grid)

template = {
    col: X_train_bal[col].mode().iloc[0] if col in cat_cols else float(X_train_bal[col].median())
    for col in features
}
grid_df = pd.DataFrame([template] * CC.size)[features]
grid_df["cibil_score"] = CC.ravel()
grid_df["loan_term"]   = TT.ravel()
ZZ = final_model.predict_proba(grid_df)[:, 1].reshape(CC.shape)

fig = plt.figure(figsize=(11, 6.8))
ax = fig.add_subplot(111, projection="3d")
ax.computed_zorder = False

# Reference decision plane at P(Approved) = 0.50
C_p, T_p = np.meshgrid([cibil_grid[0], cibil_grid[-1]], [term_grid[0], term_grid[-1]])
ax.plot_surface(C_p, T_p, np.full((2, 2), 0.50), color="#94a3b8", alpha=0.18,
                edgecolor="none", shade=False, zorder=1)

surf = ax.plot_surface(CC, TT, ZZ, cmap="viridis", alpha=0.58,
                       edgecolor="none", antialiased=True, zorder=2)
ax.plot_wireframe(CC, TT, ZZ, rstride=3, cstride=4, color="#1e293b",
                  alpha=0.20, linewidth=0.5, zorder=3)

if fp_mask.any():
    ax.scatter(
        X_test.loc[fp_mask, "cibil_score"], X_test.loc[fp_mask, "loan_term"], y_prob[fp_mask],
        c=PALETTE_REJECTED, marker="^", s=90, edgecolors="white", linewidth=0.9,
        depthshade=False, zorder=10, label=f"False Positives (n={int(fp_mask.sum())})",
    )
if fn_mask.any():
    ax.scatter(
        X_test.loc[fn_mask, "cibil_score"], X_test.loc[fn_mask, "loan_term"], y_prob[fn_mask],
        c=PALETTE_AMBER, marker="v", s=90, edgecolors="#0f172a", linewidth=0.9,
        depthshade=False, zorder=10, label=f"False Negatives (n={int(fn_mask.sum())})",
    )

fig.colorbar(surf, ax=ax, shrink=0.58, aspect=14, pad=0.08, label="Predicted P(Approved)")
ax.set_xlabel("CIBIL Score", labelpad=8)
ax.set_ylabel("Loan Term (years)", labelpad=8)
ax.set_zlabel("P(Approved)", labelpad=8)
ax.set_zlim(0, 1.02)
ax.set_title("Stacking Approval Probability Surface and Test Misclassifications", pad=14)
style_3d_axis(ax, elev=25, azim=-128)
if fp_mask.any() or fn_mask.any():
    ax.legend(loc="upper left", bbox_to_anchor=(0.02, 0.96), frameon=True)

fig.subplots_adjust(left=0.04, right=0.94, top=0.92, bottom=0.06)
plt.savefig(IMAGE_DIR / "17_3d_decision_surface.png", dpi=150, bbox_inches="tight")
plt.show()

# %% colab={"background_save": true} id="pShccHRHqITw"
fig, ax = plt.subplots(figsize=(9.5, 6))

cf = ax.contourf(CC, TT, ZZ, levels=np.linspace(0, 1, 21), cmap="viridis", alpha=0.88)
cs = ax.contour(CC, TT, ZZ, levels=[0.50], colors="white", linestyles="--", linewidths=2.2)
ax.clabel(cs, fmt={0.50: "P = 0.50"}, fontsize=9.5, inline=True)

if fp_mask.any():
    ax.scatter(
        X_test.loc[fp_mask, "cibil_score"], X_test.loc[fp_mask, "loan_term"],
        c=PALETTE_REJECTED, marker="^", s=95, edgecolors="white", linewidth=1.0,
        zorder=5, label=f"False Positives (n={int(fp_mask.sum())})",
    )
if fn_mask.any():
    ax.scatter(
        X_test.loc[fn_mask, "cibil_score"], X_test.loc[fn_mask, "loan_term"],
        c=PALETTE_AMBER, marker="v", s=95, edgecolors="#0f172a", linewidth=1.0,
        zorder=5, label=f"False Negatives (n={int(fn_mask.sum())})",
    )

fig.colorbar(cf, ax=ax, pad=0.02, label="Predicted P(Approved)")
ax.set_xlabel("CIBIL Score")
ax.set_ylabel("Loan Term (years)")
ax.set_title("Approval Probability Contour and Test Misclassifications", pad=12)
ax.grid(alpha=0.18, linestyle=":")
if fp_mask.any() or fn_mask.any():
    ax.legend(loc="upper right", frameon=True)

plt.tight_layout()
plt.savefig(IMAGE_DIR / "18_2d_decision_boundary.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown] id="de6ec8b5"
# **Error Analysis Findings & Concrete Risk Mitigations:**
# Inspecting the 7 False Positives reveals the same **two distinct, actionable failure regimes**:
# 1. **High-CIBIL, High-Leverage Exceptions (3 of 7 cases: rows `2856`, `348`, `1950`):** These applicants have strong credit scores (`587–674`), causing the ensemble to assign `0.82–0.99` approval probability, yet all three request loans equal to **3.50× to 3.78× annual income** (well above the median rejected loan-to-income of `2.88×`) and two (`348`, `1950`) hold **zero residential assets**.
# 2. **Sub-550 CIBIL, Short-Term Loans (4 of 7 cases: rows `1475`, `1174`, `2962`, `2643`):** These applicants have weak credit scores (`346–507`) paired with **2-year or 4-year maturities**, shifting the median False Positive profile sharply relative to True Negatives: median **`loan_term = 4.0 years`** vs. **`12.0 years`** for True Negatives, and median **`cibil_score = 507`** vs. **`432.5`** for True Negatives. Both the 3D surface and 2D contour plot show the approval plateau extending leftward into the low-CIBIL, short-term corner (`loan_term <= 4`), where these 4 false positives cluster.
# 3. **Threshold Calibration Implication:** Six of the 7 False Positives received high model confidence (`0.82` to `0.99`), while row `2643` sits right at the decision boundary (`0.51`). Raising the production approval threshold to `0.60` (as configured in `backend-api`) immediately catches row `2643`, while eliminating the remaining 6 high-confidence exceptions requires **explicit ratio feature engineering** (`loan_to_income`, `total_assets_to_loan`) and **policy guardrails** routing sub-550 short-term applications and high-leverage (`> 3.5×` income) applications to manual underwriting review.
#
# ### 7.3 Feature Importance & Executive Summary Verification
#
# **Permutation Feature Importance** measures each feature's contribution to the trained pipeline's generalization score without retraining. For feature $j$, we randomly shuffle its values in `X_test` across $K = 10$ independent repeats to break its relationship with the target and record the mean drop in F1-score:
#
# $$\text{Importance}_j = s_{\text{base}} - \frac{1}{K} \sum_{k=1}^{K} s_{k, j}$$
#
# A larger positive drop indicates stronger model reliance on feature $j$ (including all interaction effects through the stacking ensemble); values near zero indicate minimal marginal impact.

# %% id="75700504"
perm = permutation_importance(
    final_model, X_test, y_test, n_repeats=10,
    random_state=RANDOM_STATE, scoring="f1", n_jobs=-1,
)
imp_df = pd.DataFrame({
    "Mean F1 drop": perm.importances_mean,
    "Std":          perm.importances_std,
}, index=X_test.columns).sort_values("Mean F1 drop", ascending=True)

bar_pal = sns.color_palette("viridis", n_colors=len(imp_df))
fig, ax = plt.subplots(figsize=(9.5, 5.2))
ax.barh(
    imp_df.index, imp_df["Mean F1 drop"], xerr=imp_df["Std"],
    color=bar_pal, edgecolor="#1e293b", linewidth=0.45,
    capsize=3.5, error_kw={"ecolor": PALETTE_SLATE, "elinewidth": 1.2},
)
x_pad = max(0.008, imp_df["Mean F1 drop"].max() * 0.02)
for idx, (val, sd) in enumerate(zip(imp_df["Mean F1 drop"], imp_df["Std"])):
    ax.text(max(val, 0) + sd + x_pad, idx, f"{val:.4f} ± {sd:.4f}",
            va="center", fontsize=8.5, fontweight="semibold")
ax.set_xlim(min(0, imp_df["Mean F1 drop"].min() - 0.02),
            (imp_df["Mean F1 drop"] + imp_df["Std"]).max() * 1.28)
ax.set_title("Permutation Feature Importance on Test Set (F1 Drop)")
ax.set_xlabel("Mean F1 drop (± 1 std across 10 repeats)")
plt.tight_layout()
plt.savefig(IMAGE_DIR / "19_feature_importance.png", dpi=150, bbox_inches="tight")
plt.show()

# %% id="4488a74a"
display(style_table(
    imp_df.sort_values("Mean F1 drop", ascending=False).round(4),
    caption="Permutation Feature Importance (Held-Out Test Set)",
    precision=4,
    gradient_cols=["Mean F1 drop"],
    cmap="Blues",
))

# %% id="fffc0e98"
# Verify final computed metrics against headline benchmarks
top_feature = imp_df["Mean F1 drop"].idxmax()
print("=== Executive Summary Metric Verification ===")
print(f"Dataset size          : {len(df):,} rows, {len(features)} predictive features")
print(f"Top 3 tuned models    : {', '.join(top3)}")
print(f"Final model           : {final_name}")
print(f"Test Accuracy         : {metrics['accuracy']:.4f}")
print(f"Test Precision        : {metrics['precision']:.4f}")
print(f"Test Recall           : {metrics['recall']:.4f}")
print(f"Test F1               : {metrics['f1']:.4f}  (vs. best single tuned model: {best_single_f1:.4f})")
print(f"Test ROC-AUC / PR-AUC : {metrics['roc_auc']:.4f} / {metrics['pr_auc']:.4f}")
print(f"Dominant predictor    : {top_feature} (mean F1 drop = {imp_df.loc[top_feature, 'Mean F1 drop']:.4f})")

# %% [markdown] id="c13b1120"
# **Feature Importance Findings:**
# - **Credit Bureau Dominance:** Shuffling `cibil_score` collapses test F1 by **`0.3398 ± 0.0091`**, more than **10× larger** than the next predictor. While realistic for consumer credit scoring, this concentration creates an operational dependency: upstream bureau outages or stale credit scores will sharply degrade inference quality.
# - **Proof of Learned Interactions:** `loan_term` (`0.0317 ± 0.0043`), `loan_amount` (`0.0165 ± 0.0040`), and `income_annum` (`0.0100 ± 0.0022`) rank #2 through #4. Crucially, `loan_amount` and `income_annum` had near-zero univariate relevance in Section 3.4 ($r = +0.0161$ and $-0.0152$, $\text{MI} \le 0.0039$), confirming that the balanced stacking ensemble actively uses them together to evaluate repayment affordability.
# - **Minimal Marginal Contribution of Demographics & Individual Assets:** `luxury_assets_value` (`0.0026`), `education` (`0.0000`), `residential_assets_value` (`-0.0003`), `no_of_dependents` (`-0.0004`), `commercial_assets_value` (`-0.0006`), `self_employed` (`-0.0008`), and `bank_asset_value` (`-0.0013`) contribute negligible marginal F1 drop once core credit and affordability signals are present.
#
# ---
#
# ## 8. Deployment Export & Conclusions
#
# ### 8.1 Export Self-Contained Pipeline & Metadata
#
# We serialize one self-contained pure scikit-learn `Pipeline` (imputation, encoding, scaling, three tuned level-0 base learners, and the level-1 logistic meta-learner) via `joblib`. The FastAPI service on **AWS EC2** loads this artifact directly and scores raw JSON payloads with zero duplicated preprocessing code or extra resampling dependencies.
#
# | File | Purpose |
# |---|---|
# | `model/loan_pipeline.joblib` | Single `.predict()` / `.predict_proba()` deployment artifact |
# | `model/feature_order.json` | API schema contract defining exact input column ordering |
# | `model/metrics.json` | Final evaluation metrics exposed by the API `/health` endpoint |
# | `model/cv_results.csv` | Complete 5-fold balanced CV benchmark table (including baseline and train scores) |
# | `model/model_comparison.csv` | Tuned models vs. stacking CV and held-out test comparison |
# | `model/balancing_comparison.csv` | Before vs. after (62/37 vs. 50/50) held-out test set comparison |
# | `model/requirements.txt` | Pinned library versions matching the training environment for EC2 |

# %% id="5ec4fb6b"
joblib.dump(final_model, MODEL_DIR / "loan_pipeline.joblib")
with open(MODEL_DIR / "metrics.json", "w") as f:
    json.dump(
        {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in metrics.items()},
        f, indent=2,
    )
cv_results.to_csv(MODEL_DIR / "cv_results.csv")
cv_compare.join(test_compare, rsuffix=" (test)").to_csv(MODEL_DIR / "model_comparison.csv")
balancing_comparison.to_csv(MODEL_DIR / "balancing_comparison.csv")
with open(MODEL_DIR / "feature_order.json", "w") as f:
    json.dump(features, f)

with open(MODEL_DIR / "requirements.txt", "w") as f:
    f.write(
        f"scikit-learn=={sklearn.__version__}\n"
        f"pandas=={pd.__version__}\n"
        f"numpy=={np.__version__}\n"
        f"scipy=={scipy.__version__}\n"
        f"joblib=={joblib.__version__}\n"
        "fastapi\n"
        "uvicorn[standard]\n"
        "pydantic>=2\n"
    )

print("Exported requirements.txt:")
print(open(MODEL_DIR / "requirements.txt").read())

# %% [markdown] id="3cb3b010"
# ### 8.2 API Smoke Test: Reload & Score Complete and Partial Payloads

# %% id="d2c18d5b"
loaded   = joblib.load(MODEL_DIR / "loan_pipeline.joblib")
expected = json.load(open(MODEL_DIR / "feature_order.json"))

sample_payload = {
    "no_of_dependents": 2,
    "education": "Graduate",
    "self_employed": "No",
    "income_annum": 9600000,
    "loan_amount": 29900000,
    "loan_term": 12,
    "cibil_score": 778,
    "residential_assets_value": 2400000,
    "commercial_assets_value": 17600000,
    "luxury_assets_value": 22700000,
    "bank_asset_value": 8000000,
}

# Verify pipeline imputation with a missing numeric field
partial_payload = {**sample_payload, "bank_asset_value": np.nan}

for label, payload in [("Complete payload", sample_payload), ("Missing-field payload", partial_payload)]:
    row  = pd.DataFrame([payload])[expected]
    pred = int(loaded.predict(row)[0])
    prob = float(loaded.predict_proba(row)[0, 1])
    print(f"{label:22s} ->", {
        "prediction": "Approved" if pred == 1 else "Rejected",
        "approval_probability": round(prob, 4),
    })

print("Feature order expected by the model:", expected)

# %% [markdown] id="29b31bb2"
# **Smoke Test Verification:** Reloading `loan_pipeline.joblib` produces `Approved` (`P = 0.9928`) on the complete applicant payload and smoothly imputes the missing `bank_asset_value` field (`Approved`, `P = 0.9921`), confirming production resilience against partial JSON requests.
#
# ### 8.3 Conclusions, Limitations & Next Steps
#
# **Key Strengths**
# - **Leak-Free Balanced Production Pipeline:** Training-only 50/50 random undersampling (`BalancedStratifiedKFold` + 2,580 balanced training rows) eliminates majority-class approval skew while keeping the serialized `1.87 MB` `.joblib` artifact 100% pure scikit-learn (`1.6.1`), eliminating train/serve skew on AWS EC2.
# - **Consistent Top Performance & Lower Credit Risk:** Every tree-based model beats the stratified 50/50 baseline (`F1 = 0.5461`) by over `43` percentage points; the stacking ensemble wins 5-fold CV (`0.9829 F1`, `0.9975 ROC-AUC`), delivers top held-out ranking (`ROC-AUC = 0.9987`, `PR-AUC = 0.9992`), improves precision (`0.9868`), and reduces False Positives (`7` vs. `8` for 62/37) with balanced error rates (`FPR = 2.17%`, `FNR = 1.69%`).
# - **Transparent Diagnostics:** Combining before/after balancing metrics, confusion-matrix error counts (`7` FP, `9` FN), 3D/2D decision boundary plots, and permutation importance (`cibil_score` F1 drop = `0.3398`) pinpoints both the model's primary underwriting logic and its exact edge-case failure modes.
#
# **Limitations**
# - **Credit-Score Concentration:** Heavy reliance on `cibil_score` (`0.3398` F1 drop vs. `0.0317` for the runner-up) makes production performance sensitive to bureau data availability and score freshness.
# - **High-Confidence False Positives:** Six of the 7 test-set false positives scored between `0.82` and `0.99` (falling into sub-550 short-term loans and high loan-to-income exceptions), meaning probability threshold tuning alone only catches the single borderline case (`0.51`) while explicit ratio features or rule-based review triggers are needed for the rest.
# - **Undersampling Data Trade-Off & Test Sample Size:** Discarding `835` Approved training rows reduces training sample size from `3,415` to `2,580` (raising FN from `3` to `9` on the 854-row test set, where a single applicant changes accuracy by `0.0012`).
#
# **Recommended Next Steps**
# - **Domain Ratio Engineering:** Add explicit ratios (`loan_to_income`, `total_assets_to_loan`, estimated annual debt service to income) directly inside a custom scikit-learn transformer to help separate high-CIBIL, high-leverage rejections.
# - **Two-Stage Underwriting Policy:** Pair the model with business rules routing sub-550 short-term loans (`loan_term <= 4`) and high-leverage requests (`loan_to_income > 3.5`) to human review, alongside probability calibration (`CalibratedClassifierCV`).
# - **Fairness & Subgroup Monitoring:** Track approval-rate and false-positive-rate parity across `education` and `self_employed` cohorts in production logs, plus monitor input feature drift (especially `cibil_score` and missing-field rates) on EC2.
#
# ---
#
# ### 8.4 Appendix: Environment & File Manifest

# %% id="81208f4e"
import sys
import sklearn, pandas, numpy, scipy, matplotlib, seaborn, joblib

print("Environment")
print(f"  python       {sys.version.split()[0]}")
print(f"  scikit-learn {sklearn.__version__}")
print(f"  pandas       {pandas.__version__}")
print(f"  numpy        {numpy.__version__}")
print(f"  scipy        {scipy.__version__}")
print(f"  matplotlib   {matplotlib.__version__}")
print(f"  seaborn      {seaborn.__version__}")
print(f"  joblib       {joblib.__version__}")

print("\nArtifacts produced:")
for d in (IMAGE_DIR, MODEL_DIR):
    for p in sorted(d.iterdir()):
        print(f"  {p}  ({p.stat().st_size / 1024:.1f} KB)")
