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
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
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
# 4. [Preprocessing Pipeline & Split](#4-preprocessing-pipeline--split)
# 5. [Model Selection & Benchmarking](#5-model-selection--benchmarking)
# 6. [Hyperparameter Tuning & Stacking](#6-hyperparameter-tuning--stacking)
# 7. [Test Evaluation & Error Analysis](#7-test-evaluation--error-analysis)
# 8. [Deployment Export & Conclusions](#8-deployment-export--conclusions)
#
# ---

# %% [markdown]
# ## 1. Overview & Setup
#
# ### Problem Statement
# Retail banks evaluate thousands of loan applications and require fast, consistent underwriting decisions. Classification errors carry asymmetric business costs: a **false positive** (approving an applicant who should have been rejected) exposes the bank to direct credit default loss, whereas a **false negative** (rejecting a qualified applicant) results in lost interest revenue and customer attrition. This project develops a supervised binary classifier predicting **Approved / Rejected** from applicant demographics, income, loan structure, credit bureau score, and collateral assets to support consistent automated triage and targeted manual review.
#
# ### Dataset Selection Rationale
# `loan_approval_dataset.csv` (Kaggle, 4,269 applications, 12 features + 1 binary target) fits retail credit-risk classification well because it spans the key underwriting dimensions used in lending: credit history (`cibil_score`), annual income, requested loan size and duration, dependents, employment and education status, and four collateral asset categories. Its realistic approval balance (62.2% approved, 37.8% rejected) and clean tabular structure map directly to a JSON REST API contract.
#
# ### Executive Summary
# - **Data & Preprocessing:** 4,269 applications and 11 predictive features (`loan_id` removed) processed inside a leak-free scikit-learn `ColumnTransformer` combining median/most-frequent imputation, binary one-hot encoding, and standard scaling.
# - **Modeling Workflow:** 5-fold stratified cross-validation across a majority-class baseline and 6 candidate classifiers → `GridSearchCV` tuning of the top 3 models (`Gradient Boosting`, `Random Forest`, `Decision Tree`) → **stacking meta-classifier** with a `LogisticRegression` meta-learner.
# - **Headline Performance:** On the held-out 854-application test set, the stacking ensemble achieves **98.71% accuracy**, **0.9897 F1**, **0.9989 ROC-AUC**, and **0.9993 PR-AUC** (11 total errors: 8 false positives, 3 false negatives), outperforming every individually tuned base model.
# - **Deployment:** Exported as a single self-contained `joblib` `Pipeline` (`loan_pipeline.joblib`, 3.79 MB) for FastAPI inference on **AWS EC2**.
#
# ### Configuration & Environment Setup
# All constants, directory paths, visual helpers, and dataset loading live in this cell for end-to-end reproducibility. The dataset is fetched directly from the public Kaggle source (`architsharma01/loan-approval-prediction-dataset`) via `kagglehub`.

# %%
from pathlib import Path
import json
import os
import sys
import time
import warnings

import kagglehub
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

# Fetch public Kaggle dataset
dataset_dir = Path(kagglehub.dataset_download("architsharma01/loan-approval-prediction-dataset"))
print("Path to dataset files:", dataset_dir)
DATA_PATH = (
    dataset_dir / CSV_NAME
    if (dataset_dir / CSV_NAME).exists()
    else next(dataset_dir.glob("*.csv"))
)

# Optional local / Google Drive loader (unused when fetching from Kaggle)
# def find_csv() -> Path:
#     env = os.environ.get("LOAN_CSV")
#     for p in filter(None, [Path(env) if env else None, DATA_DIR / CSV_NAME, Path(CSV_NAME)]):
#         if p.exists():
#             return p
#     try:
#         from google.colab import drive, files
#         drive.mount("/content/drive")
#         p = Path("/content/drive/MyDrive") / CSV_NAME
#         if p.exists():
#             return p
#         print("CSV not found; please upload", CSV_NAME)
#         files.upload()
#         return Path(CSV_NAME)
#     except ImportError:
#         raise FileNotFoundError(
#             f"Place '{CSV_NAME}' next to the notebook, or set the LOAN_CSV env var."
#         )
# DATA_PATH = find_csv()

print(f"Data path  : {DATA_PATH}")
print(f"Image dir  : {IMAGE_DIR}")
print(f"Model dir  : {MODEL_DIR}")
print(f"Python {sys.version.split()[0]} | scikit-learn {sklearn.__version__} | pandas {pd.__version__} | numpy {np.__version__}")

# %% [markdown]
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

# %%
df = pd.read_csv(DATA_PATH)
print("Loaded:", DATA_PATH, "| raw shape:", df.shape)
display(style_table(df.head(), caption="Raw Dataset Preview (First 5 Applications)", precision=0))

# %%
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

# %%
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

# %%
display(style_table(
    df.describe().T.round(1),
    caption="Summary Statistics After Deterministic Cleaning",
    precision=1,
))

# %% [markdown]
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

# %%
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

# %%
print("CIBIL score range:", df["cibil_score"].min(), "-", df["cibil_score"].max(),
      "(valid range: 300-900)")
print("loan_term values :", sorted(int(v) for v in df["loan_term"].unique()))
print("dependents values:", sorted(int(v) for v in df["no_of_dependents"].unique()))

# %%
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

# %% [markdown]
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

# %%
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

# %% [markdown]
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

# %%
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

# %% [markdown]
# **Findings & Insights (Correlation & Multicollinearity):**
# - **Strong Target Correlations:** Only two features exhibit notable linear correlation with `loan_status`: `cibil_score` ($r = +0.77$) and `loan_term` ($r = -0.11$). All income and asset variables show near-zero standalone linear correlation ($|r| \le 0.02$).
# - **Wealth & Borrowing Collinearity Block:** `income_annum` is tightly correlated with `luxury_assets_value` ($r = 0.93$), `loan_amount` ($r = 0.93$), and `bank_asset_value` ($r = 0.85$), and `loan_amount` is likewise correlated with `luxury_assets_value` ($r = 0.86$). This reflects realistic lending economics: higher-income applicants request larger loans and accumulate greater assets proportionally.
# - **Modeling Implication:** While strong multicollinearity can inflate coefficient variance in unregularized linear models, L2-regularized `LogisticRegression` and tree-based ensembles (`Decision Tree`, `Random Forest`, `Gradient Boosting`) handle correlated features reliably. Crucially, the near-zero univariate correlation of `income_annum` and `loan_amount` masks their joint affordability ratio (`loan_amount / income_annum`), which non-linear models can learn from both columns together.
#
# ### 3.3 Categorical Features and Loan Term

# %%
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

# %%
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

# %% [markdown]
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

# %%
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

# %%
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

# %%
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

# %%
print("Target  :", target)
print("Features:", features, f"({len(features)})")
print("\nFeature pairs with |correlation| > 0.8 (possible redundancy):")
cm = enc.corr().abs().where(np.triu(np.ones((len(features),) * 2, dtype=bool), k=1))
high_corr = cm.stack().loc[lambda s: s > 0.8].round(3)
print(high_corr.to_string() if not high_corr.empty else "  None")

# %% [markdown]
# **Feature Selection Decision (Retain All 11 Predictors):**
# - The 3D credit landscape visually confirms two clean decision structures: a vertical plane around `cibil_score ≈ 550` separating the bulk of approvals from rejections, plus a cluster of approved green points below 550 concentrated at short loan terms (`2–4` years).
# - Both univariate metrics rank `cibil_score` (`MI = 0.5042`, $r = +0.7705$) and `loan_term` (`MI = 0.0193`, $r = -0.1130$) as the primary individual signals, while `income_annum`, `loan_amount`, and asset fields register near-zero univariate relevance (`MI <= 0.0069`).
# - **Why Retain Low-Univariate Features?** Univariate statistics evaluate one feature at a time and are blind to multi-feature interactions. Underwriting affordability depends on *ratios* such as loan-to-income (`loan_amount / income_annum`) and collateral coverage, which tree ensembles recover through nested splits (verified later by permutation importance in Section 7.3, where `loan_amount` and `income_annum` rank #3 and #4). With 4,269 observations and only 11 predictors ($n/p \approx 388$), retaining all features incurs negligible overfitting risk.
#
# ---
#
# ## 4. Preprocessing Pipeline & Split
#
# We partition the dataset using a **stratified 80 / 20 train/test split** (`3,415` training rows, `854` held-out test rows). **Stratification** preserves the exact class ratio (`62.23%` train vs. `62.18%` test) across partitions, preventing evaluation variance from class-proportion drift.
#
# All statistical transformations are encapsulated inside a scikit-learn `ColumnTransformer` fitted exclusively on training folds during cross-validation and model training to prevent **data leakage**:
#
# - **Defensive Imputation (`SimpleImputer`):** Even though the historical CSV has 0 missing values, embedding `most_frequent` (categorical) and `median` (numeric) imputers inside the serialized pipeline ensures production API payloads with `null` fields degrade gracefully rather than raising runtime exceptions.
# - **Categorical Encoding (`OneHotEncoder`):** `drop="if_binary"` encodes binary categories (`education`, `self_employed`) into single indicator columns (`0/1`), avoiding collinear dummy-variable traps while `handle_unknown="ignore"` protects against unseen categories at inference time.
# - **Numeric Standardization (`StandardScaler`):** Centers and scales each numeric feature using training-set mean $\mu_{\text{train}}$ and standard deviation $\sigma_{\text{train}}$:
#
# $$z_{ij} = \frac{x_{ij} - \mu_{\text{train}, j}}{\sigma_{\text{train}, j}}$$
#
# Standardization is essential for distance-based (`KNN`), kernel-based (`SVM`), and regularized linear (`Logistic Regression`) learners so high-magnitude monetary features (in tens of millions) do not dominate small-scale integer features (`loan_term`, `no_of_dependents`).

# %%
X, y = df[features], df[target]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE,
)
print("Train shape:", X_train.shape, "| Test shape:", X_test.shape)
print("Train approval rate:", round(y_train.mean(), 4),
      "| Test approval rate:", round(y_test.mean(), 4))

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

# %%
# Verify transformed feature matrix shape, missing values, and encoded feature names
pre_check = clone(preprocessor)
X_train_t = pre_check.fit_transform(X_train)
out_names = pre_check.get_feature_names_out()

print("Transformed X_train shape:", X_train_t.shape)
print("Any NaNs after transform :", bool(np.isnan(X_train_t).any()))
print("Output feature names     :", list(out_names))

# %%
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

# %% [markdown]
# **Preprocessing Verification Findings:**
# - The fitted `ColumnTransformer` preserves an exact `(3415, 11)` matrix with **0 NaN values**: 2 binary indicators (`cat__education_Not Graduate`, `cat__self_employed_Yes`) plus 9 standardized numeric columns.
# - Every numeric feature achieves **Mean = 0.0000** and **Std = 1.0000** on `X_train`. The standardized `Min`/`Max` range highlights distribution symmetry vs. skewness: uniform-like features (`Income Annum`, `Cibil Score`) span symmetrically around `[-1.74, +1.74]`, while right-skewed asset classes (`Residential Assets Value`, `Commercial Assets Value`, `Bank Asset Value`) reach `+3.00` to `+3.38` standard deviations above the mean.
# - All model benchmarking (Section 5), hyperparameter tuning (Section 6.1), and meta-classifier fitting (Section 6.2) operate exclusively on `X_train` and `y_train`; the held-out test set remains untouched until final verification.
#
# ---
#
# ## 5. Model Selection & Benchmarking
#
# To ensure model selection is grounded in disciplined evidence, we benchmark **6 diverse classifiers** against a naive **`DummyClassifier` (majority-class baseline)** using **5-fold stratified cross-validation** on the training set.
#
# - **Stratified $K$-Fold Cross-Validation ($K = 5$):** Partitions `X_train` into 5 equal class-balanced folds. Each candidate trains on 4 folds (`80%`) and validates on the remaining fold (`20%`), rotating 5 times so every observation is evaluated out-of-sample. Reporting **$\text{mean} \pm \text{std}$** across folds quantifies both expected generalization and variance stability.
# - **Overfitting Diagnostic (`F1 Gap`):** Computing `return_train_score=True` lets us measure the train-validation gap:
#
# $$\Delta_{\text{overfit}} = \text{F1}_{\text{train}} - \text{F1}_{\text{CV}}$$
#
# Large positive gaps reveal variance/memorization, whereas low training and CV scores together indicate underfitting (high bias).
#
# | Model | Family / Role |
# |---|---|
# | Baseline (Majority) | Naive majority-class anchor (`DummyClassifier`) |
# | Logistic Regression | L2-regularized linear classifier |
# | K-Nearest Neighbors | Distance-based non-linear classifier |
# | Support Vector Machine (RBF) | Radial kernel non-linear margin classifier |
# | Decision Tree | Single axis-aligned rule-based tree |
# | Random Forest | Bagged ensemble of decorrelated decision trees |
# | Gradient Boosting | Sequential residual-correcting boosted trees |

# %%
models = {
    "Baseline (Majority)": DummyClassifier(strategy="most_frequent"),
    "Logistic Regression": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
    "KNN":                 KNeighborsClassifier(n_neighbors=11),
    "SVM":                 SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE),
    "Decision Tree":       DecisionTreeClassifier(random_state=RANDOM_STATE),
    "Random Forest":       RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1),
    "Gradient Boosting":   GradientBoostingClassifier(random_state=RANDOM_STATE),
}

cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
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

# %%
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
        f"Majority baseline excluded from z-scale "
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
    IMAGE_DIR / "07_model_comparison_3d.png", dpi=150,
    bbox_inches="tight", bbox_extra_artists=[ax.zaxis.label, leg], pad_inches=0.25,
)
plt.show()

# %% [markdown]
# **Benchmark Findings & Insights:**
# - **Substantial Lift Over Baseline:** The naive majority-class anchor predicts every applicant as `Approved`, achieving `Accuracy = 0.6223`, `Recall = 1.0000`, `F1 = 0.7671`, and random-chance ranking (`ROC-AUC = 0.5000`). All six trained models surpass it decisively by `+0.164` to `+0.218` F1.
# - **Clear Separation Between Tree-Based and Smooth Classifiers:** The three tree-based families occupy the top tier with tight fold stability: **`Gradient Boosting` (`F1 = 0.9852 ± 0.0042`, `ROC-AUC = 0.9977 ± 0.0011`)**, **`Random Forest` (`F1 = 0.9852 ± 0.0039`, `ROC-AUC = 0.9963 ± 0.0024`)**, and **`Decision Tree` (`F1 = 0.9795 ± 0.0041`)**. Smooth/distance learners trail by `3.2` to `5.4` percentage points (`SVM`: `0.9531`, `KNN`: `0.9350`, `Logistic Regression`: `0.9313`). This performance gap directly mirrors our EDA finding: retail credit policy follows sharp axis-aligned thresholds (`cibil_score ≈ 550`, `loan_term <= 4`) and ratio interactions that decision splits capture far more accurately than linear hyperplanes or Euclidean neighborhoods.
# - **Bias-Variance Diagnosis:** `Logistic Regression` exhibits the smallest gap (`+0.0024`) because it underfits the non-linear boundary (high bias). Conversely, unpruned `Decision Tree` (`Train F1 = 1.0000`, gap `+0.0205`) and `Random Forest` (`Train F1 = 1.0000`, gap `+0.0148`) memorize training folds, signaling clear headroom for regularization during hyperparameter tuning.
#
# ---
#
# ## 6. Hyperparameter Tuning & Stacking
#
# ### 6.1 Shortlist Top 3 Models & Hyperparameter Tuning (`GridSearchCV`)
# We shortlist the top three non-baseline classifiers by cross-validated **F1** (`Gradient Boosting`, `Random Forest`, and `Decision Tree`) and optimize their structural and regularization hyperparameters via exhaustive 5-fold **`GridSearchCV`** targeting F1.

# %%
top3 = [m for m in cv_results.index if m != "Baseline (Majority)"][:3]
print("Top 3 models shortlisted by CV F1:", top3)
display(style_table(
    cv_display.loc[top3, ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "Train F1"]],
    caption="Shortlisted Top 3 Models for Hyperparameter Tuning",
))

# %%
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

tuned, tune_rows = {}, []
for name in top3:
    gs = GridSearchCV(
        Pipeline([("pre", clone(preprocessor)), ("model", clone(models[name]))]),
        grids[name], cv=cv, scoring="f1", n_jobs=-1,
    )
    gs.fit(X_train, y_train)
    tuned[name] = gs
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

# %% [markdown]
# **Hyperparameter Tuning Findings:**
# - **`Gradient Boosting` (`0.9852` → `0.9890`, `+0.0038`):** Halving `learning_rate` to `0.05`, doubling trees (`n_estimators = 200`), and increasing `max_depth` from `3` to `4` allowed finer sequential interaction modeling (such as `cibil_score` × `loan_term` × `loan_amount / income_annum`), making it the top individual CV model.
# - **`Decision Tree` (`0.9795` → `0.9836`, `+0.0041`):** Enforcing `min_samples_leaf = 5` pruned noisy single-sample leaves, cutting its overfitting gap by more than half (`+0.0205` down to `+0.0091`) while lifting CV F1 by `0.41` percentage points.
# - **`Random Forest` (`0.9852` → `0.9852`, `0.0000`):** Already peaked at its default unpruned bagging configuration (`n_estimators = 200`, `max_depth = None`, `min_samples_leaf = 1`), since bootstrap averaging naturally dampens individual tree variance.
#
# ### 6.2 Stacking Meta-Classifier & Meta-Learner Weights
#
# **Stacked generalization (stacking)** combines complementary learners through a two-level architecture rather than committing to one model family:
#
# 1. **Level-0 (Base Learners):** The three tuned tree models from Section 6.1 (`Gradient Boosting`, `Random Forest`, and `Decision Tree`).
# 2. **Out-of-Fold (OOF) Probability Generation:** Each base learner is fitted across 5 stratified folds to produce unseen validation probabilities $p_m(x_i) = P_m(y_i = 1 \mid x_i)$ for every training row. Using OOF predictions prevents the meta-learner from over-weighting base models that memorize training data.
# 3. **Level-1 (Meta-Learner):** A regularized `LogisticRegression` learns combination weights $w_1, w_2, w_3$ and intercept $b$ over the three base probabilities:
#
# $$P_{\text{meta}}(\text{Approved} \mid \mathbf{p}) = \sigma\!\left(w_1 p_{\text{GB}} + w_2 p_{\text{RF}} + w_3 p_{\text{DT}} + b\right), \qquad \sigma(u) = \frac{1}{1 + e^{-u}}$$
#
# 4. **Single Deployable Artifact:** Wrapping `preprocessor` and `StackingClassifier` inside one scikit-learn `Pipeline` guarantees identical transformations during training, cross-validation, and EC2 API serving.

# %%
slug = lambda n: n.lower().replace(" ", "_")
base_models = [(slug(n), clone(tuned[n].best_estimator_.named_steps["model"])) for n in top3]

stack_clf = StackingClassifier(
    estimators=base_models,
    final_estimator=LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
    stack_method="predict_proba",
    cv=StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE),
    n_jobs=-1,
)
stack_model = Pipeline([("pre", clone(preprocessor)), ("model", stack_clf)])
stack_model.fit(X_train, y_train)

meta = stack_model.named_steps["model"].final_estimator_
weights = pd.Series(
    meta.coef_[0], index=[n for n, _ in base_models], name="meta-learner weight",
).round(3)
print("Base models  :", [n for n, _ in base_models])
print("Meta-learner :", type(meta).__name__)
print("\nLearned meta-learner weights:")
print(weights.to_string())
print("intercept:", round(float(meta.intercept_[0]), 3))

# %% [markdown]
# **Meta-Learner Weight Interpretation:** The learned coefficients assign nearly equal primary trust to the two ensemble learners (`random_forest = 4.370`, `gradient_boosting = 4.231`) and roughly half that weight to the single regularized tree (`decision_tree = 1.904`), anchored by an intercept of `-5.394`. Note that when all three base models output $p = 0.50$, the linear score is $(4.231 + 4.370 + 1.904) \times 0.50 - 5.394 = -0.1415$ ($\sigma(-0.1415) \approx 0.465$), meaning the meta-learner requires slightly stronger consensus than a bare 50/50 split before approving an application.
#
# ### 6.3 Inference Walkthrough: Base Probabilities to Final Decision

# %%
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

# %% [markdown]
# **Walkthrough Insight:** On clear applications (`3176`, `477`, `4023`, `134`), all three base models agree decisively and the meta-learner outputs sharp probabilities (`0.005–0.006` for rejections; `0.993–0.994` for approvals). Application `2856` previews an instructive false positive examined in Section 7.2: despite strong agreement across all three learners (`0.998`, `0.940`, `1.000` → `0.992`) driven by a high `cibil_score` of `674`, the ground-truth outcome was `Rejected` alongside a high loan-to-income ratio (`3.78`).
#
# ### 6.4 Tuned Individual Models vs. Stacking Meta-Classifier

# %%
compare_models = {f"{n} (tuned)": tuned[n].best_estimator_ for n in top3}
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

# %%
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

# %%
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
plt.savefig(IMAGE_DIR / "08_meta_comparison_3d.png", dpi=150, bbox_inches="tight", pad_inches=0.2)
plt.show()

# %%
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
plt.savefig(IMAGE_DIR / "08_meta_comparison_2d.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# **Model Selection Findings:**
# - **Cross-Validation Stability:** On 5-fold CV, `Gradient Boosting (tuned)` (`0.9890 ± 0.0016` F1) and `Meta-Classifier (Stacking)` (`0.9887 ± 0.0016` F1) are statistically tied within `0.0003` with identical low fold variance (`± 0.0016`), while Stacking achieves the highest CV Recall (`0.9915 ± 0.0035`) and tighter Precision variance (`± 0.0050` vs. `± 0.0066`).
# - **Held-Out Generalization Winner:** On the unseen 854-row test set, `Meta-Classifier (Stacking)` places **first or tied-first on all six evaluation metrics**: `Accuracy = 0.9871`, `Precision = 0.9851`, `Recall = 0.9944`, `F1 = 0.9897` (`+0.0009` over the best single tuned model, `Decision Tree (tuned)` at `0.9888`), `ROC-AUC = 0.9989`, and `PR-AUC = 0.9993`. Notably, while `Decision Tree (tuned)` matches Stacking's Recall at the `0.50` threshold, its probability ranking quality drops significantly (`ROC-AUC = 0.9902`, `PR-AUC = 0.9884`) compared to Stacking (`0.9989` / `0.9993`).
# - **Adoption Decision:** Because the stacking ensemble delivers top held-out accuracy, superior probability ranking, and reduced single-model variance by blending boosted, bagged, and pruned trees, we adopt it as our final production classifier.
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

# %%
final_model = stack_model
final_name  = "Meta-Classifier (Stacking: " + " + ".join(top3) + " -> LogReg)"
y_pred = final_model.predict(X_test)
y_prob = final_model.predict_proba(X_test)[:, 1]

metrics = {
    "model":     final_name,
    "accuracy":  accuracy_score(y_test, y_pred),
    "precision": precision_score(y_test, y_pred),
    "recall":    recall_score(y_test, y_pred),
    "f1":        f1_score(y_test, y_pred),
    "roc_auc":   roc_auc_score(y_test, y_prob),
    "pr_auc":    average_precision_score(y_test, y_prob),
}
print("Final model:", metrics["model"])
print(pd.Series({k: v for k, v in metrics.items() if k != "model"}).round(4).to_string())
print()
print(classification_report(y_test, y_pred, target_names=["Rejected", "Approved"], digits=4))

tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
print(f"TN={tn}  FP={fp}  FN={fn}  TP={tp}")
print(f"False Positive Rate (FPR): {fp / (fp + tn):.4f}  |  False Negative Rate (FNR): {fn / (fn + tp):.4f}")

# %%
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
plt.savefig(IMAGE_DIR / "09a_confusion_matrix.png", dpi=150, bbox_inches="tight")
plt.show()

# %%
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
plt.savefig(IMAGE_DIR / "09b_roc_pr_curves.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# **Evaluation Findings & Business Risk Interpretation:**
# - **Overall Accuracy & Error Profile:** Across 854 unseen applications, the stacking ensemble correctly classifies **843 applicants (98.71%)** with only **11 total errors**: **315 True Negatives** (97.5% of rejections caught), **528 True Positives** (99.4% of qualified approvals captured), **8 False Positives** (`FPR = 2.48%`), and **3 False Negatives** (`FNR = 0.56%`).
# - **Asymmetric Risk Balance:** At the default `0.50` threshold, recall (`0.9944`) slightly exceeds precision (`0.9851`), reflecting the 62.2% majority approval prior. In credit underwriting, approving 8 bad loans carries substantially higher financial exposure than rejecting 3 good applicants.
# - **Near-Ideal Ranking Power:** Both `ROC-AUC = 0.9989` and `PR-AUC = 0.9993` sit at the upper corner of their respective plots, proving that the model separates high-risk from low-risk applicants cleanly across the entire probability spectrum and supports custom risk-tier cutoffs (such as auto-approve, manual review, and auto-reject bands).
#
# ### 7.2 Error Analysis: Inspecting False Positives & Decision Boundary
#
# Because false positives represent direct credit default exposure, we audit all 8 wrongly approved test applicants (`actual = Rejected`, `predicted = Approved`), compare their median financial profile against correctly rejected applications (`TN`), and project all test errors onto the model's 3D and 2D approval probability surfaces over (`cibil_score`, `loan_term`).

# %%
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

# %%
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

# %%
# Evaluate stacking approval probabilities across a (cibil_score, loan_term) grid
cibil_grid = np.linspace(df["cibil_score"].min(), df["cibil_score"].max(), 35)
term_grid  = np.linspace(df["loan_term"].min(), df["loan_term"].max(), 19)
CC, TT     = np.meshgrid(cibil_grid, term_grid)

template = {
    col: X_train[col].mode().iloc[0] if col in cat_cols else float(X_train[col].median())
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
plt.savefig(IMAGE_DIR / "10_3d_decision_surface.png", dpi=150, bbox_inches="tight")
plt.show()

# %%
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
plt.savefig(IMAGE_DIR / "10_2d_decision_boundary.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# **Error Analysis Findings & Concrete Risk Mitigations:**
# Inspecting the 8 False Positives reveals **two distinct, actionable failure regimes** rather than random noise:
# 1. **High-CIBIL, High-Leverage Exceptions (3 of 8 cases: rows `2856`, `348`, `1950`):** These applicants have strong credit scores (`587–674`), causing the ensemble to assign `0.98–0.99` approval probability, yet all three request loans equal to **3.50× to 3.78× annual income** (well above the median rejected loan-to-income of `2.89×`) and two (`348`, `1950`) hold **zero residential assets**.
# 2. **Sub-550 CIBIL, Short-Term Loans (5 of 8 cases: rows `1475`, `2962`, `1174`, `254`, `3101`):** These applicants have weak credit scores (`346–546`) paired with **2-year or 4-year maturities**, which shifts the median False Positive profile sharply relative to True Negatives: median **`loan_term = 4.0 years`** vs. **`12.0 years`** for True Negatives, and median **`cibil_score = 520`** vs. **`433`** for True Negatives. Both the 3D surface and 2D contour plot show the approval plateau extending leftward into the low-CIBIL, short-term corner (`loan_term <= 4`), where these 5 false positives cluster.
# 3. **Threshold Calibration Implication:** Every False Positive received high model confidence (`0.73` to `0.99`, with 7 of 8 at `>= 0.90`). Raising the decision threshold slightly to `0.60–0.70` would therefore catch **zero** of these cases. Meaningful false-positive reduction requires **explicit ratio feature engineering** (`loan_to_income`, `total_assets_to_loan`) and **policy guardrails** routing sub-550 short-term applications and high-leverage (`> 3.5×` income) applications to manual underwriting review.
#
# ### 7.3 Feature Importance & Executive Summary Verification
#
# **Permutation Feature Importance** measures each feature's contribution to the trained pipeline's generalization score without retraining. For feature $j$, we randomly shuffle its values in `X_test` across $K = 10$ independent repeats to break its relationship with the target and record the mean drop in F1-score:
#
# $$\text{Importance}_j = s_{\text{base}} - \frac{1}{K} \sum_{k=1}^{K} s_{k, j}$$
#
# A larger positive drop indicates stronger model reliance on feature $j$ (including all interaction effects through the stacking ensemble); values near zero indicate minimal marginal impact.

# %%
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
plt.savefig(IMAGE_DIR / "11_feature_importance.png", dpi=150, bbox_inches="tight")
plt.show()

# %%
display(style_table(
    imp_df.sort_values("Mean F1 drop", ascending=False).round(4),
    caption="Permutation Feature Importance (Held-Out Test Set)",
    precision=4,
    gradient_cols=["Mean F1 drop"],
    cmap="Blues",
))

# %%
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

# %% [markdown]
# **Feature Importance Findings:**
# - **Credit Bureau Dominance:** Shuffling `cibil_score` collapses test F1 by **`0.3379 ± 0.0078`**, more than **8× larger** than the next predictor. While realistic for consumer credit scoring, this concentration creates an operational dependency: upstream bureau outages or stale credit scores will sharply degrade inference quality.
# - **Proof of Learned Interactions:** `loan_term` (`0.0405 ± 0.0041`), `loan_amount` (`0.0219 ± 0.0038`), and `income_annum` (`0.0155 ± 0.0028`) rank #2 through #4. Crucially, `loan_amount` and `income_annum` had near-zero univariate relevance in Section 3.4 ($r = +0.0161$ and $-0.0152$, $\text{MI} \le 0.0039$), confirming that the stacking tree ensemble actively uses them together to evaluate repayment affordability.
# - **Minimal Marginal Contribution of Demographics & Individual Assets:** `luxury_assets_value` (`0.0058`), `commercial_assets_value` (`0.0026`), `no_of_dependents` (`0.0016`), `bank_asset_value` (`0.0009`), `self_employed` (`0.0006`), `education` (`0.0004`), and `residential_assets_value` (`-0.0003 ± 0.0013`) contribute minimal individual F1 drop once core credit and affordability signals are present.
#
# ---
#
# ## 8. Deployment Export & Conclusions
#
# ### 8.1 Export Self-Contained Pipeline & Metadata
#
# We serialize one self-contained scikit-learn `Pipeline` (imputation, encoding, scaling, three tuned level-0 base learners, and the level-1 logistic meta-learner) via `joblib`. The FastAPI service on **AWS EC2** loads this artifact directly and scores raw JSON payloads with zero duplicated preprocessing code.
#
# | File | Purpose |
# |---|---|
# | `model/loan_pipeline.joblib` | Single `.predict()` / `.predict_proba()` deployment artifact |
# | `model/feature_order.json` | API schema contract defining exact input column ordering |
# | `model/metrics.json` | Final evaluation metrics exposed by the API `/health` endpoint |
# | `model/cv_results.csv` | Complete 5-fold CV benchmark table (including baseline and train scores) |
# | `model/model_comparison.csv` | Tuned models vs. stacking CV and held-out test comparison |
# | `model/requirements.txt` | Pinned library versions matching the training environment for EC2 |

# %%
joblib.dump(final_model, MODEL_DIR / "loan_pipeline.joblib")
with open(MODEL_DIR / "metrics.json", "w") as f:
    json.dump(
        {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in metrics.items()},
        f, indent=2,
    )
cv_results.to_csv(MODEL_DIR / "cv_results.csv")
cv_compare.join(test_compare, rsuffix=" (test)").to_csv(MODEL_DIR / "model_comparison.csv")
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

# %% [markdown]
# ### 8.2 API Smoke Test: Reload & Score Complete and Partial Payloads

# %%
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

# %% [markdown]
# **Smoke Test Verification:** Reloading `loan_pipeline.joblib` produces `Approved` (`P = 0.9930`) on the complete applicant payload and smoothly imputes the missing `bank_asset_value` field (`Approved`, `P = 0.9922`), confirming production resilience against partial JSON requests.
#
# ### 8.3 Conclusions, Limitations & Next Steps
#
# **Key Strengths**
# - **Leak-Free Production Pipeline:** Defensive imputation, encoding, scaling, three tuned base learners, and the stacking meta-learner live inside a single `3.79 MB` `.joblib` artifact, eliminating train/serve skew on AWS EC2.
# - **Consistent Top Performance:** Every tree-based model beats the majority-class baseline (`F1 = 0.7671`) by over `21` percentage points, and the stacking ensemble achieves top held-out performance across every metric (`Accuracy = 98.71%`, `Precision = 98.51%`, `Recall = 99.44%`, `F1 = 0.9897`, `ROC-AUC = 0.9989`, `PR-AUC = 0.9993`).
# - **Transparent Diagnostics:** Combining confusion-matrix error counts (`8` FP, `3` FN), 3D/2D decision boundary plots, and permutation importance (`cibil_score` F1 drop = `0.3379`) pinpoints both the model's primary underwriting logic and its exact edge-case failure modes.
#
# **Limitations**
# - **Credit-Score Concentration:** Heavy reliance on `cibil_score` (`0.3379` F1 drop vs. `0.0405` for the runner-up) makes production performance sensitive to bureau data availability and score freshness.
# - **High-Confidence False Positives:** All 8 test-set false positives scored between `0.73` and `0.99` (falling into sub-550 short-term loans and high loan-to-income exceptions), meaning simple probability threshold shifting alone cannot eliminate them without explicit ratio features or rule-based review triggers.
# - **Test Sample Size:** On an 854-row held-out test set, a single applicant changes accuracy by `0.0012`, so third-decimal differences among top models lie within sampling variability.
#
# **Recommended Next Steps**
# - **Domain Ratio Engineering:** Add explicit ratios (`loan_to_income`, `total_assets_to_loan`, estimated annual debt service to income) directly inside a custom scikit-learn transformer to help separate high-CIBIL, high-leverage rejections.
# - **Two-Stage Underwriting Policy:** Pair the model with business rules routing sub-550 short-term loans (`loan_term <= 4`) and high-leverage requests (`loan_to_income > 3.5`) to human review, alongside probability calibration (`CalibratedClassifierCV`).
# - **Fairness & Subgroup Monitoring:** Track approval-rate and false-positive-rate parity across `education` and `self_employed` cohorts in production logs, plus monitor input feature drift (especially `cibil_score` and missing-field rates) on EC2.
#
# ---
#
# ### 8.4 Appendix: Environment & File Manifest

# %%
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
