

from __future__ import annotations

import json
import math
import re
import shutil
import warnings
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

warnings.filterwarnings("ignore", category=UserWarning)

# -----------------------------------------------------------------------------
# 0. USER SETTINGS
# -----------------------------------------------------------------------------
SCRIPT_PATH = Path(__file__).resolve() if "__file__" in globals() else None
BASE_DIR = SCRIPT_PATH.parent if SCRIPT_PATH is not None else Path.cwd().resolve()
DATA_PATH = BASE_DIR / "Steel_industry_data.csv"  # Keep CSV beside this Python file or notebook.
OUTPUT_DIR = BASE_DIR / "OEL_outputs"
RANDOM_STATE = 42

# A missed peak is assumed to cost five times as much as a false alarm.
# The lab states that a missed peak is more costly, but does not give a ratio.
FN_COST = 5
FP_COST = 1

REGRESSION_TREE_DEPTHS = [3, 5, 8, 12]
CLASSIFICATION_TREE_DEPTHS = [3, 5, 8]
SVM_C_VALUES = [0.1, 1.0, 10.0]

# Features available before Usage_kWh / Load_Type is known.
NUMERIC_FEATURES = [
    "Lagging_Current_Reactive.Power_kVarh",
    "Leading_Current_Reactive_Power_kVarh",
    "Lagging_Current_Power_Factor",
    "Leading_Current_Power_Factor",
    "time_sin",
    "time_cos",
    "month_sin",
    "month_cos",
]
CATEGORICAL_FEATURES = ["WeekStatus", "Day_of_week"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


# -----------------------------------------------------------------------------
# 1. HELPER FUNCTIONS
# -----------------------------------------------------------------------------
def json_safe(value: Any) -> Any:
    """Convert NumPy/Pandas values into types that json.dump can serialize."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if value is pd.NaT:
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def make_preprocessor() -> ColumnTransformer:
    """Impute/scale numeric inputs and impute/one-hot encode categories."""
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_FEATURES),
            ("cat", categorical_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }


def classification_metrics(
    y_true: np.ndarray, probability_or_score: np.ndarray, threshold: float
) -> dict:
    """Calculate confusion-matrix metrics at a supplied score threshold."""
    y_pred = (np.asarray(probability_or_score) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    try:
        auc = roc_auc_score(y_true, probability_or_score)
    except ValueError:
        auc = float("nan")
    return {
        "threshold": float(threshold),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "F1": float(f1_score(y_true, y_pred, zero_division=0)),
        "Specificity": float(specificity),
        "ROC_AUC": float(auc),
        "weighted_cost": int(FN_COST * fn + FP_COST * fp),
    }


def select_cost_threshold(y_true: np.ndarray, probabilities: np.ndarray) -> tuple[float, dict]:
    """Choose threshold on validation data by minimizing FN_COST*FN + FP_COST*FP."""
    thresholds = np.linspace(0.05, 0.95, 91)
    candidates = [classification_metrics(y_true, probabilities, t) for t in thresholds]
    # On equal costs, prefer higher recall; if still tied, prefer the higher threshold.
    best = min(candidates, key=lambda row: (row["weighted_cost"], -row["Recall"], -row["threshold"]))
    return float(best["threshold"]), best


def get_feature_names(fitted_pipeline: Pipeline) -> list[str]:
    return list(fitted_pipeline.named_steps["preprocess"].get_feature_names_out())


def tree_importances(fitted_pipeline: Pipeline, top_n: int = 12) -> list[dict]:
    names = get_feature_names(fitted_pipeline)
    values = fitted_pipeline.named_steps["model"].feature_importances_
    order = np.argsort(values)[::-1][:top_n]
    return [
        {"feature": str(names[i]), "importance": float(values[i])}
        for i in order
        if values[i] > 0
    ]


def coefficient_importances(fitted_pipeline: Pipeline, top_n: int = 12) -> list[dict]:
    names = get_feature_names(fitted_pipeline)
    coef = np.asarray(fitted_pipeline.named_steps["model"].coef_).ravel()
    order = np.argsort(np.abs(coef))[::-1][:top_n]
    return [
        {"feature": str(names[i]), "coefficient": float(coef[i]), "absolute_coefficient": float(abs(coef[i]))}
        for i in order
    ]


def top_feature_agreement(tree_rows: list[dict], coefficient_rows: list[dict], top_n: int = 10) -> dict:
    """Compare exact encoded feature names in the top tree/linear rankings."""
    tree_names = [row["feature"] for row in tree_rows[:top_n]]
    coefficient_names = [row["feature"] for row in coefficient_rows[:top_n]]
    shared = sorted(set(tree_names).intersection(coefficient_names))
    union = set(tree_names).union(coefficient_names)
    return {
        "tree_top_features": tree_names,
        "other_model_top_features": coefficient_names,
        "shared_top_features": shared,
        "jaccard_overlap": (len(shared) / len(union)) if union else 0.0,
        "interpretation": (
            "There is some agreement because the models rank shared features highly."
            if shared else
            "The top-feature lists do not overlap strongly; the models may capture different patterns."
        ),
    }


def positive_probability(candidate: dict, X: pd.DataFrame) -> np.ndarray:
    """Return positive-class probabilities for LR/DT or calibrated SVM."""
    if candidate["kind"] == "svm":
        decision_scores = candidate["pipeline"].decision_function(X)
        return candidate["calibrator"].predict_proba(decision_scores.reshape(-1, 1))[:, 1]
    return candidate["pipeline"].predict_proba(X)[:, 1]


def print_section(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def save_required_results(payload: dict) -> None:
    """Save results.json using the exact top-level structure requested for the OEL."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "results.json"
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(json_safe(payload), file, indent=4, ensure_ascii=False)


# -----------------------------------------------------------------------------
# 2. READ REGISTRATION NUMBER AND DATA
# -----------------------------------------------------------------------------
print_section("STEEL PLANT ELECTRICITY DEMAND — OPEN ENDED LAB")
registration_number = input("Enter your complete registration number: ").strip()
digits = "".join(re.findall(r"\d", registration_number))
if len(digits) < 2:
    raise ValueError("Registration number must contain at least two digits.")

D = int(digits[-2:])
L = int(digits[-1])
assigned_threshold = round(0.30 + 0.05 * L, 2)
assigned_kernel = "poly" if L % 2 == 0 else "rbf"

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Cannot find {DATA_PATH.resolve()}. Put Steel_industry_data.csv beside solution.py "
        "or update DATA_PATH at the top of the script."
    )

raw_df = pd.read_csv(DATA_PATH)
raw_shape = list(raw_df.shape)
raw_columns = list(raw_df.columns)

required_columns = [
    "date",
    "Usage_kWh",
    "Lagging_Current_Reactive.Power_kVarh",
    "Leading_Current_Reactive_Power_kVarh",
    "CO2(tCO2)",
    "Lagging_Current_Power_Factor",
    "Leading_Current_Power_Factor",
    "NSM",
    "WeekStatus",
    "Day_of_week",
    "Load_Type",
]
missing_columns = [c for c in required_columns if c not in raw_df.columns]
if missing_columns:
    raise ValueError(f"Dataset is missing required columns: {missing_columns}")

# IMPORTANT: assign interval_id immediately, before data cleaning.
# The supplied CSV is already in time order. Keep this order because each day's
# 00:00 record is stored after 23:45 but carries that same day's date label.
raw_df["interval_id"] = np.arange(1, len(raw_df) + 1)

# Personal rows are identified from the original row position before cleaning.
raw_personal_mask = raw_df["interval_id"] % 2500 == D
raw_personal_ids_before_cleaning = raw_df.loc[raw_personal_mask, "interval_id"].astype(int).tolist()

# -----------------------------------------------------------------------------
# 3. CLEANING AND DATA QUALITY CHECKS
# -----------------------------------------------------------------------------
df = raw_df.copy()

# Parse date text in the stated day/month/year format. Do not sort by this parsed
# column: the daily 00:00 row would move to the beginning of its date block.
date_raw = df["date"].astype(str).copy()
df["date_parsed"] = pd.to_datetime(
    date_raw, format="%d/%m/%Y %H:%M", errors="coerce"
)

# Normalize text labels and convert numeric fields safely.
for col in ["WeekStatus", "Day_of_week", "Load_Type"]:
    df[col] = df[col].astype("string").str.strip()

df["WeekStatus"] = df["WeekStatus"].str.title()
df["Day_of_week"] = df["Day_of_week"].str.title()
df["Load_Type"] = df["Load_Type"].str.replace(r"\s+", "_", regex=True).str.title()
# Restore the canonical class labels after title-casing.
df["Load_Type"] = df["Load_Type"].replace(
    {"Light_Load": "Light_Load", "Medium_Load": "Medium_Load", "Maximum_Load": "Maximum_Load"}
)

numeric_raw_columns = [
    "Usage_kWh",
    "Lagging_Current_Reactive.Power_kVarh",
    "Leading_Current_Reactive_Power_kVarh",
    "CO2(tCO2)",
    "Lagging_Current_Power_Factor",
    "Leading_Current_Power_Factor",
    "NSM",
]
for col in numeric_raw_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Count exact duplicates using original columns (interval_id would make every row unique).
exact_duplicate_mask = df.duplicated(subset=raw_columns, keep="first")
exact_duplicates_removed = int(exact_duplicate_mask.sum())
if exact_duplicates_removed:
    df = df.loc[~exact_duplicate_mask].copy()

# A duplicate timestamp is also reported. The source has unique dates/times.
duplicate_timestamp_count = int(df["date_parsed"].duplicated(keep="first").sum())

# Create binary classification label: 1 = Maximum_Load, 0 = all other load types.
df["is_peak"] = np.where(
    df["Load_Type"].eq("Maximum_Load"), 1,
    np.where(df["Load_Type"].notna(), 0, np.nan)
)

# Derived cyclical time/calendar features. NSM describes time of day; parsed date
# supplies month. Missing parsed months are safely imputed inside the pipeline.
seconds = df["NSM"].astype(float)
df["time_sin"] = np.sin(2 * np.pi * seconds / 86400.0)
df["time_cos"] = np.cos(2 * np.pi * seconds / 86400.0)
month_number = df["date_parsed"].dt.month.astype(float)
df["month_sin"] = np.sin(2 * np.pi * (month_number - 1) / 12.0)
df["month_cos"] = np.cos(2 * np.pi * (month_number - 1) / 12.0)

# Identify potential IQR outliers for reporting only. Do not delete them blindly:
# high consumption/reactive-power readings may be genuine operating peaks.
outlier_counts = {}
for col in numeric_raw_columns:
    values = df[col].dropna()
    if len(values):
        q1, q3 = values.quantile([0.25, 0.75])
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        outlier_counts[col] = int(((values < low) | (values > high)).sum())

physical_checks = {
    "negative_Usage_kWh": int((df["Usage_kWh"] < 0).sum()),
    "negative_reactive_power_rows": int(
        ((df["Lagging_Current_Reactive.Power_kVarh"] < 0)
         | (df["Leading_Current_Reactive_Power_kVarh"] < 0)).sum()
    ),
    "power_factor_outside_0_100_rows": int(
        ((df["Lagging_Current_Power_Factor"] < 0)
         | (df["Lagging_Current_Power_Factor"] > 100)
         | (df["Leading_Current_Power_Factor"] < 0)
         | (df["Leading_Current_Power_Factor"] > 100)).sum()
    ),
    "NSM_outside_day_rows": int(((df["NSM"] < 0) | (df["NSM"] >= 86400)).sum()),
}

# Date/sequence diagnostics. This confirms why raw chronological row order is kept.
date_parse_failures = int(df["date_parsed"].isna().sum())
datetime_monotonic = bool(df["date_parsed"].is_monotonic_increasing)
weekday_mismatches = int(
    (df["date_parsed"].dt.day_name().fillna("") != df["Day_of_week"].fillna("")).sum()
)
weekstatus_expected = np.where(df["date_parsed"].dt.day_of_week >= 5, "Weekend", "Weekday")
weekstatus_mismatches = int(
    (pd.Series(weekstatus_expected, index=df.index).where(df["date_parsed"].notna(), "")
     != df["WeekStatus"].fillna("")).sum()
)

# Preserve source date text separately for audit/output, while retaining parsed date.
df["date_original"] = date_raw.loc[df.index]
# Keep a clean, readable date column in the CSV output; date_parsed is machine-readable.
df["date"] = df["date_original"]

cleaned_shape = list(df.shape)
cleaned_df = df.copy()

# Save cleaned dataset now, including interval_id and the new binary target.
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR = OUTPUT_DIR / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
cleaned_df.to_csv(OUTPUT_DIR / "cleaned_data.csv", index=False)

# Write an initial results.json now, before modelling starts. If a later step
# fails, the required JSON file will still exist and show which fields were
# completed. The script overwrites this checkpoint with final values at the end.
required_results = {
    "reg_no": registration_number,
    "random_state": RANDOM_STATE,
    "rows_before_cleaning": int(raw_shape[0]),
    "rows_after_cleaning": int(cleaned_shape[0]),
    "split_sizes": {"train": None, "validation": None, "test": None},
    "features_regression": list(ALL_FEATURES),
    "features_classification": list(ALL_FEATURES),
    "regression_models": [
        "LinearRegression",
        "Ridge(alpha=1.0)",
        "DecisionTreeRegressor",
    ],
    "assigned_threshold": float(assigned_threshold),
    "own_threshold": None,
    "svm_kernel": assigned_kernel,
    "svm_C_values_tried": [],
    "tree_max_depth_values_tried": [],
    "tree_best_max_depth": None,
}
save_required_results(required_results)

# -----------------------------------------------------------------------------
# 4. EXPLORATORY DATA ANALYSIS — SAVE AT LEAST FOUR PLOTS
# -----------------------------------------------------------------------------
plt.figure(figsize=(12, 4))
daily_mean = cleaned_df.groupby(cleaned_df["date_parsed"].dt.date)["Usage_kWh"].mean()
plt.plot(range(len(daily_mean)), daily_mean.values, linewidth=1)
plt.title("Daily Average Electricity Usage (2018)")
plt.xlabel("Day in dataset order")
plt.ylabel("Average Usage (kWh per 15-minute interval)")
plt.grid(alpha=0.25)
plt.tight_layout()
plt.savefig(PLOTS_DIR / "01_daily_usage_trend.png", dpi=160)
plt.close()

plt.figure(figsize=(9, 4))
valid_nsm = cleaned_df.dropna(subset=["NSM", "Usage_kWh"]).copy()
valid_nsm["hour_of_day"] = (valid_nsm["NSM"] // 3600).astype(int)
hour_mean = valid_nsm.groupby("hour_of_day")["Usage_kWh"].mean()
plt.plot(hour_mean.index, hour_mean.values, marker="o")
plt.xticks(range(0, 24, 2))
plt.title("Average Electricity Usage by Hour of Day")
plt.xlabel("Hour of day")
plt.ylabel("Average Usage (kWh)")
plt.grid(alpha=0.25)
plt.tight_layout()
plt.savefig(PLOTS_DIR / "02_average_usage_by_hour.png", dpi=160)
plt.close()

plt.figure(figsize=(8, 4))
load_order = ["Light_Load", "Medium_Load", "Maximum_Load"]
box_data = [
    cleaned_df.loc[cleaned_df["Load_Type"] == label, "Usage_kWh"].dropna().values
    for label in load_order
]
plt.boxplot(box_data, tick_labels=load_order, showfliers=False)
plt.title("Usage Distribution by Load Type")
plt.xlabel("Load Type")
plt.ylabel("Usage (kWh)")
plt.tight_layout()
plt.savefig(PLOTS_DIR / "03_usage_by_load_type.png", dpi=160)
plt.close()

plt.figure(figsize=(7, 4))
load_counts = cleaned_df["Load_Type"].value_counts().reindex(load_order)
plt.bar(load_counts.index, load_counts.values)
plt.title("Number of Records in Each Load Category")
plt.xlabel("Load Type")
plt.ylabel("Number of 15-minute records")
plt.xticks(rotation=10)
plt.tight_layout()
plt.savefig(PLOTS_DIR / "04_load_type_distribution.png", dpi=160)
plt.close()

corr_columns = [
    "Usage_kWh",
    "Lagging_Current_Reactive.Power_kVarh",
    "Leading_Current_Reactive_Power_kVarh",
    "Lagging_Current_Power_Factor",
    "Leading_Current_Power_Factor",
    "NSM",
]
correlation = cleaned_df[corr_columns].corr(numeric_only=True)
plt.figure(figsize=(9, 7))
image = plt.imshow(correlation.values, aspect="auto", vmin=-1, vmax=1)
plt.colorbar(image, label="Correlation")
plt.xticks(range(len(corr_columns)), corr_columns, rotation=55, ha="right")
plt.yticks(range(len(corr_columns)), corr_columns)
plt.title("Correlation Heatmap of Numeric Measurements")
plt.tight_layout()
plt.savefig(PLOTS_DIR / "05_correlation_heatmap.png", dpi=160)
plt.close()

# -----------------------------------------------------------------------------
# 5. PERSONAL HOLDOUT + CHRONOLOGICAL TRAIN / VALIDATION / TEST SPLIT
# -----------------------------------------------------------------------------
personal_mask = cleaned_df["interval_id"] % 2500 == D
personal_df = cleaned_df.loc[personal_mask].copy()
model_df = cleaned_df.loc[~personal_mask].copy()

# Keep row order by interval_id. Do NOT sort by date_parsed because of the daily
# 00:00 label convention described above.
model_df = model_df.sort_values("interval_id", kind="stable").reset_index(drop=True)

# Each task requires its own target. Missing target rows are excluded from that task.
regression_df = model_df.dropna(subset=["Usage_kWh"]).copy()
classification_df = model_df.dropna(subset=["is_peak"]).copy()


def chronological_split(frame: pd.DataFrame):
    n = len(frame)
    train_end = int(n * 0.70)
    validation_end = int(n * 0.85)
    train = frame.iloc[:train_end].copy()
    validation = frame.iloc[train_end:validation_end].copy()
    test = frame.iloc[validation_end:].copy()
    return train, validation, test


reg_train, reg_val, reg_test = chronological_split(regression_df)
clf_train, clf_val, clf_test = chronological_split(classification_df)

if len(personal_df) == 0:
    raise ValueError(
        f"No personal test records found for D={D}. Check the registration number and dataset."
    )
if clf_train["is_peak"].nunique() < 2 or clf_val["is_peak"].nunique() < 2:
    raise ValueError("Training and validation splits must contain both peak and non-peak classes.")

X_reg_train, y_reg_train = reg_train[ALL_FEATURES], reg_train["Usage_kWh"].to_numpy()
X_reg_val, y_reg_val = reg_val[ALL_FEATURES], reg_val["Usage_kWh"].to_numpy()
X_reg_test, y_reg_test = reg_test[ALL_FEATURES], reg_test["Usage_kWh"].to_numpy()

X_clf_train, y_clf_train = clf_train[ALL_FEATURES], clf_train["is_peak"].astype(int).to_numpy()
X_clf_val, y_clf_val = clf_val[ALL_FEATURES], clf_val["is_peak"].astype(int).to_numpy()
X_clf_test, y_clf_test = clf_test[ALL_FEATURES], clf_test["is_peak"].astype(int).to_numpy()

required_results["split_sizes"] = {
    "train": int(len(reg_train)),
    "validation": int(len(reg_val)),
    "test": int(len(reg_test)),
}
save_required_results(required_results)

# -----------------------------------------------------------------------------
# 6. REGRESSION — LINEAR, RIDGE, AND DECISION TREE DEPTH CHECK
# -----------------------------------------------------------------------------
print_section("REGRESSION MODEL TRAINING")
regression_candidates = []
regression_pipelines = {}

regression_models = {
    "LinearRegression": LinearRegression(),
    "Ridge_alpha_1": Ridge(alpha=1.0),
}

for model_name, estimator in regression_models.items():
    pipeline = Pipeline(
        steps=[("preprocess", make_preprocessor()), ("model", estimator)]
    )
    pipeline.fit(X_reg_train, y_reg_train)
    train_pred = pipeline.predict(X_reg_train)
    val_pred = pipeline.predict(X_reg_val)
    test_pred = pipeline.predict(X_reg_test)
    row = {
        "model": model_name,
        "train": regression_metrics(y_reg_train, train_pred),
        "validation": regression_metrics(y_reg_val, val_pred),
        "test": regression_metrics(y_reg_test, test_pred),
        "max_depth": None,
    }
    regression_candidates.append(row)
    regression_pipelines[model_name] = pipeline
    print(
        f"{model_name:22s} | val RMSE={row['validation']['RMSE']:.4f} "
        f"| test RMSE={row['test']['RMSE']:.4f} | test R2={row['test']['R2']:.4f}"
    )

regression_tree_candidates = []
for depth in REGRESSION_TREE_DEPTHS:
    pipeline = Pipeline(
        steps=[
            ("preprocess", make_preprocessor()),
            ("model", DecisionTreeRegressor(max_depth=depth, random_state=RANDOM_STATE)),
        ]
    )
    pipeline.fit(X_reg_train, y_reg_train)
    train_pred = pipeline.predict(X_reg_train)
    val_pred = pipeline.predict(X_reg_val)
    test_pred = pipeline.predict(X_reg_test)
    row = {
        "model": f"DecisionTreeRegressor_depth_{depth}",
        "train": regression_metrics(y_reg_train, train_pred),
        "validation": regression_metrics(y_reg_val, val_pred),
        "test": regression_metrics(y_reg_test, test_pred),
        "max_depth": depth,
    }
    regression_candidates.append(row)
    regression_tree_candidates.append(row)
    regression_pipelines[row["model"]] = pipeline
    print(
        f"{row['model']:30s} | train RMSE={row['train']['RMSE']:.4f} "
        f"| val RMSE={row['validation']['RMSE']:.4f} "
        f"| test RMSE={row['test']['RMSE']:.4f}"
    )

best_regression_row = min(regression_candidates, key=lambda row: row["validation"]["RMSE"])
best_regression_name = best_regression_row["model"]
best_regression_pipeline = regression_pipelines[best_regression_name]
best_regression_test_predictions = best_regression_pipeline.predict(X_reg_test)

# Select the best validation Decision Tree Regressor separately for the required
# Decision Tree feature-importance analysis, even if another model wins overall.
best_regression_tree_row = min(
    regression_tree_candidates, key=lambda row: row["validation"]["RMSE"]
)
best_regression_tree_pipeline = regression_pipelines[best_regression_tree_row["model"]]
regression_tree_feature_importance = tree_importances(best_regression_tree_pipeline)
linear_coefficient_importance = coefficient_importances(
    regression_pipelines["LinearRegression"]
)

# Overfitting diagnostic: compare training and validation error for each tree depth.
regression_overfit_check = [
    {
        "max_depth": row["max_depth"],
        "train_RMSE": row["train"]["RMSE"],
        "validation_RMSE": row["validation"]["RMSE"],
        "gap_validation_minus_train": row["validation"]["RMSE"] - row["train"]["RMSE"],
    }
    for row in regression_tree_candidates
]

# Plot test predictions for the selected regression model.
plt.figure(figsize=(6, 6))
plt.scatter(y_reg_test, best_regression_test_predictions, alpha=0.35, s=12)
line_min = float(min(np.min(y_reg_test), np.min(best_regression_test_predictions)))
line_max = float(max(np.max(y_reg_test), np.max(best_regression_test_predictions)))
plt.plot([line_min, line_max], [line_min, line_max], linestyle="--")
plt.title(f"Actual vs Predicted Usage — {best_regression_name}")
plt.xlabel("Actual Usage_kWh")
plt.ylabel("Predicted Usage_kWh")
plt.tight_layout()
plt.savefig(PLOTS_DIR / "06_regression_actual_vs_predicted.png", dpi=160)
plt.close()

# -----------------------------------------------------------------------------
# 7. CLASSIFICATION — LOGISTIC REGRESSION, DEPTH-LIMITED TREE, ASSIGNED SVM
# -----------------------------------------------------------------------------
print_section("CLASSIFICATION MODEL TRAINING")
classification_candidates = []

# 7A. Logistic Regression
logistic_pipeline = Pipeline(
    steps=[
        ("preprocess", make_preprocessor()),
        ("model", LogisticRegression(max_iter=2000, C=1.0, random_state=RANDOM_STATE)),
    ]
)
logistic_pipeline.fit(X_clf_train, y_clf_train)
logistic_val_probability = logistic_pipeline.predict_proba(X_clf_val)[:, 1]
logistic_threshold, logistic_val_threshold_metrics = select_cost_threshold(
    y_clf_val, logistic_val_probability
)
logistic_test_probability = logistic_pipeline.predict_proba(X_clf_test)[:, 1]
logistic_test_metrics = classification_metrics(
    y_clf_test, logistic_test_probability, logistic_threshold
)
logistic_candidate = {
    "name": "LogisticRegression",
    "kind": "probability",
    "pipeline": logistic_pipeline,
    "calibrator": None,
    "threshold": logistic_threshold,
    "validation_cost": logistic_val_threshold_metrics["weighted_cost"],
    "validation_threshold_metrics": logistic_val_threshold_metrics,
    "test_probability": logistic_test_probability,
    "test_metrics": logistic_test_metrics,
}
classification_candidates.append(logistic_candidate)
print(
    f"Logistic Regression | kernel=n/a | chosen threshold={logistic_threshold:.2f} "
    f"| test recall={logistic_test_metrics['Recall']:.3f} "
    f"| test precision={logistic_test_metrics['Precision']:.3f}"
)

# 7B. Depth-limited Decision Tree Classifiers
classification_tree_candidates = []
for depth in CLASSIFICATION_TREE_DEPTHS:
    pipeline = Pipeline(
        steps=[
            ("preprocess", make_preprocessor()),
            ("model", DecisionTreeClassifier(max_depth=depth, random_state=RANDOM_STATE)),
        ]
    )
    pipeline.fit(X_clf_train, y_clf_train)
    val_probability = pipeline.predict_proba(X_clf_val)[:, 1]
    threshold, val_threshold_metrics = select_cost_threshold(y_clf_val, val_probability)
    test_probability = pipeline.predict_proba(X_clf_test)[:, 1]
    test_metrics = classification_metrics(y_clf_test, test_probability, threshold)
    name = f"DecisionTreeClassifier_depth_{depth}"
    candidate = {
        "name": name,
        "kind": "probability",
        "pipeline": pipeline,
        "calibrator": None,
        "threshold": threshold,
        "validation_cost": val_threshold_metrics["weighted_cost"],
        "validation_threshold_metrics": val_threshold_metrics,
        "test_probability": test_probability,
        "test_metrics": test_metrics,
        "max_depth": depth,
    }
    classification_candidates.append(candidate)
    classification_tree_candidates.append(candidate)
    print(
        f"{name:32s} | threshold={threshold:.2f} "
        f"| test recall={test_metrics['Recall']:.3f} "
        f"| test precision={test_metrics['Precision']:.3f}"
    )

best_classification_tree = min(
    classification_tree_candidates, key=lambda item: item["validation_cost"]
)
classification_tree_feature_importance = tree_importances(
    best_classification_tree["pipeline"]
)
logistic_coefficient_importance = coefficient_importances(logistic_pipeline)

# Directly compare the decision-tree rankings with linear/logistic model rankings.
regression_feature_agreement = top_feature_agreement(
    regression_tree_feature_importance, linear_coefficient_importance
)
classification_feature_agreement = top_feature_agreement(
    classification_tree_feature_importance, logistic_coefficient_importance
)

# 7C. SVM with registration-number-assigned kernel only.
# The SVM decision function is calibrated with a one-dimensional LogisticRegression
# (Platt-style sigmoid mapping) using validation scores, so it can produce the
# probability column required for individual_predictions.csv.
svm_rows = []
svm_candidates = []
for c_value in SVM_C_VALUES:
    svm_pipeline = Pipeline(
        steps=[
            ("preprocess", make_preprocessor()),
            (
                "model",
                SVC(
                    kernel=assigned_kernel,
                    C=c_value,
                    degree=3,
                    gamma="scale",
                    decision_function_shape="ovr",
                ),
            ),
        ]
    )
    svm_pipeline.fit(X_clf_train, y_clf_train)
    train_scores = svm_pipeline.decision_function(X_clf_train)
    val_scores = svm_pipeline.decision_function(X_clf_val)

    calibrator = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    calibrator.fit(val_scores.reshape(-1, 1), y_clf_val)
    val_probability = calibrator.predict_proba(val_scores.reshape(-1, 1))[:, 1]
    threshold, val_threshold_metrics = select_cost_threshold(y_clf_val, val_probability)

    test_scores = svm_pipeline.decision_function(X_clf_test)
    test_probability = calibrator.predict_proba(test_scores.reshape(-1, 1))[:, 1]
    test_metrics = classification_metrics(y_clf_test, test_probability, threshold)

    model = svm_pipeline.named_steps["model"]
    support_vectors = int(np.sum(model.n_support_))
    train_accuracy = float(accuracy_score(y_clf_train, (train_scores >= 0).astype(int)))
    name = f"SVM_{assigned_kernel}_C_{c_value:g}"
    candidate = {
        "name": name,
        "kind": "svm",
        "pipeline": svm_pipeline,
        "calibrator": calibrator,
        "threshold": threshold,
        "validation_cost": val_threshold_metrics["weighted_cost"],
        "validation_threshold_metrics": val_threshold_metrics,
        "test_probability": test_probability,
        "test_metrics": test_metrics,
        "C": c_value,
        "kernel": assigned_kernel,
        "degree": 3 if assigned_kernel == "poly" else None,
        "support_vectors": support_vectors,
        "support_vector_fraction": support_vectors / len(y_clf_train),
        "train_accuracy_at_zero_margin": train_accuracy,
    }
    classification_candidates.append(candidate)
    svm_candidates.append(candidate)
    svm_rows.append(
        {
            "model": name,
            "kernel": assigned_kernel,
            "C": c_value,
            "support_vectors": support_vectors,
            "support_vector_fraction": support_vectors / len(y_clf_train),
            "train_accuracy_at_zero_margin": train_accuracy,
            "validation_threshold": threshold,
            "validation_weighted_cost": val_threshold_metrics["weighted_cost"],
            "test": test_metrics,
        }
    )
    print(
        f"{name:25s} | support vectors={support_vectors:5d} "
        f"| test recall={test_metrics['Recall']:.3f} "
        f"| test precision={test_metrics['Precision']:.3f} "
        f"| test AUC={test_metrics['ROC_AUC']:.3f}"
    )

best_svm_candidate = min(svm_candidates, key=lambda item: item["validation_cost"])

# Select the operational classification model using validation weighted cost only.
# If costs tie, prefer a simpler/interpretable model (LR before DT before SVM).
priority = {"LogisticRegression": 0}
for candidate in classification_candidates:
    if candidate["name"].startswith("DecisionTreeClassifier"):
        priority[candidate["name"]] = 1
    elif candidate["kind"] == "svm":
        priority[candidate["name"]] = 2
best_classifier = min(
    classification_candidates,
    key=lambda item: (item["validation_cost"], priority.get(item["name"], 9)),
)

# Build classifier comparison results for all candidates, with thresholds selected
# on validation and metrics reported on the final chronological test set.
classification_comparison = []
for candidate in classification_candidates:
    classification_comparison.append(
        {
            "model": candidate["name"],
            "validation_threshold": candidate["threshold"],
            "validation_weighted_cost": candidate["validation_cost"],
            "test": candidate["test_metrics"],
            "C": candidate.get("C"),
            "kernel": candidate.get("kernel"),
            "max_depth": candidate.get("max_depth"),
            "support_vectors": candidate.get("support_vectors"),
        }
    )

# Logistic Regression's requested metrics at the validation-selected threshold.
logistic_metrics_at_05 = classification_metrics(y_clf_test, logistic_test_probability, 0.50)

# -----------------------------------------------------------------------------
# 8. INDIVIDUAL PREDICTIONS — PERSONAL ROWS NEVER USED FOR FITTING
# -----------------------------------------------------------------------------
print_section("PERSONAL HOLDOUT PREDICTIONS")
X_personal = personal_df[ALL_FEATURES]

personal_usage_predictions = best_regression_pipeline.predict(X_personal)
personal_peak_probabilities = positive_probability(best_classifier, X_personal)
personal_peak_labels = (personal_peak_probabilities >= best_classifier["threshold"]).astype(int)

individual_predictions = pd.DataFrame(
    {
        "interval_id": personal_df["interval_id"].astype(int).to_numpy(),
        "date": personal_df["date_original"].astype(str).to_numpy(),
        "pred_Usage_kWh": personal_usage_predictions,
        "pred_peak_prob": personal_peak_probabilities,
        "pred_peak_label": personal_peak_labels,
    }
)
individual_predictions["pred_Usage_kWh"] = individual_predictions["pred_Usage_kWh"].round(4)
individual_predictions["pred_peak_prob"] = individual_predictions["pred_peak_prob"].round(6)
individual_predictions.to_csv(OUTPUT_DIR / "individual_predictions.csv", index=False)

# Since the personal rows have known labels in the supplied historical dataset,
# evaluate them after prediction. They were not used to fit/tune any model.
personal_threshold_assigned_metrics = None
personal_threshold_own_metrics = None
if personal_df["is_peak"].notna().all():
    personal_y_true = personal_df["is_peak"].astype(int).to_numpy()
    personal_threshold_assigned_metrics = classification_metrics(
        personal_y_true, personal_peak_probabilities, assigned_threshold
    )
    personal_threshold_own_metrics = classification_metrics(
        personal_y_true, personal_peak_probabilities, best_classifier["threshold"]
    )

# -----------------------------------------------------------------------------
# 9. TEST ROC + CONFUSION MATRIX PLOTS FOR THE SELECTED CLASSIFIER
# -----------------------------------------------------------------------------
selected_test_probability = best_classifier["test_probability"]
selected_test_threshold = best_classifier["threshold"]
selected_test_metrics = best_classifier["test_metrics"]
selected_test_prediction = (selected_test_probability >= selected_test_threshold).astype(int)

fpr, tpr, _ = roc_curve(y_clf_test, selected_test_probability)
plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, label=f"{best_classifier['name']} (AUC={selected_test_metrics['ROC_AUC']:.3f})")
plt.plot([0, 1], [0, 1], linestyle="--", label="Random classifier")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate / Recall")
plt.title("ROC Curve — Selected Peak-Demand Classifier")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()
plt.savefig(PLOTS_DIR / "07_selected_classifier_roc.png", dpi=160)
plt.close()

cm = confusion_matrix(y_clf_test, selected_test_prediction, labels=[0, 1])
plt.figure(figsize=(5, 4))
plt.imshow(cm)
plt.title(f"Confusion Matrix — {best_classifier['name']}")
plt.xlabel("Predicted label")
plt.ylabel("Actual label")
plt.xticks([0, 1], ["Not peak", "Peak"])
plt.yticks([0, 1], ["Not peak", "Peak"])
for (i, j), value in np.ndenumerate(cm):
    plt.text(j, i, str(value), ha="center", va="center")
plt.colorbar(label="Records")
plt.tight_layout()
plt.savefig(PLOTS_DIR / "08_selected_classifier_confusion_matrix.png", dpi=160)
plt.close()

# -----------------------------------------------------------------------------
# 10. FINAL REQUIRED JSON
# -----------------------------------------------------------------------------
# This structure follows the OEL results.json template provided for submission.
required_results.update({
    "reg_no": registration_number,
    "random_state": RANDOM_STATE,
    "rows_before_cleaning": int(raw_shape[0]),
    "rows_after_cleaning": int(cleaned_shape[0]),
    "split_sizes": {
        "train": int(len(reg_train)),
        "validation": int(len(reg_val)),
        "test": int(len(reg_test)),
    },
    "features_regression": list(ALL_FEATURES),
    "features_classification": list(ALL_FEATURES),
    "regression_models": [
        "LinearRegression",
        "Ridge(alpha=1.0)",
        "DecisionTreeRegressor",
    ],
    "assigned_threshold": float(assigned_threshold),
    "own_threshold": float(best_classifier["threshold"]),
    "svm_kernel": assigned_kernel,
    "svm_C_values_tried": [float(value) for value in SVM_C_VALUES],
    "tree_max_depth_values_tried": [int(value) for value in REGRESSION_TREE_DEPTHS],
    "tree_best_max_depth": int(best_regression_tree_row["max_depth"]),
})
save_required_results(required_results)

# Include the exact code used in the generated submission folder.
try:
    source_path = SCRIPT_PATH or (BASE_DIR / "solution.py")
    shutil.copy2(source_path, OUTPUT_DIR / "solution.py")
except OSError as copy_error:
    print(f"Warning: could not copy solution.py into output folder: {copy_error}")

# -----------------------------------------------------------------------------
# 11. FINAL CONSOLE SUMMARY
# -----------------------------------------------------------------------------
print_section("FINAL SUMMARY")
print(f"Registration number: {registration_number}")
print(f"D={D} | L={L} | SVM kernel={assigned_kernel} | assigned threshold={assigned_threshold:.2f}")
print(f"Raw shape: {raw_shape} | Cleaned shape: {cleaned_shape}")
print(f"Personal holdout records: {len(personal_df)}")
print(
    f"Regression winner: {best_regression_name} "
    f"(test MAE={best_regression_row['test']['MAE']:.4f}, "
    f"RMSE={best_regression_row['test']['RMSE']:.4f}, "
    f"R2={best_regression_row['test']['R2']:.4f})"
)
print(
    f"Classification winner: {best_classifier['name']} "
    f"(threshold={best_classifier['threshold']:.2f}, "
    f"test recall={best_classifier['test_metrics']['Recall']:.4f}, "
    f"test precision={best_classifier['test_metrics']['Precision']:.4f}, "
    f"test AUC={best_classifier['test_metrics']['ROC_AUC']:.4f})"
)
print("\nLogistic Regression test metrics at its validation-selected threshold:")
print(json.dumps(json_safe(logistic_test_metrics), indent=2))
print("\nSVM C comparison (inspect support vectors, recall, precision, and AUC):")
for svm_row in svm_rows:
    print(
        f"C={svm_row['C']:>4}: support_vectors={svm_row['support_vectors']}, "
        f"recall={svm_row['test']['Recall']:.3f}, "
        f"precision={svm_row['test']['Precision']:.3f}, "
        f"AUC={svm_row['test']['ROC_AUC']:.3f}"
    )
if personal_threshold_assigned_metrics is not None:
    print(
        "Personal holdout at assigned threshold: "
        f"Recall={personal_threshold_assigned_metrics['Recall']:.4f}, "
        f"Precision={personal_threshold_assigned_metrics['Precision']:.4f}"
    )
    print(
        "Personal holdout at own threshold: "
        f"Recall={personal_threshold_own_metrics['Recall']:.4f}, "
        f"Precision={personal_threshold_own_metrics['Precision']:.4f}"
    )
print("\nFiles saved in:", OUTPUT_DIR.resolve())
print(" - cleaned_data.csv")
print(" - individual_predictions.csv")
print(" - results.json")
print(" - solution.py (copy of the code used)")
print(" - plots/ (8 PNG visualizations)")
print("\nImportant: results.json contains the required submission summary fields. Use the terminal output and plots for model metrics.")
