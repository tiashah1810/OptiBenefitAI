import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OrdinalEncoder

df = pd.read_csv("data/employees_features.csv")
target = "enrolled"

# --- Define feature sets per our classification table ---
usable_numeric = [
    "salary", "tenure_years", "is_new_hire", "prior_year_enrolled_clean",
    "days_app_to_contact", "application_month", "application_date_missing",
    "n_employees_region", "avg_salary_region", "avg_premium_cost_usd",
    "benefits_broker_rating", "state_mandate_level_clean",
]
usable_categorical = [
    "employment_type", "region", "has_dependents",
    "last_contact_channel_clean", "plan_tier_clean", "broker_channel",
]
demographic_cols = ["age", "gender", "marital_status"]  # tested separately, fairness checkpoint

leaky_col = "legacy_propensity_score"
region_agg_leak_col = "hist_enrollment_rate_region"

# --- Encode categoricals simply (ordinal encoding, tree model handles it fine) ---
df_model = df.copy()
encoders = {}
for col in usable_categorical + demographic_cols:
    df_model[col] = df_model[col].fillna("missing")
    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    df_model[col] = enc.fit_transform(df_model[[col]])
    encoders[col] = enc

def get_X_y(feature_list):
    X = df_model[feature_list]
    y = df_model[target]
    return X, y

# --- Baseline: majority class ---
majority_class_rate = df_model[target].mean()
baseline_majority_auc = 0.5  # majority class predictor has no ranking power, AUC = 0.5 by definition
print(f"Baseline (majority class = {round(majority_class_rate)}): AUC = 0.5000 (no ranking ability)")

# --- Baseline: simple rule (predict 1 if has_dependents == Yes) ---
rule_pred = (df["has_dependents"] == "Yes").astype(int)
baseline_rule_auc = roc_auc_score(df_model[target], rule_pred)
print(f"Baseline (has_dependents rule): AUC = {baseline_rule_auc:.4f}")

from sklearn.impute import SimpleImputer

# --- Model A: WITHOUT leaky columns (main, honest model) ---
features_clean = usable_numeric + usable_categorical
X, y = get_X_y(features_clean)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)

# Logistic Regression needs imputed (no-NaN) data; GBM does not.
imputer = SimpleImputer(strategy="median")
X_train_imputed = pd.DataFrame(imputer.fit_transform(X_train), columns=X_train.columns, index=X_train.index)
X_test_imputed = pd.DataFrame(imputer.transform(X_test), columns=X_test.columns, index=X_test.index)

lr = LogisticRegression(max_iter=1000)
lr.fit(X_train_imputed, y_train)
lr_auc = roc_auc_score(y_test, lr.predict_proba(X_test_imputed)[:, 1])

# GBM trains directly on X_train/X_test (NaNs kept, handled natively)
gbm = HistGradientBoostingClassifier(random_state=42)
gbm.fit(X_train, y_train)
gbm_auc = roc_auc_score(y_test, gbm.predict_proba(X_test)[:, 1])

print(f"\n=== MAIN MODEL (no leaky columns) ===")
print(f"Logistic Regression AUC: {lr_auc:.4f}")
print(f"HistGradientBoosting AUC: {gbm_auc:.4f}")

# --- Model B: WITH legacy_propensity_score (to demonstrate the leak, not to ship) ---
df_leak = df_model.dropna(subset=[leaky_col]).copy()
features_leak = features_clean + [leaky_col]
X_leak = df_leak[features_leak]
y_leak = df_leak[target]
X_train_l, X_test_l, y_train_l, y_test_l = train_test_split(
    X_leak, y_leak, test_size=0.25, stratify=y_leak, random_state=42
)
gbm_leak = HistGradientBoostingClassifier(random_state=42)
gbm_leak.fit(X_train_l, y_train_l)
gbm_leak_auc = roc_auc_score(y_test_l, gbm_leak.predict_proba(X_test_l)[:, 1])

print(f"\n=== DEMONSTRATION MODEL (WITH legacy_propensity_score, for comparison only) ===")
print(f"HistGradientBoosting AUC: {gbm_leak_auc:.4f}  <-- should be near-perfect, confirming leak")

import joblib
joblib.dump(gbm, "src/models/model_main.pkl")
joblib.dump(encoders, "src/models/encoders.pkl")
print("\nSaved main model to src/models/model_main.pkl")

print("\n=== INCREMENTAL FEATURE TEST: which features drive the AUC jump? ===")
feature_groups = {
    "demographics_only": ["age"],
    "+salary_tenure": ["age", "salary", "tenure_years"],
    "+has_dependents": ["age", "salary", "tenure_years", "has_dependents"],
    "+prior_year": ["age", "salary", "tenure_years", "has_dependents", "prior_year_enrolled_clean", "is_new_hire"],
    "+region_features": ["age", "salary", "tenure_years", "has_dependents", "prior_year_enrolled_clean",
                          "is_new_hire", "avg_salary_region", "avg_premium_cost_usd", "benefits_broker_rating"],
    "ALL_clean_features": features_clean,
}

for name, feats in feature_groups.items():
    feats_present = [f for f in feats if f in df_model.columns]
    Xg = df_model[feats_present]
    yg = df_model[target]
    Xg_train, Xg_test, yg_train, yg_test = train_test_split(Xg, yg, test_size=0.25, stratify=yg, random_state=42)
    m = HistGradientBoostingClassifier(random_state=42)
    m.fit(Xg_train, yg_train)
    auc_g = roc_auc_score(yg_test, m.predict_proba(Xg_test)[:, 1])
    print(f"{name}: AUC = {auc_g:.4f}  (features: {feats_present})")