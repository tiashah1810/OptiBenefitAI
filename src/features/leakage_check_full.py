import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OrdinalEncoder

df = pd.read_csv("data/employees_features.csv")
target = "enrolled"

def single_feature_auc_categorical(df, col, target):
    sub = df[[col, target]].copy()
    sub[col] = sub[col].fillna("missing")
    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    sub[col] = enc.fit_transform(sub[[col]])
    X = sub[[col]]
    y = sub[target]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
    model = LogisticRegression()
    model.fit(X_train, y_train)
    auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
    print(f"{col}: single-feature AUC = {auc:.4f}")

print("=== Single-feature AUC: ALL remaining features ===")
def single_feature_auc_numeric(df, col, target):
    sub = df[[col, target]].dropna()
    X = sub[[col]]
    y = sub[target]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
    model = LogisticRegression()
    model.fit(X_train, y_train)
    auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
    print(f"{col}: single-feature AUC = {auc:.4f}  (n={len(sub)}, missing dropped={df[col].isna().sum()})")

print("=== Single-feature AUC: remaining CATEGORICAL features ===")
for col in ["plan_tier_clean", "broker_channel", "last_contact_channel_clean",
            "employment_type", "has_dependents"]:
    single_feature_auc_categorical(df, col, target)

print("\n=== Single-feature AUC: remaining NUMERIC features ===")
for col in ["days_app_to_contact", "application_date_missing", "is_new_hire",
            "prior_year_enrolled_clean"]:
    single_feature_auc_numeric(df, col, target)
    
print("\n=== MISSINGNESS vs enrolled: does 'unknown'/missing itself predict the outcome? ===")
for col in ["plan_tier_requested", "broker_channel", "last_contact_channel", "application_date"]:
    is_missing = df[col].isna()
    print(f"\n{col} missing rate by enrolled status:")
    print(df.groupby(target).apply(lambda g: g[col].isna().mean()))