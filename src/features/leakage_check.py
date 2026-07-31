import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

df = pd.read_csv("data/employees_features.csv")

target = "enrolled"

def single_feature_auc(df, col, target):
    sub = df[[col, target]].dropna()
    X = sub[[col]]
    y = sub[target]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42
    )
    model = LogisticRegression()
    model.fit(X_train, y_train)
    preds = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, preds)
    print(f"{col}: single-feature AUC = {auc:.4f}  (n={len(sub)}, missing dropped={df[col].isna().sum()})")
    return auc

print("=== SUSPICIOUS COLUMNS: single-feature AUC ===")
single_feature_auc(df, "legacy_propensity_score", target)

print("\n=== COMPARISON: normal, non-suspicious columns ===")
single_feature_auc(df, "salary", target)
single_feature_auc(df, "tenure_years", target)
single_feature_auc(df, "age", target)

# --- Region aggregate check: correlate hist_enrollment_rate_region with enrolled ---
print("\n=== Region aggregate leak check ===")
single_feature_auc(df, "hist_enrollment_rate_region", target)

# Also show it a different way: does the region's OWN historical rate roughly
# equal the actual enrollment rate of that region in our data (circularity check)?
print("\n=== Circularity check: region's stated hist rate vs actual enrolled rate in our data ===")
actual_rate = df.groupby("region")["enrolled"].mean()
stated_rate = df.groupby("region")["hist_enrollment_rate_region"].first()
print(pd.DataFrame({"actual_enrolled_rate": actual_rate, "stated_hist_rate": stated_rate}))