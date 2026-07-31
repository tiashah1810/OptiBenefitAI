import pandas as pd
import numpy as np

emp = pd.read_csv("data/employees_clean.csv", parse_dates=["application_date_parsed", "last_contact_date_parsed"])
region = pd.read_csv("data/region_benefit_profiles.csv")

# --- Clean region table's state_mandate_level (dirty casing, ordinal) ---
mandate_map = {"low": 0, "med": 1, "medium": 1, "high": 2}
region["state_mandate_level_clean"] = (
    region["state_mandate_level"].str.strip().str.lower().map(mandate_map)
)
print("=== Region mandate level cleaned ===")
print(region[["region", "state_mandate_level", "state_mandate_level_clean"]])

# --- Join region table onto employees ---
df = emp.merge(region, on="region", how="left", suffixes=("", "_region"))
print("\nShape after region join:", df.shape)
print("Any unmatched regions (should be 0):", df["n_employees_region"].isna().sum())

# --- Feature: days between application and last contact (only where both valid) ---
df["days_app_to_contact"] = (
    df["last_contact_date_parsed"] - df["application_date_parsed"]
).dt.days
# will be NaN automatically where either date is missing/nulled — that's correct, not a bug

# --- Feature: application month (seasonality) ---
df["application_month"] = df["application_date_parsed"].dt.month

# --- Feature: was application_date missing at all ---
df["application_date_missing"] = df["application_date_parsed"].isna().astype(int)

df.to_csv("data/employees_features.csv", index=False)
print("\nSaved to data/employees_features.csv, shape:", df.shape)