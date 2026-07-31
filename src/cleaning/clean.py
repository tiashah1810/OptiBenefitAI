import pandas as pd
import numpy as np

emp = pd.read_csv("data/employees_deduped.csv")

# --- 1. prior_year_enrolled sentinel fix ---
# -1 means "no prior-year record" (new hire), NOT "not enrolled".
# We split this into two honest, unambiguous columns.
emp["is_new_hire"] = (emp["prior_year_enrolled"] == -1).astype(int)
emp["prior_year_enrolled_clean"] = emp["prior_year_enrolled"].replace(-1, np.nan)
# prior_year_enrolled_clean is now NaN for new hires, 0/1 otherwise -> honest missingness

print("=== prior_year_enrolled sentinel fix check ===")
print(emp[["prior_year_enrolled", "is_new_hire", "prior_year_enrolled_clean"]].head(10))
print(emp["is_new_hire"].value_counts())

# --- 2. Normalize last_contact_channel ---
def clean_channel(x):
    if pd.isna(x):
        return "unknown"
    x = str(x).strip().lower().replace("-", "")
    if x in ["email", "e-mail"]:
        return "email"
    if x in ["phone", "call"]:
        return "phone"
    if x in ["sms", "text"]:
        return "sms"
    if x == "none":
        return "none"
    return "unknown"

emp["last_contact_channel_clean"] = emp["last_contact_channel"].apply(clean_channel)
print("\n=== last_contact_channel_clean value counts ===")
print(emp["last_contact_channel_clean"].value_counts())

# --- 3. Normalize plan_tier_requested ---
def clean_plan_tier(x):
    if pd.isna(x):
        return "unknown"
    x = str(x).strip().lower()
    if "basic" in x:
        return "basic"
    if "standard" in x:
        return "standard"
    if "silver" in x:
        return "silver"
    if "bronze" in x:
        return "bronze"
    if "gold" in x:
        return "gold"
    if "premium" in x:
        return "premium"
    return "unknown"

emp["plan_tier_clean"] = emp["plan_tier_requested"].apply(clean_plan_tier)
print("\n=== plan_tier_clean value counts ===")
print(emp["plan_tier_clean"].value_counts())

# --- 4. Parse dates (mixed formats: DD/MM/YYYY, DD-Mon-YYYY, YYYY-MM-DD) ---
emp["application_date_parsed"] = pd.to_datetime(
    emp["application_date"], format="mixed", dayfirst=True, errors="coerce"
)
emp["last_contact_date_parsed"] = pd.to_datetime(
    emp["last_contact_date"], format="mixed", dayfirst=True, errors="coerce"
)

print("\n=== Date parse failures ===")
print("application_date failed to parse:", emp["application_date_parsed"].isna().sum(), "(expected ~719 = originally blank)")
print("last_contact_date failed to parse:", emp["last_contact_date_parsed"].isna().sum())

# --- 5. Flag impossible date order: contact happening AFTER application ---
emp["contact_after_application_flag"] = (
    emp["last_contact_date_parsed"] > emp["application_date_parsed"]
).fillna(False)

print("\n=== Rows where last_contact_date is AFTER application_date (impossible) ===")
print(emp["contact_after_application_flag"].sum())

# --- 6. Salary sanity check ---
print("\n=== Suspiciously low salaries (< 10000) ===")
print(emp[emp["salary"] < 10000][["employee_id", "salary", "age", "tenure_years"]])

# --- 7. Tenure vs age impossibility check ---
# Can't have worked more years than (age - 18), assuming min working age 18
emp["tenure_impossible_flag"] = emp["tenure_years"] > (emp["age"] - 18)
print("\n=== Rows where tenure_years > age - 18 (impossible) ===")
print(emp["tenure_impossible_flag"].sum())
print(emp[emp["tenure_impossible_flag"]][["employee_id", "age", "tenure_years"]].head(10))

# --- 8. Fix suspiciously low salaries: flag + impute with regional median ---
emp["salary_suspect_flag"] = emp["salary"] < 10000

region_median_salary = emp.groupby("region")["salary"].transform("median")
emp.loc[emp["salary_suspect_flag"], "salary"] = region_median_salary[emp["salary_suspect_flag"]]

print("\n=== Salary suspect rows after fix ===")
print(emp[emp["salary_suspect_flag"]][["employee_id", "salary", "region"]])

# --- 9. Cap impossible tenure at (age - 18) ---
emp["tenure_years_raw"] = emp["tenure_years"]  # keep original for transparency
emp.loc[emp["tenure_impossible_flag"], "tenure_years"] = (
    emp.loc[emp["tenure_impossible_flag"], "age"] - 18
)

print("\n=== Tenure capped rows (sample) ===")
print(emp[emp["tenure_impossible_flag"]][["employee_id", "age", "tenure_years_raw", "tenure_years"]].head(5))

# --- 10. Null out last_contact_date-derived info where contact-after-application is impossible ---
# We keep the row, but treat last_contact_date as unreliable for these 61 rows
emp.loc[emp["contact_after_application_flag"], "last_contact_date_parsed"] = pd.NaT

print("\n=== Contact-after-application rows nulled ===")
print(emp["contact_after_application_flag"].sum(), "rows had last_contact_date_parsed set to NaT")

emp.to_csv("data/employees_clean.csv", index=False)
print("\nFinal cleaned shape:", emp.shape)
print("Saved to data/employees_clean.csv")