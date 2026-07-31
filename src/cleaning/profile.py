import pandas as pd

emp = pd.read_csv("data/employees_raw.csv")
region = pd.read_csv("data/region_benefit_profiles.csv")

print("=== SHAPE ===")
print("employees_raw:", emp.shape)
print("region_benefit_profiles:", region.shape)

print("\n=== DTYPES (employees) ===")
print(emp.dtypes)

print("\n=== MISSING VALUES (employees) ===")
print(emp.isna().sum())

print("\n=== DUPLICATE employee_id COUNT ===")
dupe_ids = emp[emp.duplicated(subset="employee_id", keep=False)]
print("Rows involved in duplicate IDs:", dupe_ids.shape[0])

print("\n=== SAMPLE OF DUPLICATE ID ROWS ===")
print(dupe_ids.sort_values("employee_id").head(20))

print("\n=== UNIQUE VALUES: last_contact_channel ===")
print(emp["last_contact_channel"].value_counts(dropna=False))

print("\n=== UNIQUE VALUES: plan_tier_requested ===")
print(emp["plan_tier_requested"].value_counts(dropna=False))

print("\n=== UNIQUE VALUES: prior_year_enrolled ===")
print(emp["prior_year_enrolled"].value_counts(dropna=False))

print("\n=== UNIQUE VALUES: state_mandate_level (region file) ===")
print(region["state_mandate_level"].value_counts(dropna=False))

print("\n=== SALARY STATS ===")
print(emp["salary"].describe())

print("\n=== TENURE vs AGE sanity check ===")
print(emp[["age", "tenure_years"]].describe())