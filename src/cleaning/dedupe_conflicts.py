import pandas as pd

emp = pd.read_csv("data/employees_raw.csv")

dupe_ids = emp[emp.duplicated(subset="employee_id", keep=False)].sort_values("employee_id")

# Check: do pairs disagree on the TARGET column itself?
print("=== Do duplicate pairs disagree on 'enrolled'? ===")
enrolled_conflict = dupe_ids.groupby("employee_id")["enrolled"].nunique()
print(enrolled_conflict[enrolled_conflict > 1])

# Check: which columns actually differ within each pair?
print("\n=== Columns that differ within each duplicate pair ===")
for emp_id, group in dupe_ids.groupby("employee_id"):
    diffs = []
    for col in emp.columns:
        if group[col].nunique(dropna=False) > 1:
            diffs.append(col)
    print(f"employee_id {emp_id}: differing columns -> {diffs}")

    # Policy: for employee_ids where 'enrolled' itself conflicts, we cannot
# trust either label (all other fields are identical, no valid tiebreaker
# field distinguishes them). Drop both rows for these employee_ids.

conflicting_ids = enrolled_conflict[enrolled_conflict > 1].index.tolist()
print(f"\nDropping both rows for {len(conflicting_ids)} conflicting employee_ids: {conflicting_ids}")

emp_deduped = emp[~emp["employee_id"].isin(conflicting_ids)].copy()

print(f"\nOriginal shape: {emp.shape}")
print(f"After dropping conflicts: {emp_deduped.shape}")
print(f"Rows removed: {emp.shape[0] - emp_deduped.shape[0]}")

emp_deduped.to_csv("data/employees_deduped.csv", index=False)
print("\nSaved cleaned file to data/employees_deduped.csv")