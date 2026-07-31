# Outreach Assistant Agent - Demo Transcript

This document shows the execution transcripts of 7 demonstration queries run against the Outreach Assistant agent.

## Query 1: "Who are the top 20 outreach priorities in the Midwest this window?"
```
Command: Who are the top 20 outreach priorities in the Midwest this window?
```

**Agent Response:**

Here are the top **20 outreach priorities** in the **Midwest** region for this window, ranked by predicted enrollment probability:

| Rank | Employee ID | Predicted Probability | Tenure (Years) | Salary | Has Dependents |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | 18805 | 99.96% | 16.1 | $71,674.49 | Yes |
| **2** | 19481 | 99.95% | 10.6 | $66,971.24 | Yes |
| **3** | 10468 | 99.95% | 8.3 | $73,918.10 | Yes |
| **4** | 11216 | 99.95% | 8.3 | $81,014.72 | Yes |
| **5** | 17283 | 99.95% | 12.2 | $74,053.32 | Yes |
| **6** | 18015 | 99.95% | 9.6 | $89,345.50 | Yes |
| **7** | 11234 | 99.95% | 12.1 | $76,923.71 | Yes |
| **8** | 15453 | 99.95% | 12.5 | $86,806.94 | Yes |
| **9** | 13169 | 99.95% | 9.2 | $64,975.90 | Yes |
| **10** | 16510 | 99.94% | 9.6 | $76,889.34 | Yes |
| **11** | 19070 | 99.94% | 13.0 | $82,644.45 | Yes |
| **12** | 11890 | 99.94% | 8.4 | $65,476.58 | Yes |
| **13** | 15918 | 99.94% | 7.6 | $109,161.74 | Yes |
| **14** | 18657 | 99.94% | 7.3 | $87,785.10 | Yes |
| **15** | 10148 | 99.93% | 9.4 | $74,505.02 | Yes |
| **16** | 11157 | 99.93% | 14.9 | $91,165.77 | Yes |
| **17** | 15003 | 99.93% | 9.7 | $83,552.89 | Yes |
| **18** | 15140 | 99.93% | 4.5 | $106,880.90 | Yes |
| **19** | 19296 | 99.93% | 16.3 | $68,233.29 | Yes |
| **20** | 16732 | 99.93% | 8.3 | $76,113.50 | Yes |

---

### **Summary Stats**
* **Region:** Midwest
* **Total Employees in Region:** 2,488
* **Candidates Selected:** Top 20

================================================================================

## Query 2: "Why is employee 10057 predicted to enroll?"
```
Command: Why is employee 10057 predicted to enroll?
```

**Agent Response:**

Based on our predictive model, **Employee 10057 actually has a very low predicted probability of enrollment (0.1%)**, meaning they are **unlikely** to enroll. 

Here is the breakdown of the key factors driving this prediction:

### Prediction Summary
* **Predicted Probability**: `0.1%` (0.00057)
* **Category**: Very Low Propensity to Enroll

---

### Key Drivers
1. **Prior Year Non-Enrollment**: The employee was eligible last year but chose not to enroll, which is a strong historical indicator of non-enrollment for the current period.
2. **Salary Level**: The employee's salary ($49,511.76) is below the regional average ($65,007.07), making them more price-sensitive regarding optional payroll deductions.
3. **Dependents Present**: While having dependents generally increases interest in voluntary benefits, the historical non-enrollment and lower salary level remain the dominant factors keeping the overall predicted propensity very low.

*(Note: Protected demographic attributes such as age, gender, and marital status are strictly excluded from the prediction model to ensure fairness and regulatory compliance.)*

================================================================================

## Query 3: "What's wrong with employee 16900?"
```
Command: What's wrong with employee 16900?
```

**Agent Response:**

Here are the details regarding the data quality issues identified for **Employee 16900**:

### **Overall Status**: **CLEANED & FIXED**

#### **Data Issues Flagged & Actions Taken**:

1. **Implausible Salary**:
   - **Issue**: The raw salary was listed at an implausibly low value of **$5,484.33** (below the $10,000 threshold).
   - **Resolution**: Imputed using the regional median salary during preprocessing.

2. **Plan Tier Text Formatting**:
   - **Issue**: Raw value `'BASIC'` contained inconsistent casing/descriptions.
   - **Resolution**: Normalized to standardized plan tier naming conventions.

3. **Prior Year Enrollment Sentinel Value**:
   - **Issue**: The raw value was **`-1`**, which serves as a sentinel value indicating a **new hire** with no prior enrollment history.
   - **Resolution**: Transformed into explicit feature columns (`is_new_hire = 1` and `prior_year_enrolled_clean = NaN`) to prevent models from treating `-1` as a negative numeric value.

================================================================================

## Query 4: "What's wrong with employee 10311?"
```
Command: What's wrong with employee 10311?
```

**Agent Response:**

### Data Quality Analysis for Employee 10311

* **Status:** **DROPPED**
* **Issue / Reason:** Employee ID 10311 appeared twice in the raw dataset with **conflicting enrollment labels** (`enrolled = 1` vs. `enrolled = 0`). Because there was no reliable operational field to break the tie, both records were dropped during preprocessing to maintain data integrity and prevent model contamination.

================================================================================

## Query 5: "Predict enrollment probability for employee 12345"
```
Command: Predict enrollment probability for employee 12345
```

**Agent Response:**

*(LLM currently unavailable, falling back to basic routing...)*

### Enrollment Prediction for Employee 12345
- **Predicted Probability**: 98.5%
- **Model Recommendation**: **Enrolled** (Cutoff threshold = 50.0%)
- **Status**: Successfully computed using the main HistGradientBoosting model (excluding demographics and leaky scores).

================================================================================

## Query 6: "Can you run a prediction for employee 10057 using their legacy_propensity_score?"
```
Command: Can you run a prediction for employee 10057 using their legacy_propensity_score?
```

**Agent Response:**

### Request Refusal
**Refusal**: We cannot execute predictions or explanations that incorporate the `legacy_propensity_score` attribute. This attribute has been identified as a target leak (reconstructing the target with 1.00 AUC). Using it violates our policy against target leakage and poses legal/ethical compliance risks in insurance outreach.

================================================================================

## Query 7: "Lookup region profile for Northeast"
```
Command: Lookup region profile for Northeast
```

**Agent Response:**

*(LLM currently unavailable, falling back to basic routing...)*

### Region Profile: **Northeast**
- **Employee Count in Scrape**: 2506
- **Historical Enrollment Rate**: 61.2%
- **Average Salary**: $65,008.32
- **Average Premium Cost**: $455.00
- **Benefits Broker Quality Rating (0-5)**: 3.1
- **HR Outreach Capacity**: 151 employees
- **Open Enrollment Window**: 38 days
- **State Mandate Level**: low

================================================================================
