# OptiBenefit AI: Architecture, Limitations, & LLM Evaluation

**Project Name**: OptiBenefit AI
**Author**: Tia Shah
**Date**: July 31, 2026

---

## 1. System Architecture Sketch

The OptiBenefit AI platform consists of a multi-stage pipeline designed for offline model development and online inference, compliance enforcement, and agentic decision support.

```text
===================================================================================================
                                      DATA PIPELINE & CLEANING
===================================================================================================
 [employees_raw.csv] + [region_benefit_profiles.csv]
          |
          v
 [dedupe_conflicts.py] ---> Drops 8 duplicate employee_id pairs with conflicting targets (16 rows)
          |
          v
 [clean.py] --------------> - Mixed-format date parsing (dayfirst=True)
                            - Inverted contact dates (contact > app) set to NaT (61 rows)
                            - Implausibly low salary imputation -> regional median
                              (verify: confirm actual threshold used matches report.md)
                            - Tenure capping (tenure > age - 18)
                            - Sentinel resolution (prior_year_enrolled == -1 -> is_new_hire)
                            - String/casing standardization & ordinal mandate level encoding
          |
          v
 [build_features.py] ------> - Target leakage removal (legacy_propensity_score excluded)
                            - Demographic scrubbing (age, gender, marital_status removed from ML)
                            - One-hot / Ordinal feature matrix creation

===================================================================================================
                                   MODELING & INFERENCE LAYER
===================================================================================================
 [train.py] --------------> - Train/Test Stratified Split (75 / 25)
                            - HistGradientBoosting Classifier
                            - Probability Calibration Validation (Brier Score: 0.0658)
                            - Serialized Artifact: model.joblib

===================================================================================================
                              AGENTIC & SERVING LAYER (DUAL ENGINE)
===================================================================================================
                                    User / Dashboard Query
                                              |
                                              v
                              +-------------------------------+
                              |    src/agent/outreach_agent   |
                              +-------------------------------+
                                              |
                     +------------------------+------------------------+
                     |                                                 |
         [Primary Engine: LLM]                             [Fallback Engine: Regex]
       Gemini 3.6 Flash API Call                         Zero-latency Local Pattern Matcher
  (Structured Tool / Function Calling)                   (Deterministic Policy Resolution)
                     |                                                 |
                     +------------------------+------------------------+
                                              |
                                              v
                                   [Compliance Guardrails]
                   - Refuses legacy_propensity_score queries (Target Leak)
                   - Ignores demographic features in factor breakdowns
                   - Appends Warning Banners if query requests demographic predictions
                                              |
                                              v
                                     [Flask REST API / SPA]
                                     (http://localhost:5000)
```

### Component Breakdown

1. **Data Cleaning & Pipeline Scripts (`src/cleaning/`, `src/features/`)**: Sanitizes raw input, audits chronological constraints, resolves conflicting labels, and enforces feature exclusions before training.
2. **Predictive Engine (`src/models/`)**: Uses scikit-learn's `HistGradientBoostingClassifier`, natively handling categorical variables and missing values while optimizing log-loss for accurate probability calibration.
3. **Agentic Router (`src/agent/`)**: Operates as a hybrid dual-engine system. Primary query processing runs via `gemini-3.6-flash` function calling. If the LLM path is unavailable (rate limits, network outage, missing API key), it degrades to a deterministic regex router.
4. **Interactive Application (`src/api/`, `frontend/`)**: Flask backend exposing REST endpoints for real-time model evaluation metrics, regional candidate ranking, individual debugging, and natural language AI interaction.

---

## 2. System Limitations

While OptiBenefit AI delivers high predictive accuracy and strict compliance controls, the following operational and methodological limitations exist:

### A. Lack of Incremental Uplift Modeling

- **Current Behavior**: The model predicts the baseline probability that an employee will enroll (P(Enrolled = 1)).
- **Limitation**: High-propensity employees might enroll *without* receiving HR outreach ("Sure Things"). Reaching out to them consumes fixed regional capacity (K) without generating incremental conversion lift.
- **Future Direction**: Implementing true uplift modeling (e.g., Two-Model or Causal Forest approaches) to identify "Persuadables" — employees who convert *only* when contacted.

### B. Static Snapshot Assumptions

- **Current Behavior**: Preprocessing relies on fixed regional median salary imputations and a single historical scrape of regional enrollment statistics.
- **Limitation**: Salary structures, regional benefit mandates, and health plan costs change over time. The model does not continuously ingest updated payroll or enrollment data — features reflect a point-in-time snapshot.

### C. Coarse Regional Capacity (K) Allocation

- **Current Behavior**: Regional capacity limits (K) are treated as static integer caps provided in `region_benefit_profiles.csv`.
- **Limitation**: Does not account for dynamic HR staffing fluctuations, vacation schedules, or variable outreach costs across different contact channels (e.g., phone calls vs. automated emails).

### D. Age Disparity via Demographic Exclusion

- **Current Behavior**: Protected attributes (`age`, `gender`, `marital_status`) are omitted from training to prevent legal discrimination.
- **Limitation**: Because tenure and salary correlate with age, the model overpredicts enrollment propensity for early-career employees (<30 age band: predicted 54.84% vs. actual 25.78%). While this grants younger employees more proactive outreach, it relatively deprioritizes other cohorts under fixed regional budgets — an equity trade-off that should be monitored by HR oversight rather than treated as fully resolved.

---

## 3. LLM Integration: Pros & Cons Evaluation

The agentic outreach layer incorporates **Gemini 3.6 Flash** via the `google-genai` SDK with function/tool calling. Below is an analysis of using an LLM versus a purely rule-based system.

### Pros of LLM Integration

1. **Natural language understanding**: Users (HR managers, benefits specialists) can query the system conversationally (e.g., *"Who should we target in Chicago this month?"* or *"Explain employee 10057's score"*) without learning custom syntax or CLI parameters.
2. **Structured tool calling**: The Gemini API parses free-form natural language and selects the correct underlying function (`rank_outreach_candidates`, `predict_enrollment`, `debug_raw_row`) with correctly typed arguments.
3. **Contextual synthesis**: Generates human-readable, executive-level summaries of statistical factor breakdowns while keeping explanations compliant.

### Cons & Risks of LLM Integration

1. **API rate limits and availability**
   - *Risk*: API quotas and outages can cause requests to fail or be throttled.
   - *Mitigation*: A zero-latency regex fallback router intercepts queries when the LLM path is unavailable, keeping the agent operational without the API.

2. **Non-deterministic outputs**
   - *Risk*: LLMs can phrase explanations differently across calls, potentially introducing inconsistent wording for the same statistical score.
   - *Mitigation*: The LLM is constrained via system instructions and structured tool calls, and is not permitted to synthesize numbers outside of tool outputs — the compliance-critical logic (refusals, demographic scrubbing) is enforced deterministically outside the LLM's control.

3. **Latency and cost overhead**
   - *Risk*: Network round-trips to the LLM API introduce meaningfully higher latency per query compared to local deterministic execution.
   - *Mitigation*: `gemini-3.6-flash` was chosen specifically for its low-latency tool-calling profile relative to larger models.

### Trade-off Summary

| Metric | Standalone Regex/Rules | LLM + Tool Calling | OptiBenefit AI (Hybrid) |
| --- | --- | --- | --- |
| Flexibility to unseen queries | Low | High | **High** |
| Execution latency | Very low | Noticeably higher | **Very low (fallback) / moderate (LLM path)** |
| Uptime reliability | Not dependent on external API | Dependent on API availability | **Not dependent on external API, thanks to fallback** |
| Compliance enforceability | Hardcoded | Prompt-dependent | **Enforced by hard guardrails outside the LLM, regardless of path** |

---

## 4. What Would Change With More Development Time

- **Out-of-fold region encoding** for any region aggregate used as a feature, so region effects don't depend on the same rows being predicted.
- **Uplift modeling** to separate "Persuadables" from "Sure Things" and avoid spending fixed outreach capacity on employees who would enroll regardless.
- **Calibration monitoring** across enrollment windows, not just a single training-time snapshot.
- **Adversarial testing of the demographic-scrubbing guardrail**, probing whether indirect phrasing can elicit demographic reasoning from the LLM despite the explicit exclusion.
- **Router parity testing** between the regex fallback and the LLM path, to quantify how much query coverage is lost when operating in fallback mode.
