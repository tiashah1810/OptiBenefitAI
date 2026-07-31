# AI Usage Declaration

This project was developed with pair-programming and refactoring assistance from Google Antigravity, the Google Gemini API, and Anthropic Claude.

## Tools Used

| Tool | Role |
| :--- | :--- |
| **Google Antigravity (VS Code)** | Primary pair-programming assistant — boilerplate, refactoring, debugging, Flask endpoint routing, and CSS/dashboard styling. |
| **Google Gemini API** (`gemini-3.6-flash`, via `google-genai` SDK) | LLM engine inside the outreach agent's structured tool-calling layer. |
| **Anthropic Claude** | Used for drafting and structuring initial architecture, sanity-checking preprocessing logic, and reviewing model evaluation metrics. |

**Scope of assistance across all tools**: Rapid prototyping, unit/demo test scripting, Flask endpoint boilerplate, regex drafting, CSS/dashboard styling, and documentation/report drafting support.

---

## Where AI Suggestions Changed or Were Rejected

- **Duplicate Resolution Override**: Antigravity's first pass at handling duplicate `employee_id` rows defaulted to keeping the row with the more recent `last_contact_date`. This was overridden; both rows were dropped in each conflicting pair instead, since the duplicate record disagreement represented an unresolvable labeling corruption rather than a staleness issue.
- **Normalization Patch**: Gemini's initial regex suggestion for `last_contact_channel` normalization missed the hyphenated `"e-mail"` variant; this was caught during testing and patched manually.
- **Refusal Safeguard**: An AI-suggested draft of the agent code initially allowed `legacy_propensity_score` to pass through as an operational feature; an explicit refusal check was added after the leakage audit (AUC = 1.00) confirmed it as an artificial target leak.

---

## Decisions Made by the Author (not delegated to AI)

1. **Conflict resolution policy**: Drop both rows for all 8 duplicate `employee_id` pairs with conflicting `enrolled` labels, prioritizing strict label integrity over noisy imputation.
2. **Date-parsing sequence**: `dayfirst=True` parsing must run before chronology checks; this ordering priority correctly isolated all 61 inverted contact-date records. (AI assisted in auditing `clean.py`'s execution order for this bug; the ordering requirement itself was identified and mandated by the author).
3. **Leakage & compliance governance**: Excluded `legacy_propensity_score` (AUC = 1.00, complete target leak) and protected demographics (`age`, `gender`, `marital_status`) from the model. Built explicit compliance guardrails preventing the agent from generating demographic-based justifications or predictions.
4. **Agent architecture**: Designed a hybrid architecture combining Gemini 3.6 Flash for structured tool-calling and natural language understanding, backed by a deterministic regex router as an offline fallback for predictable behavior when the LLM path is unavailable.

---

## Validation

All AI-generated code, model metrics, and documentation text were thoroughly reviewed, executed, tested, and modified before inclusion. No AI output was accepted without direct human review and verification.