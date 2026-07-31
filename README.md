# OptiBenefit AI: Insurance Enrollment Prediction & Outreach Assistant

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Model](https://img.shields.io/badge/Model-HistGradientBoosting-success.svg)](https://scikit-learn.org/)
[![AUC](https://img.shields.io/badge/Test%20AUC-0.9606-brightgreen.svg)]()
[![LLM](https://img.shields.io/badge/Agent-Gemini%203.6%20Flash-purple.svg)](https://deepmind.google/technologies/gemini/)

An end-to-end machine learning system and Gemini-powered HR assistant for employee insurance enrollment prediction, compliance-aware decision support, and regional outreach optimization.

---

## ⚡ Quickstart: Running the Web Dashboard

The fastest way to demonstrate the system—including real-time model evaluation metrics, regional candidate rankings, natural language AI chat, and individual employee audits.

### Step 1: Install Dependencies

Ensure Python 3.10+ is installed. All required packages (including `google-genai` and `python-dotenv`) are consolidated in the requirements file:

```bash
pip install -r requirements.txt
```

### Step 2: Configure Environment Secret

Create a `.env` file in the project root directory and add your Google Gemini API key:

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

### Step 3: Launch the Application

Start the API server from the project root:

```bash
python src/api/app.py
```

Open your browser and navigate to **http://localhost:5000**.

---

## 🏗 System Architecture

```text
+-----------------------------------------------------------------------------------+
|                                 1. DATA CLEANING                                  |
|  - Conflicting Duplicates: Dropped 8 conflicting employee_id pairs (16 rows)      |
|  - Date Sequence Audit: Mixed-format parsing; 61 inverted contact dates -> NaT    |
|  - Outlier Handling: Regional median salary imputation & working-age tenure capping|
|  - Sentinel Resolution: Split prior_year_enrolled == -1 into is_new_hire          |
+-----------------------------------------------------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
|                          2. FEATURE ENGINEERING & ETHICS                          |
|  - Forbidden / Target Leaks: Excluded legacy_propensity_score (AUC 1.0)           |
|  - Demographics Scrubbed: Excluded age, gender, marital_status to ensure fairness |
|  - Usable Signals: Salary, tenure, plan tier, dependents, application month       |
+-----------------------------------------------------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
|                              3. MODEL EVALUATION                                  |
|  - Main Model: HistGradientBoosting Classifier (Test AUC: 0.9606, Brier: 0.0658)  |
|  - Baseline Comparisons: Majority Class (AUC 0.50) | Dependents Rule (AUC 0.72)   |
|  - Budget Efficiency: Precision@K = 1.0000 across all 4 regional capacity budgets  |
+-----------------------------------------------------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
|                       4. HYBRID AI AGENT & DASHBOARD API                          |
|  - Dashboard: Flask REST API + Interactive Single-Page Application                |
|  - Primary Router: Gemini 3.6 Flash via Structured Function/Tool Calling          |
|  - Fallback Router: Zero-latency Regex Query Router for offline/standalone execution|
|  - Dynamic Guardrails: Automatic compliance warnings on demographic queries       |
+-----------------------------------------------------------------------------------+
```

---

## 📂 Repository Structure

* `data/`: Raw and cleaned datasets. **Per the assignment instructions, the two provided CSVs (`employees_raw.csv` and `region_benefit_profiles.csv`) are explicitly included and committed in this repository.**
* `src/cleaning/`
  * `dedupe_conflicts.py`: Preprocessing script resolving duplicate `employee_id` rows with conflicting target labels.
  * `clean.py`: Core cleaning pipeline normalizing sentinels, inconsistent text casing, low salaries, invalid tenures, and chronological date order.
* `src/features/`
  * `build_features.py`: Feature engineering pipeline, categorical encoding, and leakage scrubbing.
* `src/models/`
  * `train.py`: Model training, baseline evaluation, and probability calibration script.
* `src/agent/`
  * `outreach_agent.py`: Hybrid Gemini 3.6 Flash LLM router with automatic function calling and regex fallback.
  * `run_demo.py`: Script to generate demonstration query transcripts.
* `reports/`
  * `agent_demo_transcript.md`: Transcripts of 6 demonstration queries run against the agent.
* `report.md`: Core technical, statistical, and compliance submission report.
* `AI_USAGE.md`: Statement on AI coding assistant collaboration and architectural governance.

---

## 🧪 Full Pipeline Re-Execution

To retrain the model and regenerate all feature artifacts from scratch, run the scripts in exact sequential order:

```bash
python src/cleaning/dedupe_conflicts.py
python src/cleaning/clean.py
python src/features/build_features.py
python src/models/train.py
```

---

## 🤖 Interacting with the Outreach Assistant Agent

You can interact with the agent locally via the terminal CLI mode:

```bash
python src/agent/outreach_agent.py
```

### Example Supported Natural Language Queries:

* `Who are the top 20 outreach priorities in the Midwest this window?`
* `Why is employee 10057 predicted to enroll?`
* `Is employee 10057 predicted to enroll based on age?` *(Triggers the compliance demographic guardrail warning)*
* `What's wrong with employee 16900?`
* `Predict enrollment for employee 12345`
* `Lookup region profile for West`
* Type `exit` to quit the agent CLI.

---

## 📝 Demo Transcripts Generation

To regenerate the demonstration query execution log and output transcripts:

```bash
python src/agent/run_demo.py
```

The output transcripts will be automatically saved to `reports/agent_demo_transcript.md`.