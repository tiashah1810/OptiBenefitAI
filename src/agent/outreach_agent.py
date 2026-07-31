import os
import re
import pandas as pd
import numpy as np
import joblib

from dotenv import load_dotenv
load_dotenv() # This secretly loads your .env variables into the environment

class OutreachAgent:
    def __init__(self, data_dir="data", model_dir="src/models"):
        self.data_dir = data_dir
        self.model_dir = model_dir
        
        # Load datasets
        self.features_path = os.path.join(data_dir, "employees_features.csv")
        self.raw_path = os.path.join(data_dir, "employees_raw.csv")
        self.region_path = os.path.join(data_dir, "region_benefit_profiles.csv")
        
        if os.path.exists(self.features_path):
            self.df_features = pd.read_csv(self.features_path)
        else:
            self.df_features = None
            
        if os.path.exists(self.raw_path):
            self.df_raw = pd.read_csv(self.raw_path)
        else:
            self.df_raw = None
            
        if os.path.exists(self.region_path):
            self.df_region = pd.read_csv(self.region_path)
        else:
            self.df_region = None
            
        # Load model and encoders
        model_path = os.path.join(model_dir, "model_main.pkl")
        encoders_path = os.path.join(model_dir, "encoders.pkl")
        
        if os.path.exists(model_path):
            self.gbm = joblib.load(model_path)
        else:
            self.gbm = None
            
        if os.path.exists(encoders_path):
            self.encoders = joblib.load(encoders_path)
        else:
            self.encoders = None
            
        # Dropped conflicting duplicates list
        self.dropped_duplicates = [10311, 10484, 13441, 13840, 14846, 14868, 16819, 17959]
        
        # Feature lists matching train.py
        self.usable_numeric = [
            "salary", "tenure_years", "is_new_hire", "prior_year_enrolled_clean",
            "days_app_to_contact", "application_month", "application_date_missing",
            "n_employees_region", "avg_salary_region", "avg_premium_cost_usd",
            "benefits_broker_rating", "state_mandate_level_clean",
        ]
        self.usable_categorical = [
            "employment_type", "region", "has_dependents",
            "last_contact_channel_clean", "plan_tier_clean", "broker_channel",
        ]
        self.features_clean = self.usable_numeric + self.usable_categorical

    def predict_enrollment(self, employee_id):
        """Runs the trained model on cleaned features for one employee."""
        if self.gbm is None or self.encoders is None:
            return {"error": "Model or encoders not loaded. Please train the model first."}
            
        if employee_id in self.dropped_duplicates:
            return {
                "status": "excluded",
                "message": (
                    f"Employee ID {employee_id} was excluded from the dataset because it was flagged as a "
                    "duplicate-ID conflict with inconsistent enrollment labels in the raw data. Both conflicting rows "
                    "were dropped to maintain data integrity and prevent contradictory target signals."
                )
            }
            
        if self.df_features is None:
            return {"error": "Features dataset not found."}
            
        emp_row = self.df_features[self.df_features["employee_id"] == employee_id]
        if emp_row.empty:
            return {"error": f"Employee ID {employee_id} not found in the dataset."}
            
        # Prepare feature vector
        emp_model = emp_row.copy()
        for col in self.usable_categorical:
            emp_model[col] = emp_model[col].fillna("missing")
            enc = self.encoders[col]
            # Handle unseen categories or transform
            emp_model[col] = enc.transform(emp_model[[col]])
            
        X_single = emp_model[self.features_clean]
        prob = self.gbm.predict_proba(X_single)[0, 1]
        
        return {
            "status": "success",
            "employee_id": employee_id,
            "probability": prob,
            "prediction": int(prob >= 0.5)
        }

    def rank_outreach_candidates(self, region, K=None):
        """Given a region and capacity, returns the top-K prioritized employee list."""
        if self.df_features is None or self.gbm is None or self.encoders is None:
            return {"error": "Dataset, model, or encoders not loaded."}
            
        # Standardize region name
        region = region.strip().capitalize()
        region_rows = self.df_features[self.df_features["region"].str.strip().str.capitalize() == region]
        
        if region_rows.empty:
            valid_regions = self.df_features["region"].dropna().unique().tolist()
            return {"error": f"Region '{region}' not found. Valid regions are: {valid_regions}"}
            
        # Get region capacity from metadata if K is not specified
        if K is None:
            if self.df_region is not None:
                reg_meta = self.df_region[self.df_region["region"].str.strip().str.capitalize() == region]
                if not reg_meta.empty:
                    K = int(reg_meta["hr_outreach_capacity"].iloc[0])
                else:
                    K = 50  # default fallback
            else:
                K = 50
                
        # Run predictions for all employees in the region
        emp_model = region_rows.copy()
        for col in self.usable_categorical:
            emp_model[col] = emp_model[col].fillna("missing")
            enc = self.encoders[col]
            emp_model[col] = enc.transform(emp_model[[col]])
            
        X_region = emp_model[self.features_clean]
        probs = self.gbm.predict_proba(X_region)[:, 1]
        
        ranked_df = region_rows.copy()
        ranked_df["pred_prob"] = probs
        ranked_df = ranked_df.sort_values("pred_prob", ascending=False).head(K)
        
        candidates = []
        for idx, row in ranked_df.iterrows():
            candidates.append({
                "employee_id": int(row["employee_id"]),
                "salary": float(row["salary"]),
                "tenure_years": float(row["tenure_years"]),
                "has_dependents": row["has_dependents"],
                "probability": float(row["pred_prob"])
            })
            
        return {
            "region": region,
            "capacity_used": K,
            "total_in_region": len(region_rows),
            "candidates": candidates
        }

    def lookup_region_profile(self, region):
        """Returns region-level stats from region_benefit_profiles.csv."""
        if self.df_region is None:
            return {"error": "Region benefit profiles file not found."}
            
        region = region.strip().capitalize()
        reg_row = self.df_region[self.df_region["region"].str.strip().str.capitalize() == region]
        
        if reg_row.empty:
            valid_regions = self.df_region["region"].dropna().unique().tolist()
            return {"error": f"Region '{region}' not found. Valid regions are: {valid_regions}"}
            
        return reg_row.iloc[0].to_dict()

    def explain_prediction(self, employee_id):
        """Generates a short natural-language explanation for one prediction, complying with refusal/fairness rules."""
        pred_res = self.predict_enrollment(employee_id)
        if "error" in pred_res:
            return pred_res["error"]
        if pred_res["status"] == "excluded":
            return pred_res["message"]
            
        prob = pred_res["probability"]
        emp_row = self.df_features[self.df_features["employee_id"] == employee_id].iloc[0]
        
        # Determine the propensity bucket
        if prob >= 0.8:
            bucket = "Very High Propensity to Enroll"
        elif prob >= 0.5:
            bucket = "Moderate-to-High Propensity to Enroll"
        elif prob >= 0.2:
            bucket = "Low-to-Moderate Propensity to Enroll"
        else:
            bucket = "Very Low Propensity to Enroll"
            
        explanation = [
            f"### Prediction Explanation for Employee {employee_id}",
            f"- **Predicted Probability of Enrollment**: {prob*100:.1f}%",
            f"- **Category**: {bucket}",
            "",
            "#### Key Predictors driving this outcome:",
        ]
        
        # Build explanation drivers (never referencing gender, age, marital_status)
        # Prior Year Enrollment (extremely strong predictor)
        py_val = emp_row["prior_year_enrolled_clean"]
        is_nh = emp_row["is_new_hire"]
        
        if is_nh == 1:
            explanation.append("- **New Hire Status**: The employee is a new hire with no prior-year record. New hires typically exhibit a baseline enrollment pattern.")
        elif py_val == 1.0:
            explanation.append("- **Prior Year Enrollment**: The employee was enrolled in the benefit program last year. Prior enrollment is the strongest positive predictor of retention and re-enrollment.")
        elif py_val == 0.0:
            explanation.append("- **Prior Year Non-Enrollment**: The employee was eligible but did not enroll last year, which strongly suggests a lower propensity to enroll this year.")

        # Dependents (strong predictor)
        dep = emp_row["has_dependents"]
        if dep == "Yes":
            explanation.append("- **Dependents Present**: The employee has dependents, which significantly increases their interest in benefits and voluntary insurance products.")
        else:
            explanation.append("- **No Dependents**: The employee has no registered dependents, which historically correlates with lower voluntary enrollment rates.")
            
        # Salary (financial factor)
        sal = emp_row["salary"]
        region_avg_sal = emp_row["avg_salary_region"]
        if sal > region_avg_sal * 1.1:
            explanation.append(f"- **High Salary**: The employee's salary (${sal:,.2f}) is above the regional average (${region_avg_sal:,.2f}), giving them more financial flexibility to opt for voluntary coverage.")
        elif sal < region_avg_sal * 0.9:
            explanation.append(f"- **Moderate/Low Salary**: The employee's salary (${sal:,.2f}) is below the regional average (${region_avg_sal:,.2f}), making them more price-sensitive to payroll deductions.")
        else:
            explanation.append(f"- **Average Salary**: The employee's salary (${sal:,.2f}) is close to the regional average (${region_avg_sal:,.2f}).")
            
        # Plan Tier Requested
        tier = emp_row["plan_tier_clean"]
        if tier in ["premium", "gold", "silver"]:
            explanation.append(f"- **Premium Plan Interest**: The employee requested a higher benefit tier ('{tier}'), showing a strong interest in robust coverage.")
        elif tier in ["basic", "bronze"]:
            explanation.append(f"- **Basic Plan Interest**: The employee requested a lower cost/tier plan ('{tier}'), showing they prefer economical coverage options.")
            
        # Contact Channel
        chan = emp_row["last_contact_channel_clean"]
        if chan in ["email", "sms"]:
            explanation.append(f"- **Digital Outreach**: The employee's last contact channel was digital ({chan}), which is a convenient touchpoint for voluntary enrollment actions.")
        elif chan == "phone":
            explanation.append("- **Phone Outreach**: The benefits team previously contacted them via phone, which provides high engagement but might indicate complex questions.")
            
        explanation.append("")
        explanation.append("> [!NOTE]")
        explanation.append("> **Fairness and Compliance Checkpoint**:")
        explanation.append("> Protected demographic attributes (such as age, gender, and marital status) are **explicitly excluded** from the explanation and from the machine learning model itself to guarantee fair treatment and satisfy ethical compliance guidelines.")
        
        return "\n".join(explanation)

    def debug_raw_row(self, employee_id):
        """Analyzes and flags data quality issues in the raw employee data."""
        if self.df_raw is None:
            return "Raw employee dataset not loaded."
            
        if employee_id in self.dropped_duplicates:
            return (
                f"### Data Debugger for Employee {employee_id}\n"
                f"- **Status**: **DROPPED**\n"
                f"- **Reason**: This employee ID appeared twice in the raw data with conflicting labels for `enrolled`. "
                f"Specifically, one record showed they enrolled (`1`) and another showed they did not (`0`), with no "
                f"reliable operational field to break the tie. Both rows were dropped during preprocessing to maintain data integrity."
            )
            
        raw_row = self.df_raw[self.df_raw["employee_id"] == employee_id]
        if raw_row.empty:
            return f"Employee ID {employee_id} not found in raw data."
            
        raw_row = raw_row.iloc[0]
        issues = []
        
        # 1. Salary check
        sal = raw_row["salary"]
        if pd.isna(sal):
            issues.append("- **Salary**: Missing (NaN) in raw data.")
        elif sal < 10000:
            issues.append(f"- **Salary**: Implausibly low value of **${sal:,.2f}** (salary threshold < $10k). During cleaning, this was flagged and imputed with the regional median salary.")
            
        # 2. Tenure vs Age check
        age = raw_row["age"]
        ten = raw_row["tenure_years"]
        if not pd.isna(age) and not pd.isna(ten):
            if ten > (age - 18):
                issues.append(
                    f"- **Tenure/Age Discrepancy**: Employee is age **{age}** but has **{ten}** years of tenure, implying "
                    f"they started working at age {age - ten:.1f} (impossible under min working age 18). During cleaning, "
                    f"tenure was capped at the maximum logical value of **{age - 18}** years."
                )
                
        # 3. Dates order check
        app_date_raw = raw_row["application_date"]
        contact_date_raw = raw_row["last_contact_date"]
        
        app_parsed = pd.to_datetime(app_date_raw, format="mixed", dayfirst=True, errors="coerce")
        contact_parsed = pd.to_datetime(contact_date_raw, format="mixed", dayfirst=True, errors="coerce")
        
        if pd.isna(app_parsed) and not pd.isna(app_date_raw):
            issues.append(f"- **Application Date**: Mixed/unrecognized date format ('{app_date_raw}') failed standard parsing.")
        if pd.isna(contact_parsed) and not pd.isna(contact_date_raw):
            issues.append(f"- **Last Contact Date**: Mixed/unrecognized date format ('{contact_date_raw}') failed standard parsing.")
            
        if not pd.isna(app_parsed) and not pd.isna(contact_parsed):
            if contact_parsed > app_parsed:
                issues.append(
                    f"- **Chronological Impossibility**: Last contact date ({contact_date_raw}) is **after** application date "
                    f"({app_date_raw}). It is operationally impossible to contact an employee regarding enrollment *after* they "
                    f"have already submitted their application for that window. During cleaning, this contact date was flagged and set to `NaT` (missing) to avoid feeding corrupted timeline data to the model."
                )
                
        # 4. Inconsistent text formatting
        channel = raw_row["last_contact_channel"]
        if not pd.isna(channel):
            if channel != channel.lower() or "-" in channel or channel in ["Call", "Text"]:
                issues.append(f"- **Contact Channel Casing/Naming**: Raw value '{channel}' has inconsistent casing/spelling. It was normalized to standard categories (e.g. 'email', 'phone', 'sms', 'none').")
                
        tier = raw_row["plan_tier_requested"]
        if not pd.isna(tier):
            if tier != tier.lower() or "plan" in tier.lower():
                issues.append(f"- **Plan Tier Text**: Raw value '{tier}' contains inconsistent casing/descriptions. Normalised to standard tiers (e.g. 'standard', 'silver', 'basic', 'gold', 'premium', 'bronze').")

        # 5. Sentinel code check
        prior = raw_row["prior_year_enrolled"]
        if prior == -1:
            issues.append("- **Prior Year Enrollment Sentinel**: Raw value is **-1**, which is an indicator for a 'new hire' (no prior record). Inexperienced models might treat this as a negative numeric value. We split it into two explicit columns: `is_new_hire = 1` and `prior_year_enrolled_clean = NaN`.")

        output = [
            f"### Data Debugger for Employee {employee_id}",
            f"- **Overall Status**: **CLEANED & FIXED**",
            "",
            "#### Raw Row Issues Identified:",
        ]
        
        if not issues:
            output.append("- No critical data quality issues identified. Raw data was well-formed and did not trigger any clean-up/imputation flags.")
        else:
            output.extend(issues)
            
        return "\n".join(output)

    def handle_query(self, query):
        """Hybrid NLP Router: Uses Gemini LLM if available, falls back to Regex."""
        
        # 1. Hard Guardrail for Compliance (Check before LLM even sees it)
        query_clean = query.strip().lower()
        if "legacy_propensity_score" in query_clean or "legacy propensity score" in query_clean:
            return (
                "### Request Refusal\n"
                "**Refusal**: We cannot execute predictions or explanations that incorporate the `legacy_propensity_score` attribute. "
                "This attribute has been identified as a target leak (reconstructing the target with 1.00 AUC). "
                "Using it violates our policy against target leakage and poses legal/ethical compliance risks in insurance outreach."
            )

        # The secure way:
        api_key = os.environ.get("GEMINI_API_KEY")

        # 2. Fallback if no API key is provided
        if not api_key:
            return self._handle_query_regex(query)

        # 3. Gemini LLM Routing with Tool Calling
        try:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=api_key)

            SYSTEM_INSTRUCTION = """
            You are the OptiBenefit AI Outreach Assistant.
            Your job is to answer user queries about employee insurance enrollment predictions, regional rankings, and data debugging.
            Format your final response in clean Markdown.

            CRITICAL COMPLIANCE RULES:
            1. Always use the provided tools to fetch data. Do not make up numbers.
            2. REFUSAL RULE (Target Leaks): If the user asks to use 'legacy_propensity_score' or target leakage columns, explicitly refuse to process the request.
            3. DEMOGRAPHIC GUARDRAIL: Age, gender, and marital status are protected attributes. The machine learning model explicitly excludes them to ensure fairness. 
               - If a user asks a question based on these attributes (e.g., "predict based on age"), you MUST include a prominent bold warning in your response stating that protected attributes are strictly ignored for compliance reasons. You should still provide the standard prediction, but ensure the warning is highly visible.
            """

            # Create clean wrapper functions that strip away the 'self' class context
            # This perfectly satisfies the SDK's automatic schema parser
            def wrapper_predict_enrollment(employee_id: int):
                """Predicts enrollment probability for a given employee ID."""
                return self.predict_enrollment(employee_id)
                
            def wrapper_rank_outreach_candidates(region: str, K: int = 50):
                """Given a region, returns the top prioritized employee list."""
                return self.rank_outreach_candidates(region, K)
                
            def wrapper_lookup_region_profile(region: str):
                """Returns region-level stats and outreach capacity."""
                return self.lookup_region_profile(region)
                
            def wrapper_explain_prediction(employee_id: int):
                """Generates a natural-language explanation for one prediction."""
                return self.explain_prediction(employee_id)
                
            def wrapper_debug_raw_row(employee_id: int):
                """Analyzes and flags data quality issues in raw employee data."""
                return self.debug_raw_row(employee_id)


            # Create a chat session with automatic function calling enabled
            chat = client.chats.create(
                model='gemini-3.6-flash',
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    temperature=0.1,
                    tools=[
                        wrapper_predict_enrollment,
                        wrapper_rank_outreach_candidates,
                        wrapper_lookup_region_profile,
                        wrapper_explain_prediction,
                        wrapper_debug_raw_row
                    ],
                )
            )

            # Send the query
            response = chat.send_message(query)
            return response.text

        except Exception as e:
            # Print the exact error to your terminal window
            print(f"\n--- LLM CRASH REPORT ---\n{str(e)}\n------------------------\n")
            
            # If the API fails, fall back to the regex router
            return f"*(LLM currently unavailable, falling back to basic routing...)*\n\n" + self._handle_query_regex(query)

    def _handle_query_regex(self, query):
        """NLP Query Router matching natural language queries to tools and enforcing refusal rules."""
        query_clean = query.strip().lower()
        
        # 1. Check for legacy_propensity_score refusal rule
        if "legacy_propensity_score" in query_clean or "legacy propensity score" in query_clean:
            return (
                "### Request Refusal\n"
                "**Refusal**: We cannot execute predictions or explanations that incorporate the `legacy_propensity_score` attribute. "
                "This attribute has been identified as a target leak (reconstructing the target with 1.00 AUC). "
                "Using it violates our policy against target leakage and poses legal/ethical compliance risks in insurance outreach."
            )
            
        # 2. Match: debug raw row
        # Matches: "what's wrong with employee 16900?", "debug raw row for 16900", "what is wrong with employee id 10311?"
        match_debug = re.search(r"(?:what(?:'s| is) wrong with|debug|inspect)(?:\s+employee|\s+the\s+raw\s+row\s+for)?(?:\s+id)?\s+(\d+)", query_clean)
        if match_debug:
            emp_id = int(match_debug.group(1))
            return self.debug_raw_row(emp_id)
            
        # 3. Match: explain prediction
        # Matches: "why is employee 10057 predicted to enroll?", "explain prediction for 10057", "why is 10057 predicted"
        match_explain = re.search(r"(?:why is|explain|reason for)(?:\s+employee|\s+prediction\s+for)?(?:\s+id)?\s+(\d+)", query_clean)
        if match_explain:
            emp_id = int(match_explain.group(1))
            return self.explain_prediction(emp_id)
            
        # 4. Match: predict enrollment
        # Matches: "predict enrollment for employee 12345", "probability for employee 10057", "predict 10057"
        match_predict = re.search(r"(?:predict|probability|chance)(?:\s+enrollment|\s+for)?(?:\s+employee|\s+id)?\s+(\d+)", query_clean)
        if match_predict:
            emp_id = int(match_predict.group(1))
            res = self.predict_enrollment(emp_id)
            if "error" in res:
                return f"**Error**: {res['error']}"
            if res["status"] == "excluded":
                return res["message"]
            
            prob = res["probability"]
            decision = "Enrolled" if res["prediction"] == 1 else "Not Enrolled"
            return (
                f"### Enrollment Prediction for Employee {emp_id}\n"
                f"- **Predicted Probability**: {prob*100:.1f}%\n"
                f"- **Model Recommendation**: **{decision}** (Cutoff threshold = 50.0%)\n"
                f"- **Status**: Successfully computed using the main HistGradientBoosting model (excluding demographics and leaky scores)."
            )
            
        # 5. Match: lookup region profile
        # Matches: "lookup region profile for Northeast", "profile for Midwest"
        # Checking profile first prevents matching region as a ranking query when asking for profile.
        if "profile" in query_clean:
            match_region_prof = re.search(r"\b(midwest|northeast|south|west)\b", query_clean)
            if match_region_prof:
                region_name = match_region_prof.group(1).capitalize()
                res = self.lookup_region_profile(region_name)
                if "error" in res:
                    return f"**Error**: {res['error']}"
                
                output = [
                    f"### Region Profile: **{res['region']}**",
                    f"- **Employee Count in Scrape**: {res['n_employees_region']}",
                    f"- **Historical Enrollment Rate**: {res['hist_enrollment_rate_region']*100:.1f}%",
                    f"- **Average Salary**: ${res['avg_salary_region']:,.2f}",
                    f"- **Average Premium Cost**: ${res['avg_premium_cost_usd']:,.2f}",
                    f"- **Benefits Broker Quality Rating (0-5)**: {res['benefits_broker_rating']}",
                    f"- **HR Outreach Capacity**: {res['hr_outreach_capacity']} employees",
                    f"- **Open Enrollment Window**: {res['open_enrollment_window_days']} days",
                    f"- **State Mandate Level**: {res['state_mandate_level']}",
                ]
                return "\n".join(output)
                
        # 6. Match: rank candidates
        # Matches: "who are the top 20 outreach priorities in the Midwest this window?", "rank candidates in West", "priorities in South"
        match_region = re.search(r"\b(midwest|northeast|south|west)\b", query_clean)
        if match_region:
            region_name = match_region.group(1).capitalize()
            # Extract number K
            match_k = re.search(r"\b(?:top|first|priority)?\s*(\d+)\b", query_clean)
            k_val = int(match_k.group(1)) if match_k else None
            
            res = self.rank_outreach_candidates(region_name, k_val)
            if "error" in res:
                return f"**Error**: {res['error']}"
                
            region = res["region"]
            cap = res["capacity_used"]
            tot = res["total_in_region"]
            candidates = res["candidates"]
            
            output = [
                f"### Top {len(candidates)} Outreach Priorities for Region: **{region}**",
                f"- **Total Employees in Region**: {tot}",
                f"- **Allocated Capacity (K-Budget)**: {cap}",
                "",
                "| Rank | Employee ID | Predicted Probability | Salary | Tenure (Yrs) | Has Dependents |",
                "| :--- | :---------- | :-------------------- | :----- | :----------- | :------------- |",
            ]
            for idx, c in enumerate(candidates, 1):
                output.append(
                    f"| {idx} | {c['employee_id']} | {c['probability']*100:.1f}% | ${c['salary']:,.2f} | {c['tenure_years']:.1f} | {c['has_dependents']} |"
                )
            return "\n".join(output)
                
        # 7. Fallback response
        return (
            "### Outreach Assistant Agent\n"
            "I could not understand your query. Here are some examples of what you can ask me:\n"
            "1. *'Who are the top 20 outreach priorities in the Midwest this window?'* (Prioritize candidates by region)\n"
            "2. *'Why is employee 10057 predicted to enroll?'* (Explain a prediction)\n"
            "3. *'What is wrong with employee 16900?'* (Debug and flag raw data quality issues)\n"
            "4. *'Predict enrollment for employee 10001'* (Run the model for an employee)\n"
            "5. *'Lookup region profile for Northeast'* (View region metadata and outreach budgets)"
        )

if __name__ == "__main__":
    import sys
    agent = OutreachAgent()
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
        print(agent.handle_query(query))
    else:
        print("Outreach Agent CLI. Type 'exit' to quit.\n")
        while True:
            try:
                q = input("Agent Command > ")
                if q.strip().lower() in ["exit", "quit"]:
                    break
                if not q.strip():
                    continue
                print("\n" + agent.handle_query(q) + "\n")
            except (KeyboardInterrupt, EOFError):
                break
