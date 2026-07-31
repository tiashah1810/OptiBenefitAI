"""
Flask API backend for the EnrollIQ Outreach Dashboard.
Run from the project root: python src/api/app.py
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'agent'))

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, brier_score_loss, accuracy_score
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.ensemble import HistGradientBoostingClassifier

from outreach_agent import OutreachAgent

app = Flask(__name__, static_folder='../../frontend', static_url_path='')
CORS(app)

agent = OutreachAgent(data_dir='data', model_dir='src/models')


def compute_metrics():
    df = agent.df_features.copy()
    target = "enrolled"
    usable_categorical = agent.usable_categorical
    features_clean = agent.features_clean

    df_model = df.copy()
    for col in usable_categorical:
        df_model[col] = df_model[col].fillna("missing")
        df_model[col] = agent.encoders[col].transform(df_model[[col]])

    X = df_model[features_clean]
    y = df_model[target]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )

    probs = agent.gbm.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)

    auc  = roc_auc_score(y_test, probs)
    brier = brier_score_loss(y_test, probs)
    acc  = accuracy_score(y_test, preds)

    # Calibration
    prob_true, prob_pred = calibration_curve(y_test, probs, n_bins=10)

    # Region breakdown
    df_test = df.loc[y_test.index].copy()
    df_test["pred_prob"] = probs
    df_test["pred_label"] = preds

    region_metrics = []
    for r, g in df_test.groupby("region"):
        r_auc = roc_auc_score(g[target], g["pred_prob"])
        cap_full = int(g["hr_outreach_capacity"].iloc[0])
        cap_test = max(1, int(round(cap_full * 0.25)))
        top_k = g.sort_values("pred_prob", ascending=False).head(cap_test)
        prec_k = float(top_k[target].mean())
        base_rate = float(g[target].mean())
        region_metrics.append({
            "region": r,
            "auc": round(r_auc, 4),
            "enrollment_rate": round(base_rate, 4),
            "precision_at_k": round(prec_k, 4),
            "capacity": cap_full,
        })

    # Incremental feature AUC (lightweight – no refit, just fixed set)
    feature_groups = [
        ("Demographics only",    ["age"]),
        ("+ Salary & Tenure",    ["age", "salary", "tenure_years"]),
        ("+ Has Dependents",     ["age", "salary", "tenure_years", "has_dependents"]),
        ("+ Prior Year",         ["age", "salary", "tenure_years", "has_dependents",
                                  "prior_year_enrolled_clean", "is_new_hire"]),
        ("All Clean Features",   features_clean),
    ]
    incremental = []
    for name, feats in feature_groups:
        feats_present = [f for f in feats if f in df_model.columns]
        Xg = df_model[feats_present]
        Xg_tr, Xg_te, yg_tr, yg_te = train_test_split(
            Xg, y, test_size=0.25, stratify=y, random_state=42
        )
        m = HistGradientBoostingClassifier(random_state=42, max_iter=100)
        m.fit(Xg_tr, yg_tr)
        auc_g = roc_auc_score(yg_te, m.predict_proba(Xg_te)[:, 1])
        incremental.append({"label": name, "auc": round(auc_g, 4)})

    # Feature importance via permutation on a small sample (fast)
    rng = np.random.RandomState(0)
    sample_idx = rng.choice(len(X_test), size=min(500, len(X_test)), replace=False)
    X_sample = X_test.iloc[sample_idx]
    y_sample = y_test.iloc[sample_idx]

    perm = permutation_importance(
        agent.gbm, X_sample, y_sample,
        n_repeats=5, random_state=0, scoring='roc_auc'
    )
    feat_imp = sorted(
        [{"feature": f, "importance": round(float(v), 4)}
         for f, v in zip(features_clean, perm.importances_mean)],
        key=lambda x: x["importance"], reverse=True
    )[:12]

    # Baselines
    majority_pred = np.ones(len(y_test))
    has_dep_raw = df.loc[y_test.index, "has_dependents"]
    dep_pred = (has_dep_raw == "Yes").astype(int).values
    dep_auc = roc_auc_score(y_test, dep_pred)

    return {
        "overall": {
            "auc":   round(auc, 4),
            "brier": round(brier, 4),
            "accuracy": round(acc, 4),
            "n_train": int(len(X_train)),
            "n_test":  int(len(X_test)),
            "enrollment_rate": round(float(y.mean()), 4),
        },
        "baselines": {
            "majority_auc": 0.5,
            "rule_auc": round(dep_auc, 4),
            "lr_auc": 0.8743,
        },
        "calibration": {
            "prob_pred": [round(float(v), 3) for v in prob_pred],
            "prob_true": [round(float(v), 3) for v in prob_true],
        },
        "regions": region_metrics,
        "incremental": incremental,
        "feature_importance": feat_imp,
    }


_METRICS = None

def get_metrics():
    global _METRICS
    if _METRICS is None:
        _METRICS = compute_metrics()
    return _METRICS


# ── Routes ─────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return send_from_directory(app.static_folder, 'index.html')

@app.route('/api/metrics')
def api_metrics():
    try:
        return jsonify(get_metrics())
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/query', methods=['POST'])
def api_query():
    data = request.get_json()
    query = data.get("query", "").strip()
    if not query:
        return jsonify({"error": "No query provided"}), 400
    return jsonify({"query": query, "response": agent.handle_query(query)})

@app.route('/api/predict/<int:employee_id>')
def api_predict(employee_id):
    res = agent.predict_enrollment(employee_id)
    return jsonify(res), (404 if "error" in res else 200)

@app.route('/api/explain/<int:employee_id>')
def api_explain(employee_id):
    return jsonify({"employee_id": employee_id, "explanation": agent.explain_prediction(employee_id)})

@app.route('/api/debug/<int:employee_id>')
def api_debug(employee_id):
    return jsonify({"employee_id": employee_id, "debug": agent.debug_raw_row(employee_id)})

@app.route('/api/rank/<region>')
def api_rank(region):
    k = request.args.get('k')
    return jsonify(agent.rank_outreach_candidates(region, int(k) if k else None))

@app.route('/api/region/<region>')
def api_region(region):
    res = agent.lookup_region_profile(region)
    return jsonify(res), (404 if "error" in res else 200)


if __name__ == '__main__':
    print("Starting EnrollIQ Dashboard API...")
    print("Open  →  http://localhost:5000")
    app.run(debug=False, port=5000, host='0.0.0.0')
