# =======================
# app.py — FINAL VERSION
# =======================
# Visa Transaction Intelligence System (VTIS)
# Flask app combining ML model, user behavior profiling, and geolocation risk scoring.

from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import joblib
import os, random
from datetime import datetime

# ---------- SETUP ----------
# ---------- SETUP ----------
app = Flask(__name__)
MODEL_DIR = "model"
DATA_DIR = "data"

# Try loading model and data safely
try:
    model = joblib.load(os.path.join(MODEL_DIR, "fraud_model_rf.pkl"))
    scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
    print("✅ Loaded trained model and scaler")
except Exception as e:
    print(f"⚠️ Model files missing — using default dummy model. ({e})")
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
    model = RandomForestClassifier()
    scaler = StandardScaler()

try:
    BASE_DF = pd.read_csv(os.path.join(DATA_DIR, "creditcard.csv"))
    users_df = pd.read_csv(os.path.join(DATA_DIR, "user_profiles.csv"))
    geo_df = pd.read_csv(os.path.join(DATA_DIR, "geo_data.csv"))
    print("✅ Loaded base data successfully.")
except Exception as e:
    print(f"⚠️ Data files missing — using fallback values. ({e})")
    BASE_DF = pd.DataFrame({"Time":[0], "Amount":[0]})
    users_df = pd.DataFrame({"user_id":["user_1"], "avg_amount":[50], "std_amount":[10], "avg_hour":[12]})
    geo_df = pd.DataFrame({"country_code":["IN"], "region_risk":[0.2]})

USER_PROFILES = users_df.set_index("user_id").T.to_dict()
GEO_RISK = geo_df.set_index("country_code")["region_risk"].to_dict()


# ---------- BEHAVIOR ANALYTICS ----------
def behavior_anomaly_score(user_id, amount, hour):
    """Return 0–1 anomaly score based on user's spending pattern & transaction hour."""
    if user_id not in USER_PROFILES:
        return 0.35  # unknown user default risk
    
    prof = USER_PROFILES[user_id]
    z = abs((amount - prof["avg_amount"]) / (prof["std_amount"] + 1e-6))
    amt_score = min(1.0, z / 3.0)
    
    time_diff = abs(hour - prof["avg_hour"])
    if time_diff > 12:
        time_diff = 24 - time_diff
    time_score = time_diff / 12.0
    
    # weighted average: 70% amount pattern, 30% time pattern
    return float((amt_score * 0.7) + (time_score * 0.3))

# ---------- GEO RISK ----------
def geo_risk_score(country):
    """Return regional baseline risk 0–1."""
    return GEO_RISK.get(country, 0.25)

# ---------- MODEL PREDICTION ----------
def predict_risk(features_dict):
    """
    Return fraud probability (0–1) using a realistic base row from the Kaggle data.
    """
    base_df = pd.read_csv(os.path.join(DATA_DIR, "creditcard.csv"))
    # pick a random real row so V1–V28 distribution is realistic
    random_row = BASE_DF.sample(1).drop(columns=["Class"]).reset_index(drop=True)
    # override Time and Amount with user-supplied ones
    random_row.loc[0, "Time"] = float(features_dict.get("Time", 0))
    random_row.loc[0, "Amount"] = float(features_dict.get("Amount", 0))

    # scale those two columns exactly like training
    random_row[["Time", "Amount"]] = scaler.transform(random_row[["Time", "Amount"]])

    proba = model.predict_proba(random_row)[:, 1][0]
    return float(proba)


# ---------- ROUTES ----------
@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    # --- Read form fields ---
    user_id = request.form.get("user_id", "user_1")
    country = request.form.get("country", "IN")
    try:
        amount = float(request.form.get("amount", "0"))
    except:
        amount = 0.0
    try:
        hour = int(request.form.get("hour", "0"))
        if hour < 0 or hour > 23:
            hour = hour % 24
    except:
        hour = 0

    features = {"Time": float(request.form.get("time", 0)), "Amount": amount}
    for i in range(1,29):
        v = request.form.get(f"V{i}")
        if v:
            try:
                features[f"V{i}"] = float(v)
            except:
                features[f"V{i}"] = 0.0

    # --- Compute scores ---
    model_score = predict_risk(features)
    behavior_score = behavior_anomaly_score(user_id, amount, hour)
    geo_score = geo_risk_score(country)
    final_risk = 0.6*model_score + 0.3*behavior_score + 0.1*geo_score
    final_risk = max(0.0, min(1.0, final_risk))

    # --- Verdict logic ---
    if final_risk > 0.8:
        verdict = "Likely Fraud"
        color = "danger"
        emoji = "🚨"
    elif final_risk > 0.5:
        verdict = "Suspicious - Review"
        color = "warn"
        emoji = "⚠️"
    else:
        verdict = "Low Risk"
        color = "safe"
        emoji = "✅"

    resp = {
        "model_score": round(model_score,4),
        "behavior_score": round(behavior_score,4),
        "geo_score": round(geo_score,4),
        "final_risk": round(final_risk,4),
        "verdict": verdict,
        "emoji": emoji,
        "color": color
    }
    print(f"Alert: [{verdict}] User: {user_id} | ₹{amount} | {country} | Risk: {final_risk:.3f}")
    # --- Render result ---
    return render_template(
        "result.html",
        result=resp,
        user_id=user_id,
        country=country,
        now=datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    )

# ---------- API ENDPOINT ----------
@app.route("/api/predict", methods=["POST"])
def api_predict():
    j = request.json or {}
    user_id = j.get("user_id", "user_1")
    country = j.get("country", "IN")
    try:
        amount = float(j.get("amount", 0))
    except:
        amount = 0.0
    try:
        hour = int(j.get("hour", 0))
        if hour < 0 or hour > 23:
            hour = hour % 24
    except:
        hour = 0

    features = j.get("features", {})
    if "Time" not in features:
        features["Time"] = 0
    features["Amount"] = amount

    model_score = predict_risk(features)
    behavior_score = behavior_anomaly_score(user_id, amount, hour)
    geo_score = geo_risk_score(country)
    final_risk = 0.6*model_score + 0.3*behavior_score + 0.1*geo_score
    final_risk = max(0.0, min(1.0, final_risk))

    verdict = "Likely Fraud" if final_risk>0.8 else ("Suspicious - Review" if final_risk>0.5 else "Low Risk")

    return jsonify({
        "model_score": round(model_score,4),
        "behavior_score": round(behavior_score,4),
        "geo_score": round(geo_score,4),
        "final_risk": round(final_risk,4),
        "verdict": verdict
    })

# ---------- MAIN ----------
if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)

