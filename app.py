"""
app.py
Flask backend serving all 6 ML model prediction endpoints.
Run:  python app.py
Then: http://localhost:5000
"""

import os
import numpy as np
import joblib
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")

def load(name):
    return joblib.load(os.path.join(MODELS_DIR, name))

def safe_float(val):
    try:
        if val is None or str(val).strip() == "":
            return 0.0
        return float(val)
    except (ValueError, TypeError):
        return 0.0


# ─── Frontend ─────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


# ─── 1. SLR — Insurance Premium from Age ─────────────────────────────────────
@app.route("/api/predict/slr", methods=["POST"])
def predict_slr():
    try:
        data = request.get_json()
        age = safe_float(data.get("age"))
        model = load("slr_model.pkl")
        pred = float(model.predict([[age]])[0])
        return jsonify({"success": True, "prediction": round(pred, 2),
                        "label": f"Estimated Premium: ₹{pred:,.2f}"})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400


# ─── 2. LLR — Diabetes Prediction ────────────────────────────────────────────
@app.route("/api/predict/llr", methods=["POST"])
def predict_llr():
    try:
        data = request.get_json()
        artifact = load("llr_model.pkl")
        pipeline = artifact["pipeline"]
        feature_names = artifact["feature_names"]
        features = [safe_float(data.get(f)) for f in feature_names]
        pred = int(pipeline.predict([features])[0])
        prob = pipeline.predict_proba([features])[0][pred] * 100
        label = "Diabetic" if pred == 1 else "Non-Diabetic"
        return jsonify({"success": True, "prediction": pred,
                        "label": f"{label} ({prob:.1f}% confidence)",
                        "feature_names": feature_names})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400


# ─── 3. KNN — Heart Disease Prediction ───────────────────────────────────────
@app.route("/api/predict/knn", methods=["POST"])
def predict_knn():
    try:
        data = request.get_json()
        artifact = load("knn_model.pkl")
        pipeline = artifact["pipeline"]
        feature_names = artifact["feature_names"]
        features = [safe_float(data.get(f)) for f in feature_names]
        pred = int(pipeline.predict([features])[0])
        prob = pipeline.predict_proba([features])[0][pred] * 100
        label = "Heart Disease Detected" if pred == 1 else "No Heart Disease"
        return jsonify({"success": True, "prediction": pred,
                        "label": f"{label} ({prob:.1f}% confidence)",
                        "feature_names": feature_names})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400


# ─── 4. SVM — Cancer Diagnosis ───────────────────────────────────────────────
@app.route("/api/predict/svm", methods=["POST"])
def predict_svm():
    try:
        data = request.get_json()
        artifact = load("svm_model.pkl")
        pipeline = artifact["pipeline"]
        feature_names = artifact["feature_names"]
        le = artifact["label_encoder"]
        features = [safe_float(data.get(f)) for f in feature_names]
        pred_idx = int(pipeline.predict([features])[0])
        prob = pipeline.predict_proba([features])[0][pred_idx] * 100
        label = le.inverse_transform([pred_idx])[0]
        readable = "Malignant (Cancerous)" if label == "M" else "Benign (Non-Cancerous)"
        return jsonify({"success": True, "prediction": pred_idx,
                        "label": f"{readable} ({prob:.1f}% confidence)",
                        "feature_names": feature_names})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400


# ─── 5. MLR — Insurance Charges ──────────────────────────────────────────────
@app.route("/api/predict/mlr", methods=["POST"])
def predict_mlr():
    try:
        data = request.get_json()
        artifact = load("mlr_model.pkl")
        model = artifact["model"]
        feature_names = artifact["feature_names"]

        # Build feature vector with one-hot support
        age = safe_float(data.get("age", 30))
        bmi = safe_float(data.get("bmi", 25))
        children = int(safe_float(data.get("children", 0)))
        sex = data.get("sex", "male").lower()
        smoker = data.get("smoker", "no").lower()
        region = data.get("region", "northeast").lower()

        row = {}
        for fn in feature_names:
            fn_lower = fn.lower()
            if fn_lower == "age":         row[fn] = age
            elif fn_lower == "bmi":       row[fn] = bmi
            elif fn_lower == "children":  row[fn] = children
            elif "sex_" in fn_lower:      row[fn] = 1.0 if sex in fn_lower else 0.0
            elif "smoker_" in fn_lower:   row[fn] = 1.0 if smoker in fn_lower else 0.0
            elif "region_" in fn_lower:   row[fn] = 1.0 if region in fn_lower else 0.0
            else:                         row[fn] = 0.0

        features = [row[fn] for fn in feature_names]
        pred = float(model.predict([features])[0])
        return jsonify({"success": True, "prediction": round(pred, 2),
                        "label": f"Estimated Charges: ${pred:,.2f}"})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400


# ─── 6. PLR — Ice Cream Profit from Temperature ──────────────────────────────
@app.route("/api/predict/plr", methods=["POST"])
def predict_plr():
    try:
        data = request.get_json()
        temperature = safe_float(data.get("temperature"))
        artifact = load("plr_model.pkl")
        pipeline = artifact["pipeline"]
        pred = float(pipeline.predict([[temperature]])[0])
        return jsonify({"success": True, "prediction": round(pred, 2),
                        "label": f"Predicted Revenue: ${pred:,.2f}"})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400


# ─── Feature Names (for dynamic form building) ────────────────────────────────
@app.route("/api/features/<model_name>", methods=["GET"])
def get_features(model_name):
    try:
        artifact = load(f"{model_name}_model.pkl")
        if isinstance(artifact, dict) and "feature_names" in artifact:
            return jsonify({"success": True, "feature_names": artifact["feature_names"]})
        return jsonify({"success": False, "error": "No feature names stored"})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400


if __name__ == "__main__":
    print("Starting ML Prediction API on http://localhost:5000")
    app.run(debug=True, host="0.0.0.0", port=5000)
