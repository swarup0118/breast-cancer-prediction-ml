"""
Breast Cancer Prediction — Flask REST API
Run with:  python flask_app.py
Endpoint : POST /predict  { "features": {...} }
"""
from flask import Flask, request, jsonify
import joblib
import pandas as pd
import numpy as np

app = Flask(__name__)

# ── Load Model Artefacts ──────────────────────────────────────────────────────
model        = joblib.load("model/best_model.pkl")
scaler       = joblib.load("model/scaler.pkl")
feature_names = joblib.load("model/feature_names.pkl")


@app.route("/", methods=["GET"])
def index():
    return jsonify({
        "status": "running",
        "model": "Breast Cancer Predictor",
        "usage": "POST /predict with JSON body {'features': {col: value, ...}}"
    })


@app.route("/predict", methods=["POST"])
def predict():
    try:
        body = request.get_json(force=True)
        features = body.get("features", {})

        # Build dataframe in correct column order
        sample = pd.DataFrame([features]).reindex(columns=feature_names, fill_value=0)
        scaled = scaler.transform(sample)

        prediction = int(model.predict(scaled)[0])
        label      = "Malignant" if prediction == 1 else "Benign"
        proba      = model.predict_proba(scaled)[0].tolist() \
                     if hasattr(model, "predict_proba") else None

        response = {
            "prediction": prediction,
            "label": label,
        }
        if proba:
            response["probabilities"] = {"Benign": round(proba[0], 4),
                                          "Malignant": round(proba[1], 4)}
        return jsonify(response)

    except Exception as e:
        return jsonify({"error": str(e)}), 400


if __name__ == "__main__":
    app.run(debug=True, port=5000)
