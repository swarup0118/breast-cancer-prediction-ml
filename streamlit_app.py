"""
Breast Cancer Prediction — Streamlit App
Run with:  streamlit run streamlit_app.py
"""
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="🩺 Cancer Prediction",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Load Artefacts ────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    model    = joblib.load("model/best_model.pkl")
    scaler   = joblib.load("model/scaler.pkl")
    features = joblib.load("model/feature_names.pkl")
    return model, scaler, features

model, scaler, feature_names = load_model()

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.title("🩺 Cancer Prediction App")
st.sidebar.markdown("""
**Input tumour measurements below.**  
All values are derived from digitised FNA (Fine Needle Aspirate) images.
""")

st.sidebar.markdown("---")
st.sidebar.subheader("📌 Feature Groups")
st.sidebar.markdown("""
- **_mean** : average of cell nuclei
- **_se**   : standard error
- **_worst**: largest (worst) value
""")

# ── Main UI ───────────────────────────────────────────────────────────────────
st.title("🩺 Breast Cancer Prediction System")
st.markdown("Predict whether a tumour is **Benign** or **Malignant** based on cell nucleus measurements.")
st.markdown("---")

# Split features into three groups
mean_feats  = [f for f in feature_names if f.endswith('_mean')]
se_feats    = [f for f in feature_names if f.endswith('_se')]
worst_feats = [f for f in feature_names if f.endswith('_worst')]

input_data = {}

tab1, tab2, tab3 = st.tabs(["Mean Features", "SE Features", "Worst Features"])

defaults = {
    "radius_mean": 14.13, "texture_mean": 19.27, "perimeter_mean": 91.97,
    "area_mean": 654.89, "smoothness_mean": 0.096, "compactness_mean": 0.104,
    "concavity_mean": 0.089, "concave points_mean": 0.048, "symmetry_mean": 0.181,
    "fractal_dimension_mean": 0.063, "radius_se": 0.405, "texture_se": 1.217,
    "perimeter_se": 2.866, "area_se": 40.34, "smoothness_se": 0.007,
    "compactness_se": 0.025, "concavity_se": 0.032, "concave points_se": 0.012,
    "symmetry_se": 0.021, "fractal_dimension_se": 0.004, "radius_worst": 16.27,
    "texture_worst": 25.68, "perimeter_worst": 107.26, "area_worst": 880.58,
    "smoothness_worst": 0.132, "compactness_worst": 0.254, "concavity_worst": 0.272,
    "concave points_worst": 0.115, "symmetry_worst": 0.290, "fractal_dimension_worst": 0.084,
}

def make_sliders(tab, feats):
    with tab:
        cols = st.columns(2)
        for i, feat in enumerate(feats):
            default = defaults.get(feat, 0.0)
            val = cols[i % 2].number_input(
                label=feat, min_value=0.0, max_value=5000.0,
                value=float(default), step=0.001, format="%.4f", key=feat
            )
            input_data[feat] = val

make_sliders(tab1, mean_feats)
make_sliders(tab2, se_feats)
make_sliders(tab3, worst_feats)

st.markdown("---")

# ── Predict ───────────────────────────────────────────────────────────────────
if st.button("🔬 Predict", type="primary", use_container_width=True):
    sample = pd.DataFrame([input_data]).reindex(columns=feature_names, fill_value=0)
    scaled = scaler.transform(sample)
    prediction = model.predict(scaled)[0]
    proba = model.predict_proba(scaled)[0] if hasattr(model, "predict_proba") else None

    st.markdown("---")
    if prediction == 1:
        st.error("### 🔴 Prediction: MALIGNANT")
        if proba is not None:
            st.metric("Malignant Probability", f"{proba[1]:.1%}")
    else:
        st.success("### 🟢 Prediction: BENIGN")
        if proba is not None:
            st.metric("Benign Probability", f"{proba[0]:.1%}")

    if proba is not None:
        col1, col2 = st.columns(2)
        col1.metric("Benign Confidence",    f"{proba[0]:.2%}")
        col2.metric("Malignant Confidence", f"{proba[1]:.2%}")

    st.markdown("""
    > ⚠️ **Disclaimer:** This tool is for educational and research purposes only.
    > Always consult a qualified medical professional for clinical decisions.
    """)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.caption("Built with Streamlit · Wisconsin Breast Cancer Diagnostic Dataset · sklearn + XGBoost")
