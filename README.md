# 🩺 Breast Cancer Prediction — End-to-End Machine Learning Project

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange.svg)](https://scikit-learn.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-green.svg)](https://xgboost.readthedocs.io)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)](https://streamlit.io)

---

## 📋 Project Overview

A complete end-to-end machine learning project that predicts whether a breast tumour is **Benign** or **Malignant** based on 30 numerical features extracted from Fine Needle Aspirate (FNA) biopsy images.

---

## 📁 Project Structure

```
cancer_prediction/
├── cancer_prediction.ipynb    # Full Jupyter Notebook (main deliverable)
├── streamlit_app.py           # Streamlit web app
├── flask_app.py               # Flask REST API
├── requirements.txt           # Python dependencies
├── Cancer_Prediction.csv      # Dataset
├── model/
│   ├── best_model.pkl         # Saved best model
│   ├── scaler.pkl             # Fitted StandardScaler
│   └── feature_names.pkl      # Feature column order
└── plots/
    ├── 01_class_distribution.png
    ├── 02_heatmap.png
    ├── 03_top_correlations.png
    ├── 04_distributions.png
    ├── 05_histograms.png
    ├── 06_boxplots.png
    ├── 07_pairplot.png
    ├── 08_model_comparison.png
    ├── 09_feature_importance.png
    └── 10_roc_curves.png
```

---

## 📊 Dataset

| Property | Value |
|----------|-------|
| Source | UCI Wisconsin Breast Cancer Diagnostic |
| Samples | 569 |
| Features | 30 numeric |
| Target | `diagnosis` (B = Benign, M = Malignant) |
| Class balance | 63% Benign / 37% Malignant |

---

## 🤖 Models Trained

| Model | Typical Accuracy |
|-------|-----------------|
| Logistic Regression | ~97% |
| Decision Tree | ~93% |
| **Random Forest** | **~97-98%** |
| SVM (RBF) | ~97% |
| KNN | ~96% |
| Naive Bayes | ~94% |
| **XGBoost** | **~97-98%** |

---

## 🚀 Quick Start

### 1. Clone & Install
```bash
git clone https://github.com/YOUR_USERNAME/cancer-prediction.git
cd cancer-prediction
pip install -r requirements.txt
```

### 2. Run Jupyter Notebook
```bash
jupyter notebook cancer_prediction.ipynb
```

### 3. Run Streamlit App
```bash
# First run the notebook to generate model/best_model.pkl
streamlit run streamlit_app.py
```

### 4. Run Flask API
```bash
python flask_app.py
# Test with:
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": {"radius_mean": 17.99, "texture_mean": 10.38, ...}}'
```

---

## 📈 Key Results

- **Best Model**: Random Forest / XGBoost (≥97% test accuracy)
- **Top Predictors**: `concave points_worst`, `perimeter_worst`, `radius_worst`
- **Hyperparameter Tuning**: GridSearchCV with 5-fold cross-validation

---

## 🌍 Deployment Options

### Streamlit Cloud (recommended for demos)
1. Push to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your repo and set `streamlit_app.py` as the entry point

### Render / Railway (Flask API)
1. Add a `Procfile`: `web: gunicorn flask_app:app`
2. Connect your GitHub repo to Render/Railway
3. Set env var `PORT=5000`

### Docker
```dockerfile
FROM python:3.10-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
EXPOSE 8501
CMD ["streamlit", "run", "streamlit_app.py", "--server.port=8501"]
```

---

## 🔑 Key Insights

1. **"Worst" features** (largest values in the image) are more predictive than mean or SE features.
2. **High multicollinearity** exists among geometric features (radius, perimeter, area) — PCA could help.
3. **Ensemble methods** (RF, XGBoost) outperform simple classifiers consistently.
4. **SHAP values** would improve clinical explainability in a production system.

---

## 🚀 Future Work

- [ ] SHAP explainability dashboard
- [ ] SMOTE for imbalance handling
- [ ] CNN on raw histopathology images
- [ ] Dockerised deployment with CI/CD

---

## ⚠️ Disclaimer

This project is for **educational purposes only**. It must not be used as a substitute for professional medical diagnosis.

---

## 📄 License

MIT License — see `LICENSE` for details.
