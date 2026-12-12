# 🧠 StrokeGuard AI — ML-Based Stroke Risk Prediction

An end-to-end machine learning project that estimates a person's stroke risk from clinical and lifestyle data, with an interactive dashboard and per-patient explanations.

![Dashboard](screenshots/dashboard.png)

---

## 📌 Problem Statement
Stroke is one of the leading causes of death and disability worldwide. Early identification of high-risk individuals can enable preventive care. This project builds a screening tool that predicts stroke risk from routinely available patient attributes.

## ✨ Key Features
- **Imbalance-aware ML pipeline:** only ~4.9% of records are stroke cases; SMOTE is applied *inside* cross-validation (training folds only) to prevent data leakage
- **Model comparison:** Logistic Regression, Random Forest and Gradient Boosting evaluated with 5-fold stratified cross-validation
- **Recall-focused threshold tuning (F2 score):** missing a stroke is costlier than a false alarm
- **Explainability:** global permutation feature importance and a per-patient "Why this score?" what-if chart
- **Interactive dashboard:** EDA insights, risk gauge (Low / Moderate / High), lifestyle suggestions and downloadable patient report

## 🖼️ Screenshots
| Risk Assessment | Model Insights |
|---|---|
| ![Risk](screenshots/risk_assessment.png) | ![Model](screenshots/model_insights.png) |

## 📊 Results
Evaluated on a held-out, stratified 20% test set (1,022 patients).

| Model | CV ROC-AUC | Test ROC-AUC | Recall |
|---|---|---|---|
| **Logistic Regression** ✅ | **0.834** | **0.839** | **0.80** |
| Random Forest | 0.802 | 0.791 | 0.82 |
| Gradient Boosting | 0.798 | 0.793 | 0.78 |

**Selected model:** Logistic Regression (highest cross-validated ROC-AUC) · Precision 0.14 · F2 score 0.41

> **Why is precision low?** With only ~5% positives, catching ~80% of true stroke cases necessarily produces many false alarms. The threshold was tuned for recall because this is a screening tool, where a missed case is more harmful than a follow-up check.

**Key findings:** age is by far the strongest predictor (stroke rate rises from ~5% at ages 45–60 to over 20% at 75+), followed by glucose level, hypertension and heart disease.

## 🔬 Methodology
```
Raw data → Cleaning → Median imputation → Scaling + One-hot encoding
        → SMOTE (train folds only) → 5-fold CV model comparison
        → Threshold tuning (F2) → Evaluation on hold-out test set
        → Final model refit on all data → Streamlit deployment
```

## 🗂️ Dataset
[Kaggle Stroke Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset) — 5,110 records with age, gender, hypertension, heart disease, marital status, work type, residence type, average glucose level, BMI and smoking status.

## 📁 Project Structure
```
stroke-risk-predictor/
├── app.py                # Streamlit dashboard
├── src/train.py          # Training, evaluation and plots
├── data/                 # Dataset (CSV)
├── models/               # Saved model (stroke_model.joblib)
├── reports/              # Metrics and figures
├── screenshots/          # Images used in this README
└── requirements.txt
```

## 🚀 Run Locally
```bash
git clone https://github.com/sahithiradarapu/stroke-risk-predictor.git
cd stroke-risk-predictor
python -m venv venv
venv\Scripts\activate          # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt

python src/train.py            # optional: retrain the model
streamlit run app.py
```
Place `healthcare-dataset-stroke-data.csv` in the `data/` folder if it is not already there.

## 🛠️ Tech Stack
Python · pandas · NumPy · scikit-learn · imbalanced-learn · Plotly · Matplotlib · Streamlit

## ⚠️ Limitations
- Small, imbalanced public dataset; results may not generalise to other populations
- Not clinically validated — **educational project, not a medical device or diagnostic tool**
- Precision is low by design (recall-oriented threshold)

## 🔮 Future Work
- Hyperparameter tuning (Optuna) and gradient-boosting libraries such as XGBoost / LightGBM
- SHAP-based per-patient explanations
- Validation on additional clinical datasets and probability calibration

## 👤 Author
**Sahithi Radarapu** — B.Tech, 3rd Year  
[GitHub](https://github.com/sahithiradarapu)
