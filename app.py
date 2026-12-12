"""StrokeGuard AI - professional dashboard.  Run: streamlit run app.py"""
import json
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).parent
st.set_page_config(page_title="StrokeGuard AI", page_icon="🧠", layout="wide")

st.markdown("""<style>
.block-container{padding-top:1.4rem;max-width:1250px}
.hero{background:linear-gradient(120deg,#0f2b5b,#2a6fdb 60%,#38bdf8);padding:26px 32px;
      border-radius:18px;color:#fff;margin-bottom:20px}
.hero h1{margin:0;font-size:2rem;color:#fff}.hero p{margin:6px 0 0;opacity:.92}
.card{background:var(--secondary-background-color);border-radius:14px;padding:16px 18px;
      border:1px solid rgba(128,128,128,.2);height:100%}
.kpi{font-size:1.9rem;font-weight:700;color:#2a6fdb;line-height:1.15}
.kpi-l{font-size:.75rem;opacity:.7;text-transform:uppercase;letter-spacing:.06em}
.tag{display:inline-block;padding:4px 12px;border-radius:999px;font-weight:600;
     font-size:.82rem;margin:3px 4px 3px 0;background:rgba(220,38,38,.12);color:#dc2626}
.tag.ok{background:rgba(22,163,74,.12);color:#16a34a}
</style>""", unsafe_allow_html=True)

FEATURES = ["age", "avg_glucose_level", "bmi", "gender", "hypertension", "heart_disease",
            "ever_married", "work_type", "Residence_type", "smoking_status"]
LABELS = {"age": "Age", "avg_glucose_level": "Glucose", "bmi": "BMI", "gender": "Gender",
          "hypertension": "Hypertension", "heart_disease": "Heart disease",
          "ever_married": "Marital status", "work_type": "Work type",
          "Residence_type": "Residence", "smoking_status": "Smoking"}


@st.cache_resource
def load_bundle():
    return joblib.load(ROOT / "models" / "stroke_model.joblib")


@st.cache_data
def load_data():
    p = ROOT / "data" / "healthcare-dataset-stroke-data.csv"
    return pd.read_csv(p) if p.exists() else None


@st.cache_data
def load_metrics():
    p = ROOT / "reports" / "metrics.json"
    return json.loads(p.read_text()) if p.exists() else None


bundle, df, M = load_bundle(), load_data(), load_metrics()
model, THR = bundle["model"], bundle["threshold"]

REF = {"age": 43, "avg_glucose_level": 92.0, "bmi": 28.0, "gender": "Female", "hypertension": "0",
       "heart_disease": "0", "ever_married": "Yes", "work_type": "Private",
       "Residence_type": "Urban", "smoking_status": "never smoked"}
if df is not None:
    for c in ("age", "avg_glucose_level", "bmi"):
        REF[c] = float(df[c].median())


def style(fig, h=320):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=40, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig


def kpi(col, label, value):
    col.markdown(f'<div class="card"><div class="kpi-l">{label}</div>'
                 f'<div class="kpi">{value}</div></div>', unsafe_allow_html=True)


def predict(row):
    return float(model.predict_proba(pd.DataFrame([row])[FEATURES])[0, 1])


def hero(title, sub):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{sub}</p></div>', unsafe_allow_html=True)


# ------------------------------------------------------------------ pages
def page_dashboard():
    hero("🧠 StrokeGuard AI", "Machine-learning stroke risk screening · data insights · explainable predictions")
    if df is None:
        st.info("Put the dataset in the data/ folder to see population insights.")
        return
    d = df.copy()
    c = st.columns(4)
    kpi(c[0], "Patients analysed", f"{len(d):,}")
    kpi(c[1], "Stroke prevalence", f"{d.stroke.mean():.1%}")
    kpi(c[2], "Avg age (stroke cases)", f"{d[d.stroke == 1].age.mean():.0f} yrs")
    kpi(c[3], "Best model ROC-AUC", f"{M['results'][M['best_model']]['test_roc_auc']:.2f}" if M else "-")
    st.write("")

    d["Outcome"] = d.stroke.map({0: "No stroke", 1: "Stroke"})
    cmap = {"No stroke": "#93c5fd", "Stroke": "#dc2626"}
    d["Age group"] = pd.cut(d.age, [0, 18, 30, 45, 60, 75, 100],
                            labels=["<18", "18-30", "30-45", "45-60", "60-75", "75+"])
    a, b = st.columns(2)
    g = d.groupby("Age group", observed=True).stroke.mean().mul(100).reset_index()
    a.plotly_chart(style(px.bar(g, x="Age group", y="stroke", title="Stroke rate by age group (%)",
                                color_discrete_sequence=["#2a6fdb"], labels={"stroke": "%"})), width="stretch")
    b.plotly_chart(style(px.pie(d, names="Outcome", hole=.6, title="Class imbalance",
                                color="Outcome", color_discrete_map=cmap)),
                   width="stretch")

    a, b = st.columns(2)
    rows = []
    for col, lab in (("hypertension", "Hypertension"), ("heart_disease", "Heart disease")):
        for v, n in ((0, "No"), (1, "Yes")):
            rows.append({"Factor": lab, "Present": n, "Stroke rate %": d[d[col] == v].stroke.mean() * 100})
    for v, s in d.groupby("smoking_status").stroke.mean().items():
        rows.append({"Factor": "Smoking", "Present": v, "Stroke rate %": s * 100})
    a.plotly_chart(style(px.bar(pd.DataFrame(rows), x="Factor", y="Stroke rate %", color="Present", barmode="group",
                                title="Stroke rate by risk factor")), width="stretch")
    b.plotly_chart(style(px.box(d, x="Outcome", y="avg_glucose_level", color="Outcome", color_discrete_map=cmap,
                                category_orders={"Outcome": ["No stroke", "Stroke"]},
                                title="Glucose level vs stroke",
                                labels={"avg_glucose_level": "Glucose (mg/dL)", "Outcome": ""}).update_layout(showlegend=False)), width="stretch")


def page_predict():
    hero("🔍 Risk Assessment", "Enter patient details to get an explainable stroke risk estimate")
    with st.form("patient"):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**Demographics**")
            age = st.slider("Age", 1, 100, 58)
            gender = st.radio("Gender", ["Male", "Female"], horizontal=True)
            married = st.radio("Ever married", ["Yes", "No"], horizontal=True)
            res = st.radio("Residence", ["Urban", "Rural"], horizontal=True)
        with c2:
            st.markdown("**Clinical**")
            glucose = st.slider("Avg glucose (mg/dL)", 50, 300, 130)
            height = st.number_input("Height (cm)", 100, 220, 170)
            weight = st.number_input("Weight (kg)", 20, 200, 78)
            hyp = st.toggle("Hypertension")
            heart = st.toggle("Heart disease")
        with c3:
            st.markdown("**Lifestyle**")
            smoke = st.selectbox("Smoking", ["never smoked", "formerly smoked", "smokes", "Unknown"])
            work = st.selectbox("Work type", ["Private", "Self-employed", "Govt_job", "children", "Never_worked"])
        run = st.form_submit_button("Assess risk", type="primary", width="stretch")

    if not run:
        st.info("Fill in the form and press **Assess risk**.")
        return

    bmi = round(weight / (height / 100) ** 2, 1)
    row = {"age": age, "avg_glucose_level": float(glucose), "bmi": bmi, "gender": gender,
           "hypertension": str(int(hyp)), "heart_disease": str(int(heart)), "ever_married": married,
           "work_type": work, "Residence_type": res, "smoking_status": smoke}
    p = predict(row)
    level, color = (("HIGH", "#dc2626") if p >= THR else ("MODERATE", "#f59e0b") if p >= THR / 2
                    else ("LOW", "#16a34a"))

    left, right = st.columns([1, 1.15])
    with left:
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=p * 100, number={"suffix": "%", "font": {"size": 44}},
            title={"text": f"<b>{level} RISK</b>", "font": {"color": color, "size": 22}},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": color},
                   "steps": [{"range": [0, THR * 50], "color": "#d1fae5"},
                             {"range": [THR * 50, THR * 100], "color": "#fef3c7"},
                             {"range": [THR * 100, 100], "color": "#fee2e2"}]}))
        st.plotly_chart(style(fig, 300), width="stretch")
        st.caption(f"BMI {bmi} · Decision threshold {THR:.0%} (tuned for high recall)")

    with right:
        delta = {LABELS[k]: p - predict({**row, k: REF[k]}) for k in FEATURES}
        s = pd.Series(delta).sort_values()
        fig = go.Figure(go.Bar(x=s.values * 100, y=s.index, orientation="h",
                               marker_color=["#dc2626" if v > 0 else "#16a34a" for v in s.values]))
        fig.update_layout(title="Why this score? (impact vs. typical patient, % points)")
        st.plotly_chart(style(fig, 300), width="stretch")

    flags = [t for t, ok in [("Age 60+", age >= 60), ("High glucose", glucose >= 140), ("Obese BMI", bmi >= 30),
                             ("Hypertension", hyp), ("Heart disease", heart), ("Current smoker", smoke == "smokes")] if ok]
    st.markdown("**Risk factors present:** " + ("".join(f'<span class="tag">{f}</span>' for f in flags)
                or '<span class="tag ok">None of the major flags</span>'), unsafe_allow_html=True)

    tips = []
    if hyp or age >= 60: tips.append("Monitor blood pressure regularly and follow your doctor's advice.")
    if glucose >= 140: tips.append("Get a fasting glucose / HbA1c test to check for diabetes.")
    if bmi >= 30: tips.append("A balanced diet and regular activity can lower BMI and stroke risk.")
    if smoke == "smokes": tips.append("Quitting smoking significantly reduces stroke risk.")
    if heart: tips.append("Keep regular cardiology follow-ups.")
    tips = tips or ["Maintain a healthy lifestyle: exercise, balanced diet, no smoking."]
    with st.expander("💡 General lifestyle suggestions", expanded=True):
        for t in tips: st.write("• " + t)

    report = (f"StrokeGuard AI - Screening Report\nGenerated: {datetime.now():%d %b %Y %H:%M}\n\n"
              + "\n".join(f"{LABELS[k]}: {row[k]}" for k in FEATURES)
              + f"\n\nRisk score: {p:.1%}\nRisk level: {level}\nFlags: {', '.join(flags) or 'None'}\n\n"
              "Educational tool only - not a medical diagnosis.")
    st.download_button("⬇️ Download report", report, "stroke_risk_report.txt")
    st.warning("Educational screening aid built on a public dataset. Not a medical diagnosis.")


def page_model():
    hero("📊 Model Insights", "How the models were trained, compared and evaluated")
    if not M:
        st.info("Run python src/train.py first.")
        return
    best = M["results"][M["best_model"]]
    st.success(f"Selected model: **{M['best_model']}** (highest cross-validated ROC-AUC)")
    c = st.columns(4)
    for col, (lab, k) in zip(c, [("ROC-AUC", "test_roc_auc"), ("Recall", "test_recall"),
                                 ("Precision", "test_precision"), ("F2 score", "test_f2")]):
        kpi(col, lab, f"{best[k]:.2f}")
    st.write("")
    res = pd.DataFrame(M["results"]).T.reset_index().rename(columns={"index": "Model"})
    a, b = st.columns([1.2, 1])
    long = res.melt("Model", ["test_roc_auc", "test_recall", "test_precision"], "Metric", "Score")
    long["Metric"] = long["Metric"].map({"test_roc_auc": "ROC-AUC", "test_recall": "Recall",
                                         "test_precision": "Precision"})
    a.plotly_chart(style(px.bar(long, x="Model", y="Score", color="Metric", barmode="group",
                                title="Model comparison (test set)")), width="stretch")
    imp = pd.Series(bundle["importance"]).sort_values()
    imp.index = [LABELS[i] for i in imp.index]
    b.plotly_chart(style(px.bar(imp, orientation="h", title="Feature importance",
                                color_discrete_sequence=["#2a6fdb"],
                                labels={"index": "", "value": "Importance (drop in AUC)"}).update_layout(showlegend=False)),
                   width="stretch")
    a, b, c = st.columns(3)
    for col, f in ((a, "roc_curves.png"), (b, "pr_curve.png"), (c, "confusion_matrix.png")):
        if (ROOT / "reports" / f).exists():
            col.image(str(ROOT / "reports" / f), width="stretch")
    with st.expander("Full results table"):
        st.dataframe(res.round(3), width="stretch")


def page_about():
    hero("ℹ️ About the project", "Methodology, limitations and tech stack")
    st.markdown("""
**Dataset:** Kaggle Stroke Prediction Dataset, 5,110 patient records with about 4.9% stroke cases.

**Pipeline:** data cleaning → median imputation → scaling and one-hot encoding → SMOTE on training folds only →
5-fold stratified cross-validation → model comparison → threshold tuning with the F2 score (recall-focused).

**Models compared:** Logistic Regression, Random Forest, Gradient Boosting.

**Explainability:** permutation feature importance (global) and a what-if impact chart (per patient).

**Tech stack:** Python, pandas, scikit-learn, imbalanced-learn, Plotly, Streamlit.

**Limitations:** small and imbalanced public dataset, not clinically validated, precision is low by design
because the threshold favours catching true stroke cases.

**Disclaimer:** educational project, not a medical device.
""")


# ------------------------------------------------------------------ navigation
with st.sidebar:
    st.markdown("## 🧠 StrokeGuard AI")
    st.caption("ML-powered stroke risk screening")
    page = st.radio("Navigate", ["🏠 Dashboard", "🔍 Risk Assessment", "📊 Model Insights", "ℹ️ About"],
                    label_visibility="collapsed")
    st.divider()
    st.caption(f"Model: **{bundle['name']}**")
    st.caption("Not a medical device.")

{"🏠 Dashboard": page_dashboard, "🔍 Risk Assessment": page_predict,
 "📊 Model Insights": page_model, "ℹ️ About": page_about}[page]()
