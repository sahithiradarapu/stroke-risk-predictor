"""Train, compare and save the stroke risk model.

Usage:  python src/train.py
Needs:  data/healthcare-dataset-stroke-data.csv  (Kaggle: fedesoriano/stroke-prediction-dataset)
"""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, PrecisionRecallDisplay,
                             average_precision_score, f1_score, fbeta_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "healthcare-dataset-stroke-data.csv"
SEED = 42

NUM = ["age", "avg_glucose_level", "bmi"]
CAT = ["gender", "hypertension", "heart_disease", "ever_married",
       "work_type", "Residence_type", "smoking_status"]
TARGET = "stroke"


def load():
    df = pd.read_csv(DATA).drop(columns=["id"], errors="ignore")
    df = df[df["gender"] != "Other"].copy()
    for c in ("hypertension", "heart_disease"):
        df[c] = df[c].astype(str)
    return df


def make_pipeline(model):
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
    ])
    return Pipeline([("pre", pre), ("smote", SMOTE(random_state=SEED)), ("clf", model)])


def best_threshold(y, p):
    """Threshold maximising F2 (recall counts 2x more than precision - missing a stroke is costly)."""
    prec, rec, thr = precision_recall_curve(y, p)
    f2 = 5 * prec * rec / np.clip(4 * prec + rec, 1e-9, None)
    return float(thr[np.nanargmax(f2[:-1])])


def metrics(y, p, thr):
    pred = (p >= thr).astype(int)
    return {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "recall": recall_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred), "f2": fbeta_score(y, pred, beta=2)}


def main():
    df = load()
    X, y = df[NUM + CAT], df[TARGET]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                                random_state=SEED, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(random_state=SEED),
    }

    results, fitted = {}, {}
    for name, m in models.items():
        pipe = make_pipeline(m)
        oof = cross_val_predict(pipe, Xtr, ytr, cv=cv, method="predict_proba")[:, 1]
        thr = best_threshold(ytr, oof)               # tuned on training folds only (no leakage)
        pipe.fit(Xtr, ytr)
        p_te = pipe.predict_proba(Xte)[:, 1]
        results[name] = {"cv_roc_auc": roc_auc_score(ytr, oof), "threshold": thr,
                         **{f"test_{k}": v for k, v in metrics(yte, p_te, thr).items()}}
        fitted[name] = (pipe, p_te, thr)
        print(f"{name:20s} CV-AUC={results[name]['cv_roc_auc']:.3f}  "
              f"Test AUC={results[name]['test_roc_auc']:.3f}  Recall={results[name]['test_recall']:.3f}")

    best = max(results, key=lambda k: results[k]["cv_roc_auc"])
    pipe, p_te, thr = fitted[best]
    print(f"\nBest model: {best}  (threshold={thr:.3f})")

    # ---- plots ----
    rep = ROOT / "reports"
    fig, ax = plt.subplots(figsize=(6, 5))
    for n, (_, p, _) in fitted.items():
        RocCurveDisplay.from_predictions(yte, p, name=n, ax=ax)
    ax.plot([0, 1], [0, 1], "k--", lw=1); ax.set_title("ROC curves (test set)")
    fig.tight_layout(); fig.savefig(rep / "roc_curves.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    PrecisionRecallDisplay.from_predictions(yte, p_te, name=best, ax=ax)
    ax.set_title("Precision-Recall curve"); fig.tight_layout()
    fig.savefig(rep / "pr_curve.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay.from_predictions(yte, (p_te >= thr).astype(int), ax=ax,
                                            display_labels=["No stroke", "Stroke"], cmap="Blues")
    ax.set_title(f"Confusion matrix - {best}"); fig.tight_layout()
    fig.savefig(rep / "confusion_matrix.png", dpi=150); plt.close(fig)

    pi = permutation_importance(pipe, Xte, yte, scoring="roc_auc", n_repeats=15,
                                random_state=SEED, n_jobs=-1)
    imp = pd.Series(pi.importances_mean, index=X.columns).sort_values()
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    imp.plot.barh(ax=ax, color="#2a6fdb"); ax.set_xlabel("Drop in ROC-AUC when shuffled")
    ax.set_title("Feature importance (permutation)"); fig.tight_layout()
    fig.savefig(rep / "feature_importance.png", dpi=150); plt.close(fig)

    # ---- save ----
    # final model refit on ALL data for deployment
    final = make_pipeline(models[best]).fit(X, y)
    joblib.dump({"model": final, "threshold": thr, "name": best,
                 "importance": imp.to_dict()}, ROOT / "models" / "stroke_model.joblib")
    (rep / "metrics.json").write_text(json.dumps({"best_model": best, "results": results}, indent=2))
    pd.DataFrame(results).T.round(3).to_csv(rep / "model_comparison.csv")
    print("Saved model + reports.")


if __name__ == "__main__":
    main()
