# %% [markdown]
# # Intelligent Customer Churn Prediction System
# Data → cleaning → EDA → feature selection → split → 3 models → evaluation → saved model

# %% Imports
import os, joblib
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, cross_val_predict
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import mutual_info_classif
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             confusion_matrix, ConfusionMatrixDisplay, RocCurveDisplay, classification_report)
sns.set_theme(style="whitegrid")
for folder in ["data", "model", "reports"]:
    os.makedirs(folder, exist_ok=True)
RAW = "data/telco_churn_raw.csv"
if not os.path.exists(RAW):  # download the dataset on first run
    url = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
    pd.read_csv(url).to_csv(RAW, index=False)

# %% [markdown]
# ## 1. Load and clean
# `TotalCharges` is stored as text and is blank for new customers (tenure 0), so we set those to 0.

# %% Cleaning
df = pd.read_csv(RAW)
print(df.shape, "| duplicates:", df.duplicated().sum())
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
print("Blank TotalCharges:", df["TotalCharges"].isna().sum())
df["TotalCharges"] = df["TotalCharges"].fillna(0)
df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
df = df.drop(columns="customerID")
df.to_csv("data/telco_churn_processed.csv", index=False)
df.head()

# %% [markdown]
# ## 2. Exploratory Data Analysis

# %% Churn distribution and numeric features
num = ["tenure", "MonthlyCharges", "TotalCharges"]
fig, ax = plt.subplots(1, 4, figsize=(18, 4))
sns.countplot(df, x="Churn", ax=ax[0]); ax[0].set_title("Churn count")
for a, c in zip(ax[1:], num):
    sns.kdeplot(df, x=c, hue="Churn", fill=True, common_norm=False, ax=a); a.set_title(c)
plt.tight_layout(); plt.savefig("reports/eda_numeric.png", dpi=120); plt.show()

# %% Churn rate by category
y = (df["Churn"] == "Yes").astype(int)
cats = ["Contract", "InternetService", "PaymentMethod", "TechSupport", "OnlineSecurity", "SeniorCitizen"]
fig, ax = plt.subplots(2, 3, figsize=(18, 9))
for a, c in zip(ax.flat, cats):
    (y.groupby(df[c]).mean() * 100).sort_values().plot.barh(ax=a, color="#0f766e")
    a.set_title(f"Churn rate (%) by {c}"); a.set_ylabel("")
plt.tight_layout(); plt.savefig("reports/eda_categories.png", dpi=120); plt.show()

# %% Correlation
plt.figure(figsize=(6, 4))
sns.heatmap(df[num].assign(Churn=y).corr(), annot=True, cmap="vlag", center=0)
plt.tight_layout(); plt.savefig("reports/correlation.png", dpi=120); plt.show()

# %% [markdown]
# ## 3. Train-test split and feature selection
# Split first, so that selection uses only training data (no leakage).

# %% Split + mutual information
X = df.drop(columns="Churn")
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
enc = X_tr.apply(lambda s: s if s.name in num else pd.factorize(s)[0])
mi = pd.Series(mutual_info_classif(enc, y_tr, discrete_features=[c not in num for c in enc], random_state=42),
               index=enc.columns).sort_values(ascending=False)
features = mi[mi > 0.005].index.tolist()
print(mi.round(4), "\nDropped:", [c for c in X if c not in features])
mi.sort_values().plot.barh(figsize=(8, 6), color="#0f766e", title="Mutual information with churn")
plt.tight_layout(); plt.savefig("reports/feature_selection.png", dpi=120); plt.show()

# %% [markdown]
# ## 4. Train and compare models (5-fold cross-validation on training data)

# %% Models
num_f = [c for c in features if c in num]
cat_f = [c for c in features if c not in num]
prep = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_f),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_f)])
models = {
    "Logistic Regression": LogisticRegression(max_iter=2000),
    "XGBoost": XGBClassifier(n_estimators=250, max_depth=3, learning_rate=0.03, subsample=0.8,
                             colsample_bytree=0.8, eval_metric="logloss", random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=10, min_samples_leaf=5, random_state=42)}
cv = StratifiedKFold(5, shuffle=True, random_state=42)
pipes, thresholds, cv_auc, rows = {}, {}, {}, []
grid = np.arange(0.2, 0.61, 0.01)
for name, m in models.items():
    p = Pipeline([("prep", prep), ("model", m)])
    cv_auc[name] = cross_validate(p, X_tr[features], y_tr, cv=cv, scoring="roc_auc")["test_score"].mean()
    # Data is imbalanced, so choose the decision threshold that gives the best F1 (training folds only)
    oof = cross_val_predict(p, X_tr[features], y_tr, cv=cv, method="predict_proba")[:, 1]
    thresholds[name] = float(max(grid, key=lambda t: f1_score(y_tr, oof >= t)))
    pipes[name] = p.fit(X_tr[features], y_tr)

# %% [markdown]
# ## 5. Evaluation on the unseen test set

# %% Metrics
test_probs = pd.DataFrame({"actual": y_te.values})
fig, ax = plt.subplots(1, 4, figsize=(20, 4))
for i, (name, p) in enumerate(pipes.items()):
    prob = p.predict_proba(X_te[features])[:, 1]
    pred = (prob >= thresholds[name]).astype(int)
    test_probs[name] = prob
    rows.append({"Model": name, "CV ROC-AUC": cv_auc[name], "Threshold": thresholds[name],
                 "Accuracy": accuracy_score(y_te, pred), "Precision": precision_score(y_te, pred),
                 "Recall": recall_score(y_te, pred), "F1": f1_score(y_te, pred),
                 "Test ROC-AUC": roc_auc_score(y_te, prob)})
    ConfusionMatrixDisplay(confusion_matrix(y_te, pred), display_labels=["Stay", "Churn"]).plot(ax=ax[i], colorbar=False, cmap="GnBu")
    ax[i].set_title(name); ax[i].grid(False)
    RocCurveDisplay.from_predictions(y_te, prob, ax=ax[3], name=name)
plt.tight_layout(); plt.savefig("reports/model_evaluation.png", dpi=120); plt.show()
res = pd.DataFrame(rows).round(3)
res.to_csv("reports/model_comparison.csv", index=False)
test_probs.to_csv("reports/test_predictions.csv", index=False)
res

# %% [markdown]
# ## 6. Select the best model and find churn factors
# Selection uses CV ROC-AUC, not test scores, so the test result stays unbiased.

# %% Select, explain, save
best = max(cv_auc, key=cv_auc.get)
model, thr = pipes[best], thresholds[best]
imp = permutation_importance(model, X_te[features], y_te, scoring="roc_auc", n_repeats=10, random_state=42)
importance = pd.Series(imp.importances_mean, index=features).sort_values(ascending=False)
importance.to_csv("reports/feature_importance.csv", header=["importance"])
importance.head(10).sort_values().plot.barh(figsize=(8, 5), color="#be123c", title="Top churn factors")
plt.tight_layout(); plt.savefig("reports/feature_importance.png", dpi=120); plt.show()

baseline = {c: (float(X_tr[c].median()) if c in num else X_tr[c].mode()[0]) for c in features}
joblib.dump({"model": model, "threshold": thr, "features": features, "baseline": baseline, "best": best, "models": pipes, "thresholds": thresholds},
            "model/churn_model.joblib")
pred = (model.predict_proba(X_te[features])[:, 1] >= thr).astype(int)
report = classification_report(y_te, pred, target_names=["Stay", "Churn"])
with open("reports/evaluation_report.md", "w") as f:
    f.write(f"# Model Evaluation Report\n\nTrain: {len(X_tr)} | Test: {len(X_te)}\n\n```\n{res.to_string(index=False)}\n```\n\n"
            f"**Selected model:** {best} (highest CV ROC-AUC), threshold {thr:.2f}\n\n```\n{report}```\n\n"
            f"## Top factors\n```\n{importance.head(8).round(4).to_string()}\n```\n")
print("Best:", best, "| threshold:", round(thr, 2)); print(report)
