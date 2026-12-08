from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.inspection import permutation_importance
from xgboost import XGBClassifier

NUMERIC = ["tenure", "monthlycharges", "totalcharges"]
CATEGORICAL = ["contract", "internetservice", "techsupport", "paymentmethod", "paperlessbilling", "onlinesecurity"]
FEATURES = NUMERIC + CATEGORICAL
DATA = Path(__file__).resolve().parents[1] / "Dataset" / "train_data.csv"

def load_data():
    df = pd.read_csv(DATA)
    df.columns = df.columns.str.strip().str.lower()
    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["churn"] = df["churn"].astype(str).str.strip().str.lower().map({"yes": 1, "no": 0})
    return df.dropna(subset=["churn"]).drop_duplicates().reset_index(drop=True)

def risk_band(p):
    return "High" if p >= .7 else "Medium" if p >= .4 else "Low"

def train_models(df):
    xtr, xt, ytr, yt = train_test_split(df[FEATURES], df.churn.astype(int), test_size=.2, stratify=df.churn, random_state=42)
    estimators = {
        "Logistic regression": LogisticRegression(max_iter=1000),
        "Random forest": RandomForestClassifier(n_estimators=150, min_samples_leaf=3, random_state=42, n_jobs=2),
        "XGBoost": XGBClassifier(n_estimators=120, max_depth=3, learning_rate=.05, random_state=42, n_jobs=2, eval_metric="logloss"),
    }
    fitted, rows = {}, []
    for name, estimator in estimators.items():
        pre = ColumnTransformer([
            ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), NUMERIC),
            ("category", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="Unknown")), ("encode", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL),
        ])
        model = Pipeline([("preprocess", pre), ("classifier", estimator)])
        model.fit(xtr, ytr)
        p = model.predict_proba(xt)[:, 1]
        pred = p >= .5
        rows.append({"Model": name, "Accuracy": accuracy_score(yt, pred), "Precision": precision_score(yt, pred, zero_division=0), "Recall": recall_score(yt, pred, zero_division=0), "F1": f1_score(yt, pred, zero_division=0), "ROC AUC": roc_auc_score(yt, p)})
        fitted[name] = model
    return fitted, pd.DataFrame(rows), xt, yt

def explain(model, x, y):
    result = permutation_importance(model, x, y, scoring="roc_auc", n_repeats=5, random_state=42, n_jobs=1)
    return pd.Series(result.importances_mean, index=x.columns, name="Mean AUC decrease").sort_values(ascending=False)

def recommendations(row):
    actions = []
    if row["contract"] == "Month-to-month":
        actions.append("Offer an optional longer-term plan with transparent pricing.")
    if row["techsupport"] == "No":
        actions.append("Offer technical support onboarding.")
    if row["tenure"] < 12:
        actions.append("Schedule an early satisfaction check-in.")
    return actions or ["Review service satisfaction and relevant plan options."]
