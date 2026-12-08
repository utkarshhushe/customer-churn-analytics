import pandas as pd
import streamlit as st
import plotly.express as px
from src.churn import load_data, train_models, explain, risk_band, recommendations, FEATURES, NUMERIC

st.set_page_config(page_title="Customer Churn Analytics", page_icon="📊", layout="wide")
st.title("Customer Churn Analytics")
st.caption("Portfolio contributor: Utkarsh Hushe | AI-assisted extension")
st.caption("Telecom retention | Machine learning and business intelligence")

@st.cache_data
def data():
    return load_data()

@st.cache_resource
def models():
    return train_models(data())

@st.cache_data
def importance(name):
    fitted, _, x, y = models()
    return explain(fitted[name], x, y)

df = data()
overview, evaluation, prediction = st.tabs(["Business dashboard", "Model evaluation", "Customer risk"])
with overview:
    a,b,c = st.columns(3)
    a.metric("Customers", f"{len(df):,}")
    b.metric("Observed churn", f"{df.churn.mean():.1%}")
    c.metric("Monthly charges from churned customers", f"{df.loc[df.churn == 1, 'monthlycharges'].sum():,.2f}")
    segment = st.selectbox("Analyze by", ["contract", "internetservice", "paymentmethod", "techsupport"])
    summary = df.groupby(segment, dropna=False).churn.agg(["mean", "size"]).reset_index()
    summary["Churn rate (%)"] = summary["mean"] * 100
    st.plotly_chart(px.bar(summary, x=segment, y="Churn rate (%)", hover_data=["size"]), use_container_width=True)
    st.plotly_chart(px.histogram(df.assign(Status=df.churn.map({0:"Retained",1:"Churned"})), x="tenure", color="Status", barmode="overlay"), use_container_width=True)
    st.caption("Historical associations are not evidence of causation.")
with evaluation:
    fitted, metrics, xt, yt = models()
    st.write("Stratified 80/20 holdout; preprocessing fitted on training data only.")
    st.dataframe(metrics.round(3), hide_index=True, use_container_width=True)
    st.plotly_chart(px.bar(metrics, x="Model", y=["F1","ROC AUC"], barmode="group"), use_container_width=True)
    selected = st.selectbox("Explain model", list(fitted))
    st.bar_chart(importance(selected))
    st.caption("Permutation importance: mean decrease in held-out ROC AUC; global, not individual explanations.")
with prediction:
    model_name = st.selectbox("Prediction model", list(fitted))
    row = {}
    with st.form("customer"):
        for col in FEATURES:
            if col in NUMERIC:
                row[col] = st.number_input(col, min_value=0.0, value=float(df[col].median()))
            else:
                row[col] = st.selectbox(col, sorted(df[col].dropna().unique().tolist()))
        submitted = st.form_submit_button("Predict churn")
    if submitted:
        p = float(fitted[model_name].predict_proba(pd.DataFrame([row]))[0,1])
        st.metric("Estimated churn probability", f"{p:.1%}")
        st.write("Risk band:", risk_band(p))
        st.progress(p)
        st.subheader("Suggested retention actions")
        for action in recommendations(row):
            st.write("• " + action)
        st.caption("Scores are not calibrated; risk bands are illustrative, and recommendations are heuristic.")
