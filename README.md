# Customer Churn Analytics

A telecom customer retention portfolio project extending the original Streamlit GUI with a reproducible machine learning pipeline and business analytics.

## Features
- Interactive churn dashboard with customer counts, historical churn rate and segment comparisons.
- Logistic Regression, Random Forest and XGBoost on a shared stratified holdout.
- Accuracy, precision, recall, F1 and ROC AUC calculated at runtime.
- Global permutation importance on held-out data.
- Individual churn scores, illustrative risk bands and rule-based retention suggestions.

## Run locally
Requires Python 3.11 or 3.12.

```bash
git clone https://github.com/utkarshhushe/customer-churn-analytics.git
cd customer-churn-analytics
python -m pip install -r requirements.txt
streamlit run "🏠Home.py"
```

Run tests with `python -m pytest`.

## Architecture
```text
Dataset/train_data.csv -> load and clean -> stratified split
 -> preprocessing pipelines -> three classifiers
 -> holdout evaluation and permutation importance
 -> Streamlit dashboard and risk assessment
```

The bundled telecom dataset comes from the upstream repository. Nine selected service and billing features are used; missing numeric values are median-imputed and categorical values are encoded inside each training pipeline. Exact duplicate rows are removed. No pretrained pickle is required.

## Limitations
Holdout metrics are exploratory, not an independent external validation. Probabilities are not calibrated. Risk bands (below 40%, 40–70%, and at least 70%) and retention suggestions are illustrative business rules, not proven interventions. Dataset provenance and suitability should be verified before production use.

## Attribution
Forked from [LoyceMumbua/Embedding-Customer-Churn-Prediction-Models-into-Streamlit-GUI](https://github.com/LoyceMumbua/Embedding-Customer-Churn-Prediction-Models-into-Streamlit-GUI). Original MIT license and copyright retained. Portfolio extensions developed with AI assistance.
