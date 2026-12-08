from src.churn import load_data, train_models, risk_band, FEATURES, recommendations

def test_data():
    df = load_data()
    assert set(FEATURES).issubset(df.columns)
    assert set(df.churn.unique()) == {0, 1}

def test_risk_bands():
    assert [risk_band(p) for p in (0, .4, .7, 1)] == ["Low", "Medium", "High", "High"]

def test_training():
    models, metrics, x, y = train_models(load_data())
    assert len(models) == len(metrics) == 3
    assert metrics["ROC AUC"].between(0, 1).all()
    for model in models.values():
        assert model.predict_proba(x.iloc[:2]).shape == (2, 2)

def test_recommendations():
    assert len(recommendations({"contract":"Month-to-month","techsupport":"No","tenure":1})) == 3
