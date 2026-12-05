import numpy as np
import pandas as pd
import pytest

from src.drift import psi, reference_bins, shares
from src.explain import feature_group, regime_shap, relative_effects
from src.model_data import build_matrix
from tests.test_modelling import frame  # noqa: F401


def test_psi_is_zero_for_identical_distributions():
    s = pd.Series(["D", "S", "T", "F"] * 50)
    cats = ["D", "F", "S", "T"]
    assert psi(shares(s, categories=cats), shares(s, categories=cats)) == pytest.approx(0)


def test_psi_grows_with_shift():
    rng = np.random.default_rng(0)
    ref = pd.DataFrame({"lat": rng.normal(52, 1, 5000), "lon": rng.normal(-1, 1, 5000),
                        "log_price": rng.normal(12, 0.5, 5000)})
    edges = reference_bins(ref)
    base = shares(ref["log_price"], edges["log_price"])
    small = psi(base, shares(ref["log_price"] + 0.05, edges["log_price"]))
    large = psi(base, shares(ref["log_price"] + 0.4, edges["log_price"]))
    assert 0 < small < 0.1 < large


def test_every_model_feature_has_a_shap_group(frame):
    X, _ = build_matrix(frame.iloc[:300], frame.iloc[300:], ["E12000001", "E12000007"])
    groups = {c: feature_group(c) for c in X.columns}
    assert set(groups.values()) == {"Property type", "Tenure", "New build", "Location", "Deprivation",
                                    "Time within regime"}


def test_shap_values_add_up_to_the_prediction(frame):
    train, explain = frame.iloc[:400], frame.iloc[400:]
    model, X_ex, shap, grouped, base = regime_shap(train, explain, ["E12000001", "E12000007"],
                                                   {"n_estimators": 30}, seed=0)
    assert np.allclose(shap.sum(axis=1) + base, model.predict(X_ex), atol=1e-6)
    assert np.allclose(grouped.sum(axis=1), shap.sum(axis=1))


def test_relative_effects_against_reference():
    table = pd.DataFrame({"regime": ["a"] * 4, "seed": [1, 1, 2, 2], "level": ["T", "D"] * 2,
                          "mean_shap": [0.0, np.log(1.5), 0.1, 0.1 + np.log(1.3)]})
    out = relative_effects(table, "T").set_index("level")
    assert out.loc["T", "pct_vs_reference"] == pytest.approx(0)
    assert out.loc["D", "pct_min_seed"] == pytest.approx(30) and out.loc["D", "pct_max_seed"] == pytest.approx(50)
