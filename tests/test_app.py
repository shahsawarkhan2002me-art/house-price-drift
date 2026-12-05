from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "app" / "data"
pytestmark = pytest.mark.skipif(not (DATA / "valuation_meta.json").exists(),
                                reason="run python -m src.build_app_data first")


@pytest.fixture(scope="module")
def valuer():
    from src.valuation import Valuer
    return Valuer(DATA)


def test_postcode_lookup_normalises_input(valuer):
    assert valuer.lookup(" b15  1aa ") is not None
    assert valuer.lookup("ZZ99 9ZZ") is None
    assert valuer.lookup("") is None


def test_explanation_adds_up_to_the_estimate(valuer):
    r = valuer.value(valuer.lookup("B15 1AA"), "S", "F", False)
    assert np.isclose(r["base"] + r["features"].sum(), r["log_prediction"])
    assert np.isclose(r["groups"].sum(), r["features"].sum())
    assert r["low"] < r["price"] < r["high"]


def test_detached_is_valued_above_a_flat_in_the_same_postcode(valuer):
    loc = valuer.lookup("B15 1AA")
    detached = valuer.value(loc, "D", "F", False)["price"]
    flat = valuer.value(loc, "F", "L", False)["price"]
    assert detached > flat


def test_no_individual_sales_in_app_data():
    import pandas as pd
    trends = pd.read_parquet(DATA / "trends.parquet")
    assert trends["sales"].min() >= 5
    for f in DATA.glob("*.parquet"):
        cols = set(pd.read_parquet(f).columns)
        assert not cols & {"transaction_id", "paon", "saon", "street", "price"}, f.name


def test_app_runs_without_errors():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app" / "app.py"), default_timeout=120).run()
    assert not at.exception
    assert len(at.tabs) == 5
    assert any("Estimated price" in m.label for m in at.metric)

    at.text_input[0].set_value("NOT A POSTCODE").run()
    assert not at.exception
    assert any("not found" in w.value for w in at.warning)
