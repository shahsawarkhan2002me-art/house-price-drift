import numpy as np
import pandas as pd
import pytest

from src.evaluation import metrics, paired_test
from src.experiments import splits
from src.model_data import build_matrix, target_encode
from src.models import MODELS, AreaMedianBaseline, fit_predict


@pytest.fixture
def frame():
    rng = np.random.default_rng(0)
    n = 600
    years = np.repeat(np.arange(2015, 2026), n // 11 + 1)[:n]
    lads = rng.choice([f"E0{i}" for i in range(12)], n)
    df = pd.DataFrame({
        "transaction_id": [f"t{i}" for i in range(n)],
        "year": years,
        "month": rng.integers(1, 13, n),
        "months_since_start": (years - 2015) * 12,
        "property_type": rng.choice(["D", "S", "T", "F"], n),
        "tenure": rng.choice(["F", "L"], n),
        "new_build": rng.integers(0, 2, n).astype(float),
        "lad_code": lads,
        "postcode_district": [f"{l}_d{rng.integers(0, 3)}" for l in lads],
        "region_code": np.where(np.char.startswith(lads.astype(str), "E00"), "E12000007", "E12000001"),
        "region_name": "Somewhere",
        "regime": "pre_covid",
        "lat": rng.uniform(51, 54, n),
        "lon": rng.uniform(-3, 1, n),
        "imd_decile": rng.integers(1, 11, n).astype(float),
    })
    df["postcode_sector"] = df["postcode_district"] + "_" + rng.integers(0, 2, n).astype(str)
    df["log_price"] = 12 + 0.3 * (df["property_type"] == "D") + 0.02 * (df["year"] - 2015) + rng.normal(0, 0.1, n)
    return df


def test_out_of_fold_encoding_never_uses_own_price(frame):
    train = frame.iloc[:400].copy()
    train.loc[train.index[0], ["postcode_sector", "postcode_district", "lad_code"]] = ["solo_s", "solo_d", "solo_l"]
    train.loc[train.index[0], "log_price"] = 50.0
    train_te, _ = target_encode(train, frame.iloc[400:], train["log_price"])
    assert train_te.iloc[0].max() < 20


def test_unseen_areas_fall_back_to_coarser_levels(frame):
    train, test = frame.iloc[:400], frame.iloc[400:].copy()
    test.loc[test.index[0], ["postcode_sector", "postcode_district", "lad_code"]] = ["new_s", "new_d", "new_l"]
    _, test_te = target_encode(train, test, train["log_price"])
    assert test_te.notna().all().all()
    assert test_te.iloc[0]["te_lad_code"] == pytest.approx(train["log_price"].mean())


def test_build_matrix_shapes(frame):
    X_tr, X_te = build_matrix(frame.iloc[:400], frame.iloc[400:], ["E12000001", "E12000007"])
    assert list(X_tr.columns) == list(X_te.columns)
    assert len(X_tr) == 400 and len(X_te) == 200
    assert not X_tr.isna().any().any()


def test_area_median_cascade():
    train = pd.DataFrame({"postcode_district": ["A", "A", "B"], "lad_code": ["L1", "L1", "L2"],
                          "region_code": ["R", "R", "R"], "property_type": ["D", "D", "F"]})
    y = pd.Series([12.0, 13.0, 11.0])
    test = pd.DataFrame({"postcode_district": ["A", "Z", "Z"], "lad_code": ["L1", "L2", "L9"],
                         "region_code": ["R", "R", "R"], "property_type": ["D", "F", "T"]})
    pred = AreaMedianBaseline().fit(train, y).predict(test)
    assert pred.tolist() == [12.5, 11.0, 12.0]


def test_spatial_folds_never_share_a_local_authority(frame):
    for _, tr, te in splits(frame, "spatial"):
        assert not set(frame.iloc[tr]["lad_code"]) & set(frame.iloc[te]["lad_code"])


def test_temporal_designs_never_train_on_the_future(frame):
    for design in ("temporal", "rolling"):
        for _, tr, te in splits(frame, design):
            assert frame.iloc[tr]["year"].max() < frame.iloc[te]["year"].min()


def test_metrics_on_known_values():
    y = np.log([100_000, 200_000])
    m = metrics(y, np.log([110_000, 150_000]))
    assert m["mdape"] == pytest.approx(0.175)
    assert m["within_10"] == 0.5 and m["within_20"] == 0.5
    assert m["mae"] == pytest.approx(30_000)


def test_paired_test_detects_better_model():
    rng = np.random.default_rng(1)
    a = rng.uniform(0, 0.1, 500)
    result = paired_test(a, a + 0.05)
    assert result["p_value"] < 0.001 and result["share_a_better"] == 1.0


def test_every_model_runs(frame):
    train, test = frame.iloc[:400], frame.iloc[400:]
    X_tr, X_te = build_matrix(train, test, ["E12000001", "E12000007"])
    for name in MODELS:
        pred = fit_predict(name, train, test, X_tr, X_te, {"n_estimators": 20} if name != "hedonic" else None)
        assert len(pred) == len(test) and np.isfinite(pred).all()


def test_hedonic_recovers_a_linear_signal(frame):
    train, test = frame.iloc[:400], frame.iloc[400:]
    X_tr, X_te = build_matrix(train, test, ["E12000001", "E12000007"])
    pred = fit_predict("hedonic", train, test, X_tr, X_te)
    assert metrics(test["log_price"], pred)["r2_log"] > 0.5
