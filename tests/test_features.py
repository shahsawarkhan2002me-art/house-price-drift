import numpy as np
import pandas as pd

from src.features import FINAL_COLUMNS, assign_regime, attach_bank_rate, build_features, postcode_parts
from src.geography import attach_geography
from src.ppd import clean_ppd, read_ppd


def test_postcode_parts():
    district, sector = postcode_parts(pd.Series(["WS13 6US", "E1 7AA"], dtype="string"))
    assert list(district) == ["WS13", "E1"]
    assert list(sector) == ["WS13 6", "E1 7"]


def test_regime_boundaries():
    dates = pd.Series(pd.to_datetime(["2015-01-01", "2020-03-22", "2020-03-23", "2021-12-31", "2022-01-01", "2025-12-31"]))
    assert list(assign_regime(dates)) == [
        "pre_covid", "pre_covid", "covid_sdlt", "covid_sdlt", "higher_rates", "higher_rates",
    ]


def test_bank_rate_uses_latest_rate_on_or_before_sale(rates):
    sales = pd.DataFrame({"date": pd.to_datetime(["2021-12-18", "2020-03-19", "2022-01-01"])})
    out = attach_bank_rate(sales, rates)
    assert list(out["bank_rate"]) == [0.25, 0.10, 0.25]
    assert list(out.index) == [0, 1, 2]


def test_geography_join_reports_unmatched(ppd_csv, geo):
    sales, _ = clean_ppd(read_ppd(ppd_csv))
    matched, stats = attach_geography(sales, geo)
    assert stats["missing_postcode"] == 1
    assert stats["matched"] == len(matched) == 2
    assert matched["lat"].notna().all()


def test_build_features_output(ppd_csv, geo, rates):
    sales, _ = clean_ppd(read_ppd(ppd_csv))
    matched, _ = attach_geography(sales, geo)
    out = build_features(matched, rates)
    assert list(out.columns) == FINAL_COLUMNS
    assert "postcode" not in out.columns
    assert np.allclose(out["log_price"], np.log(out["price"]))
    row = out.set_index("transaction_id").loc["{A1}"]
    assert row["months_since_start"] == (2021 - 2015) * 12 + 2
    assert row["regime"] == "covid_sdlt"
    assert row["postcode_district"] == "AB1"
