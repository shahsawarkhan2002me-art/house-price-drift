from src.features import build_features
from src.geography import attach_geography
from src.ppd import clean_ppd, read_ppd
from src.quality import run_checks


def _final(ppd_csv, geo, rates):
    sales, _ = clean_ppd(read_ppd(ppd_csv))
    matched, _ = attach_geography(sales, geo)
    return build_features(matched, rates)


def _result(checks, name):
    return next(c for c in checks if c["check"] == name)["passed"]


def test_clean_data_passes_all_checks(ppd_csv, geo, rates):
    checks = run_checks(_final(ppd_csv, geo, rates), 2021)
    assert all(c["passed"] for c in checks), [c for c in checks if not c["passed"]]


def test_checks_catch_problems(ppd_csv, geo, rates):
    df = _final(ppd_csv, geo, rates)
    df["street"] = "LEAKED"
    df.loc[0, "transaction_id"] = df.loc[1, "transaction_id"]
    df.loc[0, "lat"] = 60.0
    checks = run_checks(df, 2020)
    assert not _result(checks, "no address or full postcode columns")
    assert not _result(checks, "transaction_id is unique")
    assert not _result(checks, "coordinates inside England and Wales")
    assert not _result(checks, "sale dates fall inside the file year")
