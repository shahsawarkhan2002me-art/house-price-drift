import pandas as pd

from src import config
from src.ppd import clean_ppd, normalise_postcode, read_ppd


def test_read_ppd_assigns_columns_and_types(ppd_csv):
    df = read_ppd(ppd_csv)
    assert list(df.columns) == config.PPD_COLUMNS
    assert df["price"].dtype == "int64"
    assert df["date"].iloc[0] == pd.Timestamp("2021-03-15")
    assert pd.isna(df.loc[5, "postcode"])


def test_clean_applies_every_filter_in_order(ppd_csv):
    df, steps = clean_ppd(read_ppd(ppd_csv))
    assert steps["raw"] == 8
    assert steps["after_category_a"] == 7
    assert steps["after_drop_other_type"] == 6
    assert steps["after_known_tenure"] == 5
    assert steps["after_dedup"] == 4
    assert steps["after_min_price"] == 3
    assert set(df["transaction_id"]) <= {"{A1}", "{A2}", "{A6}"}


def test_clean_drops_address_columns(ppd_csv):
    df, _ = clean_ppd(read_ppd(ppd_csv))
    for col in config.ADDRESS_COLUMNS + ["ppd_category", "record_status"]:
        assert col not in df.columns


def test_upper_cutoff_removes_the_top_tail():
    n = 2000
    df = pd.DataFrame({
        "transaction_id": [f"{{T{i}}}" for i in range(n)],
        "price": list(range(100_000, 100_000 + n - 1)) + [50_000_000],
        "date": pd.Timestamp("2021-01-01"),
        "postcode": pd.array(["AB1 2CD"] * n, dtype="string"),
        "property_type": "D", "new_build": "N", "tenure": "F",
        **{c: "" for c in config.ADDRESS_COLUMNS},
        "ppd_category": "A", "record_status": "A",
    })
    clean, steps = clean_ppd(df)
    assert 50_000_000 not in clean["price"].values
    assert steps["after_upper_price"] < steps["after_min_price"]


def test_new_build_becomes_boolean(ppd_csv):
    df, _ = clean_ppd(read_ppd(ppd_csv))
    assert df.set_index("transaction_id").loc["{A2}", "new_build"]
    assert not df.set_index("transaction_id").loc["{A1}", "new_build"]


def test_normalise_postcode_fixes_case_and_spacing():
    s = pd.Series(["ab1  2cd", " EF3 4GH ", None], dtype="string")
    out = normalise_postcode(s)
    assert out.iloc[0] == "AB1 2CD"
    assert out.iloc[1] == "EF3 4GH"
    assert pd.isna(out.iloc[2])
