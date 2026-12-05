import pandas as pd

from . import config


def read_ppd(path):
    df = pd.read_csv(
        path,
        header=None,
        names=config.PPD_COLUMNS,
        dtype={c: "string" for c in config.PPD_COLUMNS if c != "price"} | {"price": "int64"},
        keep_default_na=False,
        na_values=[""],
    )
    df["date"] = pd.to_datetime(df["date"].str.slice(0, 10), format="%Y-%m-%d")
    return df


def standard_sales(df, steps=None):
    steps = {} if steps is None else steps
    steps["raw"] = len(df)

    df = df[df["record_status"] != "D"]
    steps["after_drop_deleted"] = len(df)

    df = df[df["ppd_category"] == "A"]
    steps["after_category_a"] = len(df)

    df = df[df["property_type"].isin(config.PROPERTY_TYPES)]
    steps["after_drop_other_type"] = len(df)

    df = df[df["tenure"].isin(config.TENURES)]
    steps["after_known_tenure"] = len(df)

    df = df.drop_duplicates("transaction_id")
    steps["after_dedup"] = len(df)
    return df


def clean_ppd(df):
    steps = {}
    df = standard_sales(df, steps)

    df = df[df["price"] >= config.MIN_PRICE]
    steps["after_min_price"] = len(df)

    # cut-off is taken within each yearly file so that price growth over the decade
    # does not shift which homes count as extreme
    upper = float(df["price"].quantile(config.UPPER_QUANTILE, interpolation="higher"))
    df = df[df["price"] <= upper]
    steps["after_upper_price"] = len(df)
    steps["upper_price_cutoff"] = upper

    df = df.drop(columns=config.ADDRESS_COLUMNS + ["ppd_category", "record_status"])
    df = df.assign(
        postcode=normalise_postcode(df["postcode"]),
        new_build=df["new_build"].eq("Y"),
        property_type=pd.Categorical(df["property_type"], categories=config.PROPERTY_TYPES),
        tenure=pd.Categorical(df["tenure"], categories=config.TENURES),
    )
    return df.reset_index(drop=True), steps


def normalise_postcode(s):
    return s.str.upper().str.strip().str.replace(r"\s+", " ", regex=True)
