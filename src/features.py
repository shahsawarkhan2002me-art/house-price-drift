import numpy as np
import pandas as pd

from . import config

FINAL_COLUMNS = [
    "transaction_id", "date", "year", "month", "quarter", "months_since_start",
    "price", "log_price", "property_type", "new_build", "tenure",
    "postcode_district", "postcode_sector", "lsoa11", "lad_code", "lad_name",
    "region_code", "region_name", "nation", "lat", "lon", "imd_decile",
    "bank_rate", "regime",
]

CATEGORICAL = ["postcode_district", "postcode_sector", "lad_code", "lad_name",
               "region_code", "region_name", "nation", "regime"]


def load_bank_rate(path):
    rates = pd.read_csv(path)
    rates.columns = ["date", "bank_rate"]
    rates["date"] = pd.to_datetime(rates["date"], format="%d %b %Y")
    return rates.sort_values("date").reset_index(drop=True)


def postcode_parts(postcode):
    parts = postcode.str.split(" ", n=1, expand=True)
    district = parts[0]
    sector = district + " " + parts[1].str.slice(0, 1)
    return district, sector


def assign_regime(dates):
    starts = pd.to_datetime([start for _, start in config.REGIMES])
    names = np.array([name for name, _ in config.REGIMES], dtype=object)
    idx = np.searchsorted(starts.values, dates.values, side="right") - 1
    return pd.Series(np.where(idx >= 0, names[idx.clip(0)], None), index=dates.index)


def attach_bank_rate(df, rates):
    # merge_asof takes the latest published rate on or before each sale date,
    # which also covers weekend and bank holiday completions
    ordered = df.assign(date=df["date"].astype("datetime64[ns]")).sort_values("date")
    rates = rates.assign(date=rates["date"].astype("datetime64[ns]"))
    merged = pd.merge_asof(ordered, rates, on="date", direction="backward")
    return merged.set_index(ordered.index).sort_index()


def build_features(df, rates):
    district, sector = postcode_parts(df["postcode"])
    df = df.assign(
        postcode_district=district,
        postcode_sector=sector,
        year=df["date"].dt.year.astype("int16"),
        month=df["date"].dt.month.astype("int8"),
        quarter=df["date"].dt.quarter.astype("int8"),
        months_since_start=((df["date"].dt.year - config.YEARS[0]) * 12 + df["date"].dt.month - 1).astype("int16"),
        log_price=np.log(df["price"]),
        regime=assign_regime(df["date"]),
    )
    df = attach_bank_rate(df, rates)
    df = df[FINAL_COLUMNS].copy()
    for c in CATEGORICAL:
        df[c] = df[c].astype("category")
    return df
