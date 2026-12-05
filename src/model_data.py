import pandas as pd
from sklearn.model_selection import KFold

from . import config

SAMPLE_COLUMNS = [
    "transaction_id", "date", "year", "month", "months_since_start", "price", "log_price",
    "property_type", "new_build", "tenure", "postcode_district", "postcode_sector",
    "lad_code", "region_code", "region_name", "nation", "lat", "lon", "imd_decile", "regime",
]
NUMERIC = ["lat", "lon", "months_since_start", "month", "imd_decile", "new_build"]
ONE_HOT = {"property_type": ["D", "S", "T", "F"], "tenure": ["F", "L"]}
TE_LEVELS = ["postcode_sector", "postcode_district", "lad_code"]
SMOOTHING = 20


def load_sample(per_year=30_000, seed=42, years=config.YEARS):
    parts = []
    for year in years:
        part = pd.read_parquet(config.SALES_DIR / f"year={year}", columns=[c for c in SAMPLE_COLUMNS if c != "year"])
        part = part.sample(n=min(per_year, len(part)), random_state=seed + year)
        part["year"] = year
        parts.append(part)
    df = pd.concat(parts, ignore_index=True)
    for c in ["property_type", "tenure", "postcode_district", "postcode_sector", "lad_code",
              "region_code", "region_name", "nation", "regime"]:
        df[c] = df[c].astype(str)
    df["imd_decile"] = df["imd_decile"].astype(float)
    df["new_build"] = df["new_build"].astype(float)
    df["lat"] = df["lat"].astype(float)
    df["lon"] = df["lon"].astype(float)
    return df


def fit_target_encoding(keys, y, prior):
    g = y.groupby(keys.values).agg(["sum", "count"])
    return (g["sum"] + SMOOTHING * prior) / (g["count"] + SMOOTHING)


def _encode(frame, tables, prior):
    out = {}
    coarser = pd.Series(prior, index=frame.index)
    for level in reversed(TE_LEVELS):
        enc = frame[level].map(tables[level])
        coarser = enc.fillna(coarser)
        out[f"te_{level}"] = coarser
    return pd.DataFrame(out)[[f"te_{lv}" for lv in TE_LEVELS]]


def target_encode(train, test, y, seed=0, folds=5):
    prior = float(y.mean())
    full_tables = {lv: fit_target_encoding(train[lv], y, prior) for lv in TE_LEVELS}
    test_te = _encode(test, full_tables, prior)

    # training rows are encoded out of fold, so a sale never sees its own price;
    # otherwise small sectors would leak the target straight into the feature
    train_te = pd.DataFrame(index=train.index, columns=test_te.columns, dtype=float)
    for fit_idx, enc_idx in KFold(folds, shuffle=True, random_state=seed).split(train):
        fit_rows, enc_rows = train.iloc[fit_idx], train.iloc[enc_idx]
        fold_prior = float(y.iloc[fit_idx].mean())
        tables = {lv: fit_target_encoding(fit_rows[lv], y.iloc[fit_idx], fold_prior) for lv in TE_LEVELS}
        train_te.iloc[enc_idx] = _encode(enc_rows, tables, fold_prior).values
    return train_te.astype(float), test_te


def encode_with_tables(frame, tables, prior):
    return _encode(frame, tables, prior)


def assemble(frame, te, regions):
    parts = [frame[NUMERIC].astype(float)]
    for col, levels in (ONE_HOT | {"region_code": regions}).items():
        for lv in levels:
            parts.append(pd.Series((frame[col] == lv).astype(float), index=frame.index, name=f"{col}_{lv}"))
    return pd.concat(parts + [te], axis=1).astype("float32")


def build_matrix(train, test, regions, seed=0):
    train_te, test_te = target_encode(train, test, train["log_price"], seed=seed)
    return assemble(train, train_te, regions), assemble(test, test_te, regions)
