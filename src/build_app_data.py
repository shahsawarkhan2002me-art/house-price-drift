import json
import shutil

import numpy as np
import pandas as pd

from . import config
from .drift import OUT as DRIFT_OUT
from .experiments import OUT as MODEL_OUT
from .model_data import TE_LEVELS, assemble, fit_target_encoding, load_sample, target_encode
from .models import make_model

APP_DATA = config.ROOT / "app" / "data"
MIN_SALES = 5
VALUATION_YEARS = range(2021, 2026)
VALUATION_MONTH = (2025, 12)
TREND_LEVELS = {
    "England and Wales": None,
    "Nation": ("nation", "nation"),
    "Region": ("region_code", "region_name"),
    "Local authority": ("lad_code", "lad_name"),
    "Postcode district": ("postcode_district", "postcode_district"),
}


def build_trends():
    cols = ["date", "price", "property_type", "nation", "region_code", "region_name",
            "lad_code", "lad_name", "postcode_district"]
    frames = []
    for year in config.YEARS:
        df = pd.read_parquet(config.SALES_DIR / f"year={year}", columns=cols)
        for c in cols[2:]:
            df[c] = df[c].astype(str)
        df["quarter"] = df["date"].dt.to_period("Q").astype(str)
        for level, keys in TREND_LEVELS.items():
            code, name = keys if keys else (None, None)
            group = ["quarter"] + ([code, name] if code != name else [code] if code else [])
            for ptype, part in [("All", df)] + list(df.groupby("property_type")):
                g = part.groupby(group)["price"].agg(median_price="median", sales="size").reset_index()
                g["area_code"] = g[code] if code else "K04000001"
                g["area_name"] = g[name] if name else "England and Wales"
                g["level"], g["property_type"] = level, ptype
                frames.append(g[["level", "area_code", "area_name", "property_type", "quarter", "median_price", "sales"]])
    trends = pd.concat(frames, ignore_index=True)
    trends = trends[trends["sales"] >= MIN_SALES]
    for c in ("level", "area_code", "area_name", "property_type", "quarter"):
        trends[c] = trends[c].astype("category")
    trends.to_parquet(APP_DATA / "trends.parquet", index=False, compression="zstd")
    return trends


def build_postcodes():
    geo = pd.read_parquet(config.INTERIM / "geography.parquet")
    geo = geo[geo["lat"].notna() & geo["imd_decile"].notna()].copy()
    parts = geo["postcode"].str.split(" ", n=1, expand=True)
    geo["postcode_district"] = parts[0]
    geo["postcode_sector"] = parts[0] + " " + parts[1].str.slice(0, 1)
    keep = ["postcode", "postcode_sector", "postcode_district", "lad_code", "lad_name",
            "region_code", "region_name", "nation", "lat", "lon", "imd_decile"]
    out = geo[keep].reset_index(drop=True)
    for c in keep[1:8]:
        out[c] = out[c].astype("category")
    out["lat"], out["lon"] = out["lat"].astype("float32"), out["lon"].astype("float32")
    out["imd_decile"] = out["imd_decile"].astype("int8")
    out.to_parquet(APP_DATA / "postcodes.parquet", index=False, compression="zstd")
    return out


def build_valuation_model():
    sample = json.loads((MODEL_OUT / "sample.json").read_text())
    df = load_sample(sample["per_year"], sample["seed"], years=list(VALUATION_YEARS))
    regions = sorted(df["region_code"].unique())
    params = json.loads((MODEL_OUT / "chosen_params.json").read_text())["lightgbm"]

    y = df["log_price"]
    train_te, _ = target_encode(df, df.iloc[:1], y)
    X = assemble(df, train_te, regions)
    model = make_model("lightgbm", params, seed=0).fit(X, y.values)
    model.booster_.save_model(str(APP_DATA / "valuation_lightgbm.txt"))

    prior = float(y.mean())
    tables = pd.concat([fit_target_encoding(df[lv], y, prior).rename("value").rename_axis("key").reset_index()
                        .assign(level=lv) for lv in TE_LEVELS], ignore_index=True)
    tables.to_parquet(APP_DATA / "target_encoding.parquet", index=False)

    rolling = pd.read_parquet(MODEL_OUT / "predictions.parquet",
                              filters=[("design", "==", "rolling"), ("model", "==", "lightgbm")])
    resid = rolling["pred"] - rolling["y"]
    ape = np.abs(np.exp(resid) - 1)
    year, month = VALUATION_MONTH
    meta = {
        "trained_on_years": list(VALUATION_YEARS), "train_rows": len(df), "prior": prior, "regions": regions,
        "feature_columns": list(X.columns), "valuation_month": month,
        "valuation_months_since_start": (year - config.YEARS[0]) * 12 + month - 1,
        "valuation_label": f"December {year}",
        "residual_q10": float(resid.quantile(0.10)), "residual_q90": float(resid.quantile(0.90)),
        "rolling_mdape": float(ape.median()), "rolling_within_10": float((ape <= 0.10).mean()),
        "rolling_within_20": float((ape <= 0.20).mean()),
    }
    (APP_DATA / "valuation_meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def build_local_authority_map():
    sales = pd.read_parquet(config.SALES_DIR, columns=["year", "price", "lad_code", "lad_name", "region_name", "lat", "lon"])
    sales["year"] = sales["year"].astype(int)
    centre = sales.groupby("lad_code", observed=True).agg(lad_name=("lad_name", "first"), region_name=("region_name", "first"),
                                           lat=("lat", "mean"), lon=("lon", "mean"))
    by_year = sales[sales["year"].isin([2019, 2025])].groupby(["lad_code", "year"], observed=True)["price"].agg(["median", "size"]).unstack()
    centre["median_2025"] = by_year[("median", 2025)]
    centre["sales_2025"] = by_year[("size", 2025)]
    centre["growth_2019_2025"] = by_year[("median", 2025)] / by_year[("median", 2019)] - 1
    del sales

    sample = json.loads((MODEL_OUT / "sample.json").read_text())
    lad = load_sample(sample["per_year"], sample["seed"])[["transaction_id", "lad_code"]]
    pred = pd.read_parquet(MODEL_OUT / "predictions.parquet", filters=[("model", "==", "lightgbm"),
                                                                       ("design", "in", ["random", "spatial"])])
    pred = pred.merge(lad, on="transaction_id", how="left")
    pred["ape"] = np.abs(np.exp(pred["pred"] - pred["y"]) - 1)
    err = pred.groupby(["lad_code", "design"])["ape"].median().unstack()
    centre["mdape_random"] = err["random"]
    centre["mdape_spatial"] = err["spatial"]
    centre = centre.reset_index()
    for c in ("lad_code", "lad_name", "region_name"):
        centre[c] = centre[c].astype(str)
    centre.to_parquet(APP_DATA / "local_authorities.parquet", index=False)
    return centre


def copy_results():
    for src in [DRIFT_OUT / f for f in ("monitoring_quarterly.csv", "shap_importance.csv", "shap_type_effect.csv",
                                        "shap_region_effect.csv", "shap_imd_effect.csv", "shap_tenure_effect_seed1.csv")] + \
               [MODEL_OUT / f for f in ("overall.csv", "by_year.csv")]:
        shutil.copy(src, APP_DATA / src.name)


def main():
    APP_DATA.mkdir(parents=True, exist_ok=True)
    print("trends", len(build_trends()))
    print("postcodes", len(build_postcodes()))
    print("valuation model", build_valuation_model()["train_rows"])
    print("local authorities", len(build_local_authority_map()))
    copy_results()
    for f in sorted(APP_DATA.iterdir()):
        print(f"  {f.name}: {f.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
