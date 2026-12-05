import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from . import config
from .experiments import OUT as MODEL_OUT
from .experiments import TRAIN_END
from .model_data import load_sample

OUT = config.REPORTS / "drift"
REFERENCE_YEARS = range(config.YEARS[0], TRAIN_END + 1)
CATEGORICAL = ["property_type", "tenure", "new_build", "region_name", "imd_decile"]
CONTINUOUS = ["lat", "lon", "log_price"]
FEATURES = CATEGORICAL + CONTINUOUS
EPS = 1e-4
PSI_MODERATE, PSI_MAJOR = 0.1, 0.25


def _read(years, columns):
    parts = []
    for year in years:
        part = pd.read_parquet(config.SALES_DIR / f"year={year}", columns=columns)
        parts.append(part)
    df = pd.concat(parts, ignore_index=True)
    for c in CATEGORICAL:
        if c in df:
            df[c] = df[c].astype(str)
    return df


def reference_bins(ref, bins=10):
    edges = {}
    for c in CONTINUOUS:
        q = np.unique(np.quantile(ref[c].astype(float), np.linspace(0, 1, bins + 1)[1:-1]))
        edges[c] = np.concatenate([[-np.inf], q, [np.inf]])
    return edges


def shares(values, edges=None, categories=None):
    if edges is not None:
        counts = np.histogram(values.astype(float), bins=edges)[0]
        return pd.Series(counts / counts.sum())
    return values.value_counts(normalize=True).reindex(categories, fill_value=0.0)


def psi(ref_share, cur_share):
    r = np.clip(np.asarray(ref_share, float), EPS, None)
    c = np.clip(np.asarray(cur_share, float), EPS, None)
    return float(np.sum((c - r) * np.log(c / r)))


def psi_by_period(period_col="quarter"):
    ref = _read(REFERENCE_YEARS, FEATURES)
    edges = reference_bins(ref)
    cats = {c: sorted(ref[c].unique()) for c in CATEGORICAL}
    ref_shares = {c: shares(ref[c], edges.get(c), cats.get(c)) for c in FEATURES}
    del ref

    rows = []
    for year in config.YEARS:
        cur = _read([year], FEATURES + ["date"])
        cur["quarter"] = cur["date"].dt.to_period("Q").astype(str)
        cur["year"] = year
        for period, g in cur.groupby(period_col):
            row = {period_col: period, "sales": len(g)}
            for c in FEATURES:
                row[c] = psi(ref_shares[c], shares(g[c], edges.get(c), cats.get(c)))
            rows.append(row)
    out = pd.DataFrame(rows).sort_values(period_col).reset_index(drop=True)
    out["max_input_psi"] = out[[c for c in FEATURES if c != "log_price"]].max(axis=1)
    return out


def static_model_error(model="lightgbm"):
    pred = pd.read_parquet(MODEL_OUT / "predictions.parquet",
                           filters=[("model", "==", model), ("design", "in", ["temporal", "rolling"])])
    sample = json.loads((MODEL_OUT / "sample.json").read_text())
    dates = load_sample(sample["per_year"], sample["seed"])[["transaction_id", "date"]]
    pred = pred.merge(dates, on="transaction_id", how="left", validate="many_to_one")
    pred["quarter"] = pred["date"].dt.to_period("Q").astype(str)
    pred["ape"] = np.abs(np.exp(pred["pred"] - pred["y"]) - 1)
    pred["signed"] = np.exp(pred["pred"] - pred["y"]) - 1
    g = pred.groupby(["quarter", "design"])
    return g.agg(mdape=("ape", "median"), median_bias=("signed", "median"), n=("ape", "size")).unstack("design")


def monitoring_table(psi_q, err):
    err.columns = [f"{m}_{d}" for m, d in err.columns]
    return psi_q.merge(err.reset_index(), on="quarter", how="left")


def early_warning(mon, baseline_mdape):
    test = mon[mon["mdape_temporal"].notna()].reset_index(drop=True)
    error_alarm = test["mdape_temporal"] > baseline_mdape + 0.02

    def first(mask):
        return test.loc[mask, "quarter"].iloc[0] if mask.any() else None

    result = {
        "baseline_mdape_first_test_quarter": baseline_mdape,
        "first_quarter_error_above_baseline_plus_2pp": first(error_alarm),
        "first_quarter_input_psi_above_0.1": first(test["max_input_psi"] > PSI_MODERATE),
        "first_quarter_price_psi_above_0.1": first(test["log_price"] > PSI_MODERATE),
        "first_quarter_price_psi_above_0.25": first(test["log_price"] > PSI_MAJOR),
    }
    for col in ("max_input_psi", "log_price"):
        rho, p = spearmanr(test[col], test["mdape_temporal"])
        result[f"spearman_{col}_vs_static_mdape"] = {"rho": round(float(rho), 3), "p": round(float(p), 4)}
        lagged = spearmanr(test[col].iloc[:-1].values, test["mdape_temporal"].iloc[1:].values)
        result[f"spearman_{col}_vs_next_quarter_mdape"] = {"rho": round(float(lagged.statistic), 3),
                                                            "p": round(float(lagged.pvalue), 4)}
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    psi_q = psi_by_period("quarter")
    psi_y = psi_by_period("year")
    psi_q.to_csv(OUT / "psi_quarterly.csv", index=False)
    psi_y.to_csv(OUT / "psi_yearly.csv", index=False)

    err = static_model_error()
    mon = monitoring_table(psi_q, err)
    mon.to_csv(OUT / "monitoring_quarterly.csv", index=False)
    first_test_quarter = mon.loc[mon["mdape_temporal"].notna(), "mdape_temporal"].iloc[0]
    warning = early_warning(mon, float(first_test_quarter))
    (OUT / "early_warning.json").write_text(json.dumps(warning, indent=2))
    return psi_q, psi_y, mon, warning


if __name__ == "__main__":
    main()
