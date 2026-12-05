import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import config
from .experiments import OUT as MODEL_OUT
from .model_data import build_matrix, load_sample
from .models import make_model

OUT = config.REPORTS / "drift"
REGIMES = [name for name, _ in config.REGIMES]
SEEDS = [1, 2, 3]
N_TRAIN, N_EXPLAIN = 100_000, 10_000
GROUPS = {
    "Property type": ("property_type_",),
    "Tenure": ("tenure_",),
    "New build": ("new_build",),
    "Location": ("lat", "lon", "region_code_", "te_"),
    "Deprivation": ("imd_decile",),
    "Time within regime": ("months_since_start", "month"),
}


def feature_group(column):
    for group, prefixes in GROUPS.items():
        if any(column == p or column.startswith(p) for p in prefixes):
            return group
    raise KeyError(column)


def regime_split(df, regime, seed):
    g = df[df["regime"] == regime].sample(N_TRAIN + N_EXPLAIN, random_state=seed)
    return g.iloc[:N_TRAIN], g.iloc[N_TRAIN:]


def regime_shap(train, explain, regions, params, seed):
    X_tr, X_ex = build_matrix(train, explain, regions, seed)
    model = make_model("lightgbm", params, seed).fit(X_tr, train["log_price"].values)
    # pred_contrib returns exact TreeSHAP values with the expected value in the last column
    contrib = model.predict(X_ex, pred_contrib=True)
    shap = pd.DataFrame(contrib[:, :-1], columns=X_ex.columns, index=explain.index)
    base = contrib[:, -1]
    grouped = shap.T.groupby(feature_group).sum().T
    return model, X_ex, shap, grouped, base


def summarise_regime(explain, grouped, regime, seed):
    rows = {"importance": [], "type": [], "region": [], "imd": []}
    for group, values in grouped.items():
        rows["importance"].append({"regime": regime, "seed": seed, "group": group,
                                   "mean_abs_shap": float(values.abs().mean())})
    for key, col, group in (("type", "property_type", "Property type"), ("region", "region_name", "Location"),
                            ("imd", "imd_decile", "Deprivation")):
        means = grouped[group].groupby(explain[col].values).mean()
        for level, value in means.items():
            rows[key].append({"regime": regime, "seed": seed, "level": level, "mean_shap": float(value)})
    return {k: pd.DataFrame(v) for k, v in rows.items()}


def relative_effects(table, reference):
    ref = table[table["level"] == reference].set_index(["regime", "seed"])["mean_shap"]
    key = pd.MultiIndex.from_frame(table[["regime", "seed"]])
    table = table.assign(pct=(np.exp(table["mean_shap"].values - ref.reindex(key).values) - 1) * 100)
    return (table.groupby(["regime", "level"])
            .agg(mean_shap=("mean_shap", "mean"), pct_vs_reference=("pct", "mean"),
                 pct_min_seed=("pct", "min"), pct_max_seed=("pct", "max"))
            .reset_index())


def main(per_year=70_000, sample_seed=42):
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_sample(per_year, sample_seed)
    regions = sorted(df["region_code"].unique())
    params = json.loads((MODEL_OUT / "chosen_params.json").read_text())["lightgbm"]

    collected = {"importance": [], "type": [], "region": [], "imd": []}
    additivity = []
    for regime in REGIMES:
        for seed in SEEDS:
            train, explain = regime_split(df, regime, seed)
            model, X_ex, shap, grouped, base = regime_shap(train, explain, regions, params, seed)
            gap = np.abs(shap.sum(axis=1).values + base - model.predict(X_ex)).max()
            additivity.append({"regime": regime, "seed": seed, "max_additivity_gap": float(gap)})
            for k, v in summarise_regime(explain, grouped, regime, seed).items():
                collected[k].append(v)
            if seed == SEEDS[0]:
                shap.assign(regime=regime).to_parquet(OUT / f"shap_values_{regime}.parquet")
                X_ex.assign(regime=regime).to_parquet(OUT / f"shap_features_{regime}.parquet")
                explain[["transaction_id", "price", "property_type", "region_name", "imd_decile"]].to_parquet(
                    OUT / f"shap_rows_{regime}.parquet")
                model.booster_.save_model(str(OUT / f"lightgbm_{regime}.txt"))
            print(f"{regime} seed {seed}: additivity gap {gap:.2e}")

    tables = {k: pd.concat(v, ignore_index=True) for k, v in collected.items()}
    importance = tables["importance"].groupby(["regime", "group"])["mean_abs_shap"].agg(["mean", "std"]).reset_index()
    type_effect = relative_effects(tables["type"], reference="T")
    region_effect = relative_effects(tables["region"], reference="North East")
    imd_effect = relative_effects(tables["imd"].assign(level=tables["imd"]["level"].astype(int)), reference=1)

    importance.to_csv(OUT / "shap_importance.csv", index=False)
    type_effect.to_csv(OUT / "shap_type_effect.csv", index=False)
    region_effect.to_csv(OUT / "shap_region_effect.csv", index=False)
    imd_effect.to_csv(OUT / "shap_imd_effect.csv", index=False)
    pd.DataFrame(additivity).to_csv(OUT / "shap_additivity.csv", index=False)
    (OUT / "shap_setup.json").write_text(json.dumps(
        {"sample_per_year": per_year, "sample_seed": sample_seed, "train_rows_per_regime": N_TRAIN,
         "explained_rows_per_regime": N_EXPLAIN, "seeds": SEEDS, "lightgbm_params": params,
         "lightgbm_version": lgb.__version__}, indent=2))
    return importance, type_effect, region_effect, imd_effect


if __name__ == "__main__":
    main()
