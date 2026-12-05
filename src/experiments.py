import argparse
import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold, train_test_split

from . import config
from .evaluation import metrics, paired_test, summarise
from .model_data import build_matrix, load_sample
from .models import DEFAULT_PARAMS, MODELS, fit_predict, make_model

OUT = config.REPORTS / "models"
DESIGNS = ["random", "spatial", "temporal", "rolling"]
TEST_YEARS = list(range(2020, 2026))
TRAIN_END = 2019
ROLLING_WINDOW = 5
GRIDS = {
    "random_forest": [{"min_samples_leaf": l, "max_features": f} for l in (10, 30) for f in (0.33, 0.6)],
    "xgboost": [{"max_depth": d, "learning_rate": r} for d in (6, 10) for r in (0.05, 0.1)],
    "lightgbm": [{"num_leaves": n, "learning_rate": r} for n in (31, 127) for r in (0.05, 0.1)],
}


def splits(df, design, seed=0):
    idx = np.arange(len(df))
    if design == "random":
        for k, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=seed).split(idx)):
            yield f"fold{k}", tr, te
    elif design == "spatial":
        for k, (tr, te) in enumerate(GroupKFold(5).split(idx, groups=df["lad_code"])):
            yield f"fold{k}", tr, te
    elif design == "temporal":
        yield f"train_2015_{TRAIN_END}", idx[df["year"] <= TRAIN_END], idx[df["year"] > TRAIN_END]
    elif design == "rolling":
        for year in TEST_YEARS:
            window = df["year"].between(year - ROLLING_WINDOW, year - 1)
            yield f"test_{year}", idx[window], idx[df["year"] == year]
    else:
        raise ValueError(design)


def tune(df, regions, seed=0):
    data = df[df["year"] <= TRAIN_END]
    train, val = train_test_split(data, test_size=0.2, random_state=seed)
    X_tr, X_val = build_matrix(train, val, regions, seed)
    y_tr, y_val = train["log_price"].values, val["log_price"].values
    results, chosen = [], {}
    for name, grid in GRIDS.items():
        best = None
        for params in grid:
            p = {**DEFAULT_PARAMS[name], **params}
            start = time.time()
            if name == "lightgbm":
                model = make_model(name, {**p, "n_estimators": 3000}, seed)
                model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)],
                          callbacks=[lgb.early_stopping(50, verbose=False)])
                p["n_estimators"] = int(model.best_iteration_)
            elif name == "xgboost":
                model = make_model(name, {**p, "n_estimators": 3000, "early_stopping_rounds": 50}, seed)
                model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
                p["n_estimators"] = int(model.best_iteration) + 1
            else:
                model = make_model(name, p, seed).fit(X_tr, y_tr)
            m = metrics(y_val, model.predict(X_val))
            results.append({"model": name, **params, "n_estimators": p.get("n_estimators"),
                            "mdape": m["mdape"], "rmse_log": float(np.sqrt(np.mean((model.predict(X_val) - y_val) ** 2))),
                            "seconds": round(time.time() - start, 1)})
            if best is None or m["mdape"] < best[0]:
                best = (m["mdape"], {k: v for k, v in p.items() if k != "early_stopping_rounds"})
            print(f"  tune {name} {params}: MdAPE {m['mdape']:.4f}")
        chosen[name] = best[1]
    return chosen, pd.DataFrame(results)


def run_design(df, design, regions, params, seed=0):
    frames, timings = [], []
    for fold, tr, te in splits(df, design, seed):
        train, test = df.iloc[tr], df.iloc[te]
        X_tr, X_te = build_matrix(train, test, regions, seed)
        for name in MODELS:
            start = time.time()
            pred = fit_predict(name, train, test, X_tr, X_te, params.get(name), seed)
            timings.append({"design": design, "fold": fold, "model": name, "seconds": round(time.time() - start, 1),
                            "train_rows": len(train), "test_rows": len(test)})
            frames.append(pd.DataFrame({
                "design": design, "fold": fold, "model": name,
                "transaction_id": test["transaction_id"].values, "year": test["year"].values,
                "region_name": test["region_name"].values, "property_type": test["property_type"].values,
                "regime": test["regime"].values, "y": test["log_price"].values, "pred": pred,
            }))
        print(f"  {design} {fold}: {len(train):,} train / {len(test):,} test")
    return pd.concat(frames, ignore_index=True), pd.DataFrame(timings)


def significance(pred):
    pred = pred.assign(abs_err=(pred["pred"] - pred["y"]).abs())
    rows = []
    overall = summarise(pred, ["design", "model"])
    for design, g in pred.groupby("design"):
        best = overall[overall["design"] == design].sort_values("mdape")["model"].iloc[0]
        wide = g.pivot_table(index=["fold", "transaction_id"], columns="model", values="abs_err")
        for other in MODELS:
            if other != best:
                rows.append({"comparison": "best model vs other", "design": design, "a": best, "b": other,
                             **paired_test(wide[best], wide[other])})

    for a, b in [("random", "spatial"), ("rolling", "temporal")]:
        sub = pred[pred["design"].isin([a, b])]
        if sub["design"].nunique() < 2:
            continue
        if a == "rolling":
            # both designs train on 2015 to 2019 when testing 2020, so those rows are identical
            sub = sub[sub["year"] > TEST_YEARS[0]]
        wide = sub.pivot_table(index=["model", "transaction_id"], columns="design", values="abs_err")
        for model in MODELS:
            w = wide.loc[model].dropna()
            rows.append({"comparison": f"{a} vs {b}", "design": f"{a}/{b}", "a": a, "b": b, "model": model,
                         **paired_test(w[a], w[b])})
    return pd.DataFrame(rows)


def write_results(pred, timings, tuning, chosen, sample_info):
    OUT.mkdir(parents=True, exist_ok=True)
    overall = summarise(pred, ["design", "model"])
    by_fold = summarise(pred, ["design", "model", "fold"])
    spread = by_fold.groupby(["design", "model"])["mdape"].agg(["mean", "std", "min", "max"]).reset_index()
    by_year = summarise(pred[pred["design"].isin(["temporal", "rolling"])], ["design", "model", "year"])
    by_region = summarise(pred, ["design", "model", "region_name"])
    by_type = summarise(pred, ["design", "model", "property_type"])
    sig = significance(pred)

    for name, table in [("overall", overall), ("by_fold", by_fold), ("fold_spread", spread), ("by_year", by_year),
                        ("by_region", by_region), ("by_type", by_type), ("significance", sig),
                        ("timings", timings), ("tuning", tuning)]:
        table.to_csv(OUT / f"{name}.csv", index=False)
    (OUT / "chosen_params.json").write_text(json.dumps(chosen, indent=2))
    (OUT / "sample.json").write_text(json.dumps(sample_info, indent=2))
    pred.to_parquet(OUT / "predictions.parquet", index=False)
    return overall, spread, by_year, sig


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train baselines and ML models under four validation designs.")
    parser.add_argument("--per-year", type=int, default=30_000)
    parser.add_argument("--designs", nargs="*", default=DESIGNS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-tuning", action="store_true", help="reuse reports/models/chosen_params.json")
    args = parser.parse_args(argv)

    df = load_sample(args.per_year, args.seed)
    regions = sorted(df["region_code"].unique())
    sample_info = {"per_year": args.per_year, "seed": args.seed, "rows": len(df),
                   "years": sorted(df["year"].unique().tolist()), "local_authorities": int(df["lad_code"].nunique())}
    print(f"sample: {len(df):,} rows")

    OUT.mkdir(parents=True, exist_ok=True)
    if args.skip_tuning:
        chosen = json.loads((OUT / "chosen_params.json").read_text())
        tuning = pd.read_csv(OUT / "tuning.csv")
    else:
        chosen, tuning = tune(df, regions, args.seed)
        (OUT / "chosen_params.json").write_text(json.dumps(chosen, indent=2))
        tuning.to_csv(OUT / "tuning.csv", index=False)

    preds, times = [], []
    for design in args.designs:
        start = time.time()
        p, t = run_design(df, design, regions, chosen, args.seed)
        p.to_parquet(OUT / f"predictions_{design}.parquet", index=False)
        preds.append(p)
        times.append(t)
        print(f"{design} done in {time.time() - start:.0f}s")

    overall, *_ = write_results(pd.concat(preds, ignore_index=True), pd.concat(times, ignore_index=True),
                                tuning, chosen, sample_info)
    print(overall[["design", "model", "mdape", "within_10", "within_20", "r2_log"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
