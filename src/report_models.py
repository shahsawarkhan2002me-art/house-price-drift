import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .eda import BLUES, INK, INK_2, SERIES, _spread_labels, savefig
from .experiments import OUT

MODEL_NAMES = {"area_median": "Area median", "hedonic": "Hedonic regression", "random_forest": "Random Forest",
               "xgboost": "XGBoost", "lightgbm": "LightGBM"}
DESIGN_NAMES = {"random": "Random 5-fold", "spatial": "Spatial (by local authority)",
                "temporal": "Temporal, trained 2015 to 2019", "rolling": "Rolling 5-year retrain"}


def load():
    return {name: pd.read_csv(OUT / f"{name}.csv") for name in
            ("overall", "fold_spread", "by_year", "by_region", "by_type", "significance", "timings", "tuning")}


def fig_design_comparison(overall):
    models, designs = list(MODEL_NAMES), list(DESIGN_NAMES)
    t = overall.pivot(index="model", columns="design", values="mdape").loc[models, designs] * 100
    fig, ax = plt.subplots(figsize=(8.4, 3.8))
    im = ax.imshow(t.values, cmap=BLUES, vmin=15, vmax=33, aspect="auto")
    for i in range(len(models)):
        for j in range(len(designs)):
            v = t.iat[i, j]
            ax.text(j, i, f"{v:.1f}%", ha="center", va="center", fontsize=9,
                    color="white" if v > 25 else INK, fontweight="bold" if v == t.iloc[:, j].min() else None)
    short = {"random": "Random\n5-fold", "spatial": "Spatial\n(by local authority)",
             "temporal": "Static temporal\n(trained 2015 to 2019)", "rolling": "Rolling\n5-year retrain"}
    ax.set_xticks(range(len(designs)), [short[d] for d in designs])
    ax.set_yticks(range(len(models)), [MODEL_NAMES[m] for m in models])
    ax.grid(False)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02).set_label("MdAPE (%)")
    ax.set_title("Median absolute percentage error by model and validation design (bold = best in design)")
    return savefig(fig, "fig7_design_comparison")


def fig_fold_spread(by_fold):
    designs = ["random", "spatial", "rolling"]
    models = list(MODEL_NAMES)
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 3.6), sharey=True)
    for ax, design in zip(axes, designs):
        d = by_fold[by_fold["design"] == design]
        data = [d.loc[d["model"] == m, "mdape"].values * 100 for m in models]
        ax.boxplot(data, vert=False, widths=0.55, patch_artist=True, showfliers=False,
                   boxprops={"facecolor": "#cde2fb", "edgecolor": SERIES[0]},
                   medianprops={"color": INK, "lw": 1.4}, whiskerprops={"color": INK_2},
                   capprops={"color": INK_2})
        for k, vals in enumerate(data, start=1):
            ax.scatter(vals, np.full(len(vals), k), s=12, color=SERIES[1], zorder=3)
        ax.set_yticks(range(1, len(models) + 1), [MODEL_NAMES[m] for m in models])
        ax.set_title(DESIGN_NAMES[design] + ("\n(one point per test year)" if design == "rolling" else
                                             "\n(one point per fold)"), fontsize=9)
        ax.set_xlabel("MdAPE (%)")
    fig.suptitle("Spread of error across folds", x=0.02, ha="left", fontsize=10, fontweight="bold", color=INK)
    fig.tight_layout()
    return savefig(fig, "fig18_fold_spread")


def fig_predicted_vs_actual(pred, model="lightgbm"):
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.7), sharex=True, sharey=True)
    lims = (np.log(20_000), np.log(3_000_000))
    ticks = [50_000, 100_000, 250_000, 500_000, 1_000_000, 2_500_000]
    for ax, design in zip(axes, ["random", "spatial"]):
        d = pred[(pred["design"] == design) & (pred["model"] == model)]
        hb = ax.hexbin(d["y"], d["pred"], gridsize=60, extent=lims * 2, bins="log", cmap=BLUES, mincnt=1)
        ax.plot(lims, lims, color=SERIES[1], lw=1)
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_xticks(np.log(ticks), [f"£{t / 1000:,.0f}k" for t in ticks], rotation=45)
        ax.set_yticks(np.log(ticks), [f"£{t / 1000:,.0f}k" for t in ticks])
        ax.grid(False)
        ax.set_title(DESIGN_NAMES[design], fontsize=9)
        ax.set_xlabel("Actual sale price")
    axes[0].set_ylabel("Predicted price")
    fig.colorbar(hb, ax=axes, fraction=0.03, pad=0.02).set_label("Sales (log scale)")
    fig.suptitle(f"{MODEL_NAMES[model]}: predicted vs actual price", x=0.02, ha="left", fontsize=10,
                 fontweight="bold", color=INK)
    return savefig(fig, "fig19_predicted_vs_actual")


def fig_residuals(pred, model="lightgbm"):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    bins = np.linspace(-1.2, 1.2, 121)
    for colour, design in zip(SERIES, DESIGN_NAMES):
        d = pred[(pred["design"] == design) & (pred["model"] == model)]
        err = d["pred"] - d["y"]
        ax.hist(err, bins=bins, density=True, histtype="step", lw=1.6, color=colour,
                label=f"{DESIGN_NAMES[design]} (median {np.median(err):+.3f})")
    ax.axvline(0, color=INK_2, lw=0.8, ls=":")
    ax.set_xlabel("Log error (predicted minus actual), 0.1 is about 10%")
    ax.set_ylabel("Density")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=2)
    ax.set_title(f"Distribution of {MODEL_NAMES[model]} errors by validation design")
    return savefig(fig, "fig20_residuals")


def fig_feature_correlation(n=100_000, seed=42):
    from .model_data import TE_LEVELS, load_sample, target_encode
    df = load_sample().sample(n=n, random_state=seed)
    te, _ = target_encode(df, df.iloc[:0], df["log_price"], seed=seed)
    frame = pd.DataFrame({
        "Log price": df["log_price"], "Sector encoding": te[f"te_{TE_LEVELS[0]}"],
        "District encoding": te[f"te_{TE_LEVELS[1]}"], "Local authority encoding": te[f"te_{TE_LEVELS[2]}"],
        "Latitude": df["lat"], "Longitude": df["lon"], "Deprivation decile": df["imd_decile"],
        "Months since 2015": df["months_since_start"], "Detached": (df["property_type"] == "D").astype(float),
        "Flat": (df["property_type"] == "F").astype(float), "Leasehold": (df["tenure"] == "L").astype(float),
        "New build": df["new_build"],
    })
    c = frame.corr(method="spearman")
    fig, ax = plt.subplots(figsize=(7, 5.8))
    im = ax.imshow(c.values, cmap="RdBu_r", vmin=-1, vmax=1)
    for i in range(len(c)):
        for j in range(len(c)):
            ax.text(j, i, f"{c.iat[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if abs(c.iat[i, j]) > 0.6 else INK)
    ax.set_xticks(range(len(c)), c.columns, rotation=60, ha="right")
    ax.set_yticks(range(len(c)), c.columns)
    ax.grid(False)
    ax.tick_params(length=0)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02).set_label("Spearman correlation")
    ax.set_title(f"Correlation between features and log price ({n:,} sampled sales)")
    return savefig(fig, "fig21_feature_correlation")


def fig_error_by_year(by_year):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for colour, model in zip([SERIES[1], SERIES[0]], ["hedonic", "lightgbm"]):
        for design, style in (("temporal", "--"), ("rolling", "-")):
            s = by_year[(by_year["model"] == model) & (by_year["design"] == design)].set_index("year")["mdape"] * 100
            ax.plot(s.index, s.values, color=colour, ls=style, lw=1.8, marker="o", ms=3.5)
            label = f"{MODEL_NAMES[model]}, {'static' if design == 'temporal' else 'rolling'}"
            ax.annotate(label, (s.index[-1], s.values[-1]), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=8, color=INK)
    ax.set_xlim(2019.7, 2027.3)
    ax.set_xticks(range(2020, 2026))
    ax.set_ylabel("MdAPE (%)")
    ax.set_title("Error by test year: static model trained on 2015 to 2019 vs rolling retrain")
    return savefig(fig, "fig8_error_by_year")


def fig_bias_by_year(pred):
    static = pred[(pred["design"] == "temporal") & (pred["model"] != "area_median")]
    bias = static.assign(pct=np.exp(static["pred"] - static["y"]) - 1).groupby(["model", "year"])["pct"].median() * 100
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.axhline(0, color=INK_2, lw=0.8)
    models = ["hedonic", "random_forest", "xgboost", "lightgbm"]
    for colour, model in zip(SERIES, models):
        s = bias.loc[model]
        ax.plot(s.index, s.values, color=colour, lw=1.8, marker="o", ms=3.5)
    ends = pd.Series({m: bias.loc[m].iloc[-1] for m in models})
    for model, y in _spread_labels(ends, gap=1.6).items():
        ax.annotate(MODEL_NAMES[model], (2025, ends[model]), xytext=(2025.15, y), textcoords="data",
                    va="center", fontsize=8, color=INK)
    ax.set_xlim(2019.7, 2026.6)
    ax.set_xticks(range(2020, 2026))
    ax.set_ylabel("Median signed error (%)")
    ax.set_title("Median over or under valuation by year, models trained on 2015 to 2019")
    return savefig(fig, "fig9_bias_by_year")


def fig_region_gap(by_region, model):
    t = by_region[by_region["model"] == model].pivot(index="region_name", columns="design", values="mdape") * 100
    t = t.sort_values("spatial")
    y = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.hlines(y, t["random"], t["spatial"], color="#c9c8c3", lw=1.5)
    ax.scatter(t["random"], y, s=42, color=SERIES[0], edgecolor="white", linewidth=1.5, zorder=3,
               label=DESIGN_NAMES["random"])
    ax.scatter(t["spatial"], y, s=42, color=SERIES[1], edgecolor="white", linewidth=1.5, zorder=3,
               label=DESIGN_NAMES["spatial"])
    ax.set_yticks(y, t.index)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("MdAPE (%)")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title(f"{MODEL_NAMES[model]} error by region: random vs spatial validation")
    return savefig(fig, "fig10_region_gap")


def write_summary(t, sample, params):
    o = t["overall"].copy()
    lines = ["# Model results", "",
             f"Sample: {sample['per_year']:,} sales per year, {sample['rows']:,} rows, seed {sample['seed']}, "
             f"{sample['local_authorities']} local authorities.", "",
             "## Overall by design", "",
             "| design | model | MdAPE | MAPE | within 10% | within 20% | R² (log) | MAE (£) | RMSE (£) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for _, r in o.sort_values(["design", "mdape"]).iterrows():
        lines.append(f"| {r['design']} | {MODEL_NAMES[r['model']]} | {r['mdape']:.1%} | {r['mape']:.1%} | "
                     f"{r['within_10']:.1%} | {r['within_20']:.1%} | {r['r2_log']:.3f} | {r['mae']:,.0f} | {r['rmse']:,.0f} |")
    lines += ["", "## Spread of MdAPE across folds", "", "| design | model | mean | std | min | max |", "|---|---|---|---|---|---|"]
    for _, r in t["fold_spread"].iterrows():
        lines.append(f"| {r['design']} | {MODEL_NAMES[r['model']]} | {r['mean']:.1%} | {r['std']:.2%} | "
                     f"{r['min']:.1%} | {r['max']:.1%} |")
    lines += ["", "## Paired Wilcoxon signed-rank tests on absolute log errors", "",
              "Negative median difference means `a` has smaller errors than `b`.", "",
              "| comparison | design | model | a | b | n | median difference | share a better | p |",
              "|---|---|---|---|---|---|---|---|---|"]
    for _, r in t["significance"].iterrows():
        model = MODEL_NAMES.get(r.get("model"), "") if isinstance(r.get("model"), str) else ""
        lines.append(f"| {r['comparison']} | {r['design']} | {model} | {r['a']} | {r['b']} | {int(r['n']):,} | "
                     f"{r['median_difference']:.4f} | {r['share_a_better']:.1%} | {r['p_value']:.2g} |")
    lines += ["", "## Chosen hyperparameters", "", "```", json.dumps(params, indent=2), "```"]
    (OUT / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    t = load()
    pred = pd.read_parquet(OUT / "predictions.parquet", columns=["design", "model", "year", "y", "pred"])
    sample = json.loads((OUT / "sample.json").read_text())
    params = json.loads((OUT / "chosen_params.json").read_text())
    best = t["overall"][t["overall"]["design"] == "spatial"].sort_values("mdape")["model"].iloc[0]
    fig_design_comparison(t["overall"])
    fig_error_by_year(t["by_year"])
    fig_bias_by_year(pred)
    fig_region_gap(t["by_region"], best)
    fig_fold_spread(pd.read_csv(OUT / "by_fold.csv"))
    fig_predicted_vs_actual(pred)
    fig_residuals(pred)
    fig_feature_correlation()
    plt.close("all")
    write_summary(t, sample, params)


if __name__ == "__main__":
    main()
