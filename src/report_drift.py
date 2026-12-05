import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from .eda import INK, INK_2, REGIME_NAMES, SERIES, TYPE_NAMES, _spread_labels, savefig
from .explain import OUT, REGIMES

PSI_LABELS = {"log_price": "Sale price (log)", "max_input_psi": "Largest input feature",
              "property_type": "Property type", "region_name": "Region"}


def _quarter_index(q):
    return pd.PeriodIndex(q, freq="Q").to_timestamp()


def fig_psi_and_error(mon):
    x = _quarter_index(mon["quarter"])
    fig, axes = plt.subplots(2, 1, figsize=(7, 5.6), sharex=True, gridspec_kw={"hspace": 0.3})
    ax = axes[0]
    for level in (0.1, 0.25):
        ax.axhline(level, color=INK_2, lw=0.8, ls=":")
        ax.text(x.min(), level, f" PSI {level}", va="bottom", fontsize=7, color=INK_2)
    cols = ["log_price", "max_input_psi", "property_type", "region_name"]
    for colour, col in zip(SERIES, cols):
        ax.plot(x, mon[col], color=colour, lw=1.6)
    label_x = x[-1] + pd.Timedelta(days=60)
    for col, y in _spread_labels(mon[cols].iloc[-1], gap=0.022).items():
        ax.text(label_x, y, PSI_LABELS[col], va="center", fontsize=8, color=INK)
    ax.set_title("Population Stability Index against 2015 to 2019")
    ax = axes[1]
    for colour, col, label in ((SERIES[0], "mdape_temporal", "Static, trained 2015 to 2019"),
                               (SERIES[1], "mdape_rolling", "Rolling 5-year retrain")):
        s = mon[["quarter", col]].dropna()
        ax.plot(_quarter_index(s["quarter"]), s[col] * 100, color=colour, lw=1.6)
        ax.annotate(label, (_quarter_index(s["quarter"])[-1], s[col].iloc[-1] * 100), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=8, color=INK)
    ax.set_title("LightGBM MdAPE by quarter (%)")
    ax.set_xlim(x.min(), x.max() + pd.Timedelta(days=1100))
    ax.set_xticks(pd.to_datetime([f"{y}-01-01" for y in range(2016, 2027, 2)]), [str(y) for y in range(2016, 2027, 2)])
    fig.suptitle("Data drift and model error, 2015 to 2025", x=0.125, ha="left", fontsize=10, color=INK)
    return savefig(fig, "fig11_psi_and_error")


def _regime_dots(ax, table, levels, value, low, high, labels):
    y = np.arange(len(levels))
    offsets = {r: o for r, o in zip(REGIMES, (0.22, 0, -0.22))}
    for colour, regime in zip(SERIES, REGIMES):
        t = table[table["regime"] == regime].set_index("level").reindex(levels)
        yy = y + offsets[regime]
        ax.hlines(yy, t[low], t[high], color=colour, lw=1.2)
        ax.scatter(t[value], yy, s=36, color=colour, edgecolor="white", linewidth=1.2, zorder=3,
                   label=REGIME_NAMES[regime])
    ax.set_yticks(y, labels)
    ax.grid(axis="y", visible=False)
    ax.axvline(0, color=INK_2, lw=0.8)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=3, fontsize=8)


def fig_importance(imp):
    order = imp.groupby("group")["mean"].mean().sort_values().index.tolist()
    t = imp.rename(columns={"group": "level"}).assign(low=lambda d: d["mean"] - d["std"],
                                                      high=lambda d: d["mean"] + d["std"])
    fig, ax = plt.subplots(figsize=(7, 3.8))
    _regime_dots(ax, t, order, "mean", "low", "high", order)
    ax.set_xlabel("Mean |SHAP| (log price units), whiskers are one standard deviation over 3 seeds")
    ax.set_title("Global importance of feature groups by market regime", pad=34)
    return savefig(fig, "fig12_shap_importance")


def fig_type_effect(te):
    levels = ["D", "S", "F"]
    fig, ax = plt.subplots(figsize=(7, 3))
    _regime_dots(ax, te, levels, "pct_vs_reference", "pct_min_seed", "pct_max_seed",
                 [TYPE_NAMES[t] for t in levels])
    ax.set_xlabel("Contribution relative to terraced houses (%), whiskers: range over 3 seeds")
    ax.set_title("Property type effect on price by market regime", pad=34)
    return savefig(fig, "fig13_shap_type_effect")


def fig_region_effect(re):
    levels = (re[re["regime"] == "pre_covid"].sort_values("pct_vs_reference")["level"]
              .loc[lambda s: s != "North East"].tolist())
    fig, ax = plt.subplots(figsize=(7, 4.6))
    _regime_dots(ax, re, levels, "pct_vs_reference", "pct_min_seed", "pct_max_seed", levels)
    ax.set_xlabel("Location contribution relative to the North East (%), whiskers show range over 3 seeds")
    ax.set_title("Location effect on price by region and market regime", pad=34)
    return savefig(fig, "fig14_shap_region_effect")


def fig_imd_effect(ie):
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for colour, regime in zip(SERIES, REGIMES):
        t = ie[ie["regime"] == regime].sort_values("level")
        ax.fill_between(t["level"], t["pct_min_seed"], t["pct_max_seed"], color=colour, alpha=0.15, lw=0)
        ax.plot(t["level"], t["pct_vs_reference"], color=colour, lw=1.8, marker="o", ms=3.5)
    ends = pd.Series({r: ie[(ie["regime"] == r) & (ie["level"] == 10)]["pct_vs_reference"].iloc[0] for r in REGIMES})
    for regime, y in _spread_labels(ends, gap=2.2).items():
        ax.text(10.3, y, REGIME_NAMES[regime], va="center", fontsize=8, color=INK)
    ax.set_xticks(range(1, 11))
    ax.set_xlim(0.7, 12.6)
    ax.set_xlabel("Deprivation decile (1 = most deprived)")
    ax.set_ylabel("Contribution vs decile 1 (%)")
    ax.set_title("Deprivation effect on price by market regime")
    return savefig(fig, "fig15_shap_imd_effect")


def fig_beeswarm(regime="higher_rates"):
    values = pd.read_parquet(OUT / f"shap_values_{regime}.parquet").drop(columns="regime")
    features = pd.read_parquet(OUT / f"shap_features_{regime}.parquet").drop(columns="regime")
    plt.figure()
    shap.summary_plot(values.values, features, max_display=12, show=False, plot_size=(7, 4.8))
    fig = plt.gcf()
    fig.axes[0].set_title(f"SHAP summary, LightGBM trained on the {REGIME_NAMES[regime].lower()} regime",
                          loc="left", fontsize=10, fontweight="bold")
    return savefig(fig, "fig16_shap_beeswarm")


def fig_waterfall(regime="higher_rates"):
    values = pd.read_parquet(OUT / f"shap_values_{regime}.parquet").drop(columns="regime")
    features = pd.read_parquet(OUT / f"shap_features_{regime}.parquet").drop(columns="regime")
    rows = pd.read_parquet(OUT / f"shap_rows_{regime}.parquet")
    total = values.sum(axis=1)
    i = int(np.argsort(np.abs(total.values - total.median()))[0])
    import lightgbm as lgb
    booster = lgb.Booster(model_file=str(OUT / f"lightgbm_{regime}.txt"))
    base = float(booster.predict(features.iloc[[i]], pred_contrib=True)[0, -1])
    explanation = shap.Explanation(values=values.iloc[i].values, base_values=base,
                                   data=features.iloc[i].values, feature_names=list(features.columns))
    plt.figure()
    shap.plots.waterfall(explanation, max_display=10, show=False)
    fig = plt.gcf()
    fig.set_size_inches(7, 4.6)
    r = rows.iloc[i]
    fig.axes[0].set_title(f"Explanation of one {TYPE_NAMES[r['property_type']].lower()} sale in "
                          f"{r['region_name']} (log price units)", loc="left", fontsize=10, fontweight="bold")
    return savefig(fig, "fig17_shap_waterfall")


def main():
    mon = pd.read_csv(OUT / "monitoring_quarterly.csv")
    fig_psi_and_error(mon)
    fig_importance(pd.read_csv(OUT / "shap_importance.csv"))
    fig_type_effect(pd.read_csv(OUT / "shap_type_effect.csv"))
    fig_region_effect(pd.read_csv(OUT / "shap_region_effect.csv"))
    fig_imd_effect(pd.read_csv(OUT / "shap_imd_effect.csv"))
    fig_beeswarm()
    fig_waterfall()
    plt.close("all")


if __name__ == "__main__":
    main()
