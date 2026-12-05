import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.ticker import FuncFormatter

from . import config
from .download import download
from .ppd import read_ppd, standard_sales

EDA_DIR = config.REPORTS / "eda"
FIG_DIR = config.REPORTS / "figures"

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, INK_2, GRID, BAND = "#0b0b0b", "#52514e", "#e4e3df", "#f1f0ec"
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b"])

TYPE_NAMES = {"D": "Detached", "S": "Semi-detached", "T": "Terraced", "F": "Flat"}
REGIME_NAMES = {"pre_covid": "Pre-COVID", "covid_sdlt": "COVID and SDLT holiday",
                "higher_rates": "Higher rates"}
COLUMNS = ["date", "year", "price", "log_price", "property_type", "new_build", "tenure",
           "region_name", "nation", "lad_code", "lad_name", "lat", "lon", "imd_decile", "bank_rate", "regime"]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK_2, "axes.labelcolor": INK_2,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlecolor": INK,
    "legend.frameon": False, "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
})

pounds = FuncFormatter(lambda v, _: f"£{v / 1000:,.0f}k")


def load_sales(columns=COLUMNS):
    df = pd.read_parquet(config.SALES_DIR, columns=columns)
    if "year" in df:
        df["year"] = df["year"].astype(int)
    for c in ("log_price", "lat", "lon", "bank_rate"):
        if c in df:
            df[c] = df[c].astype("float32")
    if "price" in df:
        df["price"] = df["price"].astype("int32")
    return df


def save(table, name):
    EDA_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(EDA_DIR / f"{name}.csv")
    return table


def savefig(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png", facecolor="white")
    return fig


def yearly_summary(df):
    g = df.groupby("year")
    t = pd.DataFrame({
        "sales": g.size(),
        "median_price": g["price"].median(),
        "mean_price": g["price"].mean().round(0),
        "share_new_build": g["new_build"].mean().round(4),
        "share_leasehold": g["tenure"].apply(lambda s: (s == "L").mean()).round(4),
        "share_wales": g["nation"].apply(lambda s: (s == "Wales").mean()).round(4),
    })
    mix = pd.crosstab(df["year"], df["property_type"], normalize="index").round(4)
    mix.columns = [f"share_{TYPE_NAMES[c].lower().replace('-', '_')}" for c in mix.columns]
    return save(t.join(mix), "yearly_summary")


def monthly_summary(df):
    month = df["date"].dt.to_period("M")
    g = df.groupby(month)
    t = pd.DataFrame({"sales": g.size(), "median_price": g["price"].median(),
                      "bank_rate": g["bank_rate"].mean().round(3)})
    t.index.name = "month"
    return save(t, "monthly_summary")


def median_by(df, rows, cols, name):
    t = df.pivot_table(index=rows, columns=cols, values="price", aggfunc="median", observed=True)
    return save(t, name)


def regime_change(table):
    out = table.copy()
    out["change_pre_to_covid"] = (out["covid_sdlt"] / out["pre_covid"] - 1).round(4)
    out["change_covid_to_higher"] = (out["higher_rates"] / out["covid_sdlt"] - 1).round(4)
    return out


def type_index(df):
    t = df.pivot_table(index="year", columns="property_type", values="price", aggfunc="median", observed=True)
    return save((t / t.iloc[0] * 100).round(1), "type_index_2015")


def morans_i(values, lat, lon, k=8, permutations=999, seed=0):
    x = np.radians(lon) * 6371 * np.cos(np.radians(lat.mean()))
    y = np.radians(lat) * 6371
    d = np.hypot(x[:, None] - x[None, :], y[:, None] - y[None, :])
    neighbours = np.argsort(d, axis=1)[:, 1:k + 1]

    # with row-standardised k-nearest-neighbour weights the spatial lag is the
    # neighbour mean, and Moran's I reduces to z'Wz / z'z
    def stat(z):
        return float((z * z[neighbours].mean(axis=1)).sum() / (z * z).sum())

    z = values - values.mean()
    observed = stat(z)
    rng = np.random.default_rng(seed)
    null = np.array([stat(rng.permutation(z)) for _ in range(permutations)])
    p = (np.sum(null >= observed) + 1) / (permutations + 1)
    return {"morans_i": round(observed, 4), "expected_under_null": round(-1 / (len(z) - 1), 4),
            "p_value": round(float(p), 4), "k": k, "areas": int(len(z))}


def local_authority_prices(df, years=(2023, 2025)):
    recent = df[df["year"].between(*years)]
    t = recent.groupby("lad_code", observed=True).agg(
        lad_name=("lad_name", "first"), nation=("nation", "first"), sales=("price", "size"),
        median_price=("price", "median"), lat=("lat", "mean"), lon=("lon", "mean"))
    return save(t.sort_values("median_price", ascending=False), "local_authority_prices")


def skewness(df, n=500_000, seed=0):
    s = df.sample(min(n, len(df)), random_state=seed)
    return {"price_skew": round(float(s["price"].skew()), 3), "log_price_skew": round(float(s["log_price"].skew()), 3)}


def price_tail(year=2024, keep_raw=False):
    cached_summary = EDA_DIR / f"price_tail_{year}.json"
    cached_hist = EDA_DIR / f"price_tail_{year}_histogram.csv"
    if cached_summary.exists() and cached_hist.exists():
        return json.loads(cached_summary.read_text()), pd.read_csv(cached_hist)

    path = config.RAW / f"pp-{year}.csv"
    download(config.PPD_URL.format(year=year), path)
    sales = standard_sales(read_ppd(path))
    cut = float(sales.loc[sales["price"] >= config.MIN_PRICE, "price"].quantile(
        config.UPPER_QUANTILE, interpolation="higher"))
    low, high = sales[sales["price"] < config.MIN_PRICE], sales[sales["price"] > cut]
    summary = {
        "year": year, "standard_sales": len(sales), "upper_cutoff": cut,
        "below_minimum": len(low), "above_cutoff": len(high),
        "min_price": int(sales["price"].min()), "max_price": int(sales["price"].max()),
        "median_below_minimum": float(low["price"].median()),
        "median_above_cutoff": float(high["price"].median()),
        "above_cutoff_by_type": high["property_type"].value_counts().to_dict(),
        "below_minimum_by_type": low["property_type"].value_counts().to_dict(),
    }
    hist_edges = np.linspace(2, 8.5, 131)
    counts, _ = np.histogram(np.log10(sales["price"].clip(lower=100)), bins=hist_edges)
    hist = pd.DataFrame({"log10_left": hist_edges[:-1], "sales": counts})
    save(hist.set_index("log10_left"), f"price_tail_{year}_histogram")
    cached_summary.write_text(json.dumps(summary, indent=2, default=int))
    if not keep_raw:
        path.unlink()
    return summary, hist


def _shade_covid(ax, monthly=True):
    if monthly:
        ax.axvspan(pd.Timestamp("2020-03-23"), pd.Timestamp("2022-01-01"), color=BAND, lw=0)
    else:
        ax.axvspan(2019.75, 2021.5, color=BAND, lw=0)


def fig_market_overview(monthly):
    idx = monthly.index.to_timestamp()
    fig, axes = plt.subplots(3, 1, figsize=(7, 6.4), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1, 0.7], "hspace": 0.35})
    panels = [(monthly["sales"] / 1000, "Sales per month (thousands)", None),
              (monthly["median_price"], "Median sale price", pounds),
              (monthly["bank_rate"], "Bank Rate (%)", None)]
    for ax, (series, title, fmt) in zip(axes, panels):
        _shade_covid(ax)
        ax.plot(idx, series, color=SERIES[0], lw=1.6)
        ax.set_title(title)
        if fmt:
            ax.yaxis.set_major_formatter(fmt)
    axes[0].text(pd.Timestamp("2020-04-15"), axes[0].get_ylim()[1] * 0.97, "COVID and\nSDLT holiday",
                 va="top", fontsize=8, color=INK_2)
    fig.suptitle("Sales volume, median price and Bank Rate, England and Wales, 2015 to 2025",
                 x=0.125, ha="left", fontsize=10, color=INK)
    return savefig(fig, "fig1_market_overview")


def _spread_labels(ends, gap):
    # nudge end labels apart so lines that finish close together stay readable
    ordered = ends.sort_values()
    placed = {}
    last = -np.inf
    for key, value in ordered.items():
        last = max(value, last + gap)
        placed[key] = last
    return placed


def fig_type_index(index):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    _shade_covid(ax, monthly=False)
    for colour, t in zip(SERIES, ["D", "S", "T", "F"]):
        ax.plot(index.index, index[t], color=colour, lw=1.8, marker="o", ms=3.5)
    for t, y in _spread_labels(index.iloc[-1], gap=2.6).items():
        ax.annotate(f"{TYPE_NAMES[t]} {index[t].iloc[-1]:.0f}", (index.index[-1], index[t].iloc[-1]),
                    xytext=(index.index[-1] + 0.25, y), textcoords="data", va="center", fontsize=8, color=INK)
    ax.axhline(100, color=INK_2, lw=0.8)
    ax.set_xticks(range(index.index[0], index.index[-1] + 1, 2))
    ax.set_xlim(index.index[0] - 0.3, index.index[-1] + 1.9)
    ax.set_ylabel("Median price index (2015 = 100)")
    ax.set_title("Median price by property type, indexed to 2015")
    return savefig(fig, "fig2_type_index")


def fig_region_change(region_table):
    t = region_table.sort_values("change_pre_to_covid")
    y = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.axvline(0, color=INK_2, lw=0.8)
    for colour, col, label in [(SERIES[0], "change_pre_to_covid", "Pre-COVID to COVID and SDLT holiday"),
                               (SERIES[1], "change_covid_to_higher", "COVID and SDLT holiday to higher rates")]:
        ax.scatter(t[col] * 100, y, s=42, color=colour, edgecolor="white", linewidth=1.5, label=label, zorder=3)
    ax.set_yticks(y, t.index)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Change in median sale price between regimes (%)")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title("Change in median price by region across market regimes")
    return savefig(fig, "fig3_region_change")


def fig_deprivation(imd_table):
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for colour, nation in zip(SERIES, ["England", "Wales"]):
        s = imd_table.loc[nation]
        ax.plot(s.index, s.values, color=colour, lw=1.8, marker="o", ms=4)
        ax.annotate(nation, (s.index[-1], s.values[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=8, color=INK)
    ax.set_xticks(range(1, 11))
    ax.set_xlim(0.6, 11.2)
    ax.yaxis.set_major_formatter(pounds)
    ax.set_xlabel("Deprivation decile within nation (1 = most deprived)")
    ax.set_ylabel("Median sale price")
    ax.set_title("Median price by deprivation decile, 2015 to 2025")
    return savefig(fig, "fig4_deprivation")


def fig_local_authority_map(la, moran):
    fig, ax = plt.subplots(figsize=(5.6, 6.4))
    sc = ax.scatter(la["lon"], la["lat"], c=la["median_price"], cmap=BLUES,
                    norm=LogNorm(la["median_price"].min(), la["median_price"].max()),
                    s=26, edgecolor="white", linewidth=0.6)
    cb = fig.colorbar(sc, ax=ax, shrink=0.6, pad=0.02)
    ticks = [150_000, 200_000, 300_000, 500_000, 1_000_000]
    cb.set_ticks(ticks, labels=["£150k", "£200k", "£300k", "£500k", "£1m"])
    cb.minorticks_off()
    cb.set_label("Median sale price 2023 to 2025 (log scale)", color=INK_2)
    cb.outline.set_visible(False)
    ax.set_aspect(1 / np.cos(np.radians(52.5)))
    ax.set_xticks([]); ax.set_yticks([])
    ax.grid(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_title(f"Median price by local authority\n"
                 f"Moran's I = {moran['morans_i']:.2f} (k = {moran['k']}, p = {moran['p_value']:.3f})")
    return savefig(fig, "fig5_local_authority_map")


def fig_price_distribution(df, tail_hist, tail):
    s = df.sample(500_000, random_state=0)
    fig, axes = plt.subplots(1, 3, figsize=(9, 3), gridspec_kw={"wspace": 0.3})
    axes[0].hist(s["price"].clip(upper=1_500_000), bins=80, color=SERIES[0])
    axes[0].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"£{v / 1e6:.1f}m"))
    axes[0].set_title("Sale price (capped at £1.5m)")
    axes[1].hist(s["log_price"], bins=80, color=SERIES[0])
    axes[1].set_title("log(price)")
    ax = axes[2]
    ax.bar(tail_hist["log10_left"], tail_hist["sales"], width=0.05, align="edge", color=SERIES[0])
    ax.set_yscale("log")
    for value in (config.MIN_PRICE, tail["upper_cutoff"]):
        ax.axvline(np.log10(value), color=INK, lw=1, ls="--")
    ax.set_xticks([3, 5, 7], ["£1k", "£100k", "£10m"])
    ax.set_title(f"{tail['year']} standard sales, before cut-offs")
    axes[0].set_yticks([])
    axes[1].set_yticks([])
    fig.suptitle("Price distribution, log transform and outlier cut-offs",
                 x=0.125, y=1.04, ha="left", fontsize=10, color=INK)
    return savefig(fig, "fig6_price_distribution")


def main():
    df = load_sales()
    yearly = yearly_summary(df)
    monthly = monthly_summary(df)
    types = regime_change(median_by(df, "property_type", "regime", "median_type_regime"))
    regions = regime_change(median_by(df, "region_name", "regime", "median_region_regime"))
    save(types, "median_type_regime")
    save(regions, "median_region_regime")
    imd = median_by(df, "nation", "imd_decile", "median_nation_imd")
    index = type_index(df)
    la = local_authority_prices(df)
    moran = morans_i(np.log(la["median_price"].to_numpy()), la["lat"].to_numpy(), la["lon"].to_numpy())
    skew = skewness(df)
    tail, tail_hist = price_tail()

    fig_market_overview(monthly)
    fig_type_index(index)
    fig_region_change(regions)
    fig_deprivation(imd)
    fig_local_authority_map(la, moran)
    fig_price_distribution(df, tail_hist, tail)
    plt.close("all")

    stats = {"moran": moran, "skew": skew, "tail": tail}
    (EDA_DIR / "stats.json").write_text(pd.Series(stats).to_json(indent=2))
    return {"yearly": yearly, "monthly": monthly, "types": types, "regions": regions,
            "imd": imd, "index": index, "la": la, **stats}


if __name__ == "__main__":
    main()
