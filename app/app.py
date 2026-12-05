import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.valuation import Valuer  # noqa: E402

DATA = ROOT / "app" / "data"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#6250d6"]
GREY = "#52514e"
TYPE_NAMES = {"All": "All types", "D": "Detached", "S": "Semi-detached", "T": "Terraced", "F": "Flat"}
REGIME_NAMES = {"pre_covid": "Pre-COVID", "covid_sdlt": "COVID and SDLT holiday", "higher_rates": "Higher rates"}
MODEL_NAMES = {"area_median": "Area median", "hedonic": "Hedonic regression", "random_forest": "Random Forest",
               "xgboost": "XGBoost", "lightgbm": "LightGBM"}
ATTRIBUTION = (
    "Contains HM Land Registry data © Crown copyright and database right 2026. This data is licensed under the "
    "Open Government Licence v3.0. Source: Office for National Statistics licensed under the Open Government "
    "Licence v3.0. Contains OS data © Crown copyright and database right 2026. Contains Royal Mail data © Royal "
    "Mail copyright and database right 2026. Deprivation data: MHCLG and Welsh Government (OGL v3.0). "
    "Bank Rate: Source: Bank of England."
)

st.set_page_config(page_title="House Prices and Market Drift", page_icon="🏠", layout="wide")


@st.cache_data
def load(name):
    path = DATA / name
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


@st.cache_resource
def valuer():
    return Valuer(DATA)


def style(fig, height=380):
    fig.update_layout(template="simple_white", height=height, margin=dict(l=10, r=10, t=40, b=10),
                      legend=dict(orientation="h", y=1.08, x=0, title=None), hovermode="x unified")
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#e4e3df", showgrid=True)
    return fig


def shade_covid(fig):
    fig.add_vrect(x0="2020-03-23", x1="2022-01-01", fillcolor="#f1f0ec", line_width=0, layer="below",
                  annotation_text="COVID and SDLT holiday", annotation_position="top left",
                  annotation_font_size=10, annotation_font_color=GREY)
    return fig


def trends_tab():
    trends = load("trends.parquet")
    c1, c2, c3 = st.columns([1, 2, 2])
    levels = ["England and Wales", "Nation", "Region", "Local authority", "Postcode district"]
    level = c1.selectbox("Area level", levels, index=2)
    areas = trends[trends["level"] == level][["area_code", "area_name"]].drop_duplicates()
    areas = areas.astype(str).sort_values("area_name")
    names = areas["area_name"].tolist()
    default = names.index("London") if "London" in names else 0
    area = c2.selectbox("Area", names, index=default)
    types = c3.multiselect("Property types", list(TYPE_NAMES), default=["All", "D", "F"],
                           format_func=TYPE_NAMES.get)
    if not types:
        st.info("Pick at least one property type.")
        return
    code = areas.loc[areas["area_name"] == area, "area_code"].iloc[0]
    sel = trends[(trends["level"] == level) & (trends["area_code"] == code) & trends["property_type"].isin(types)].copy()
    sel = sel.astype({"property_type": str, "quarter": str})
    sel["date"] = pd.PeriodIndex(sel["quarter"], freq="Q").to_timestamp()
    sel["type"] = sel["property_type"].map(TYPE_NAMES)
    colours = {TYPE_NAMES[t]: SERIES[i] for i, t in enumerate(TYPE_NAMES)}

    fig = px.line(sel.sort_values("date"), x="date", y="median_price", color="type", color_discrete_map=colours,
                  labels={"median_price": "Median price (£)", "date": "", "type": ""},
                  title=f"Quarterly median sale price, {area}")
    fig.update_traces(line_width=2, hovertemplate="£%{y:,.0f}")
    fig.update_yaxes(tickprefix="£", tickformat=",.0f")
    st.plotly_chart(shade_covid(style(fig)), width="stretch")

    vol = px.bar(sel[sel["property_type"] == types[0]].sort_values("date"), x="date", y="sales",
                 labels={"sales": "Sales", "date": ""}, title=f"Sales per quarter ({TYPE_NAMES[types[0]].lower()})")
    vol.update_traces(marker_color=SERIES[0], hovertemplate="%{y:,} sales")
    st.plotly_chart(style(vol, 220), width="stretch")
    st.caption("Medians are only shown where a quarter has at least 5 sales. Individual sales are never shown.")
    with st.expander("Table"):
        st.dataframe(sel.pivot_table(index="quarter", columns="type", values="median_price", observed=True),
                     width="stretch")


def valuation_tab():
    v = valuer()
    meta = v.meta
    st.markdown(f"Estimate the sale price of a home as at **{meta['valuation_label']}** from its postcode and "
                "basic characteristics. The model is LightGBM trained on sales from "
                f"{meta['trained_on_years'][0]} to {meta['trained_on_years'][-1]}.")
    c1, c2, c3, c4 = st.columns([2, 2, 2, 1])
    postcode = c1.text_input("Postcode", value="B15 1AA")
    ptype = c2.selectbox("Property type", ["D", "S", "T", "F"], index=1, format_func=TYPE_NAMES.get)
    tenure = c3.selectbox("Tenure", ["F", "L"], index=1 if ptype == "F" else 0,
                          format_func={"F": "Freehold", "L": "Leasehold"}.get)
    new_build = c4.checkbox("New build")

    location = v.lookup(postcode)
    if location is None:
        st.warning("That postcode was not found in England or Wales. Please check it and try again.")
        return
    result = v.value(location, ptype, tenure, new_build)

    m1, m2, m3 = st.columns(3)
    m1.metric("Estimated price", f"£{result['price']:,.0f}")
    m2.metric("Likely range (80%)", f"£{result['low']:,.0f} to £{result['high']:,.0f}")
    m3.metric("Area", f"{location['postcode_district']}, {location['lad_name']}")

    groups = result["groups"].rename(index={"Time within regime": "Sale date"})
    pct = (np.exp(groups) - 1) * 100
    fig = go.Figure(go.Bar(
        x=pct.values, y=pct.index, orientation="h",
        marker_color=[SERIES[0] if p >= 0 else SERIES[1] for p in pct.values],
        text=[f"{p:+.1f}%" for p in pct.values], textposition="outside",
        hovertemplate="%{y}: %{x:+.1f}%<extra></extra>"))
    fig.add_vline(x=0, line_color=GREY, line_width=1)
    fig.update_layout(title=f"Why this estimate: effect of each feature group, starting from a typical sale "
                            f"(£{result['base_price']:,.0f})", yaxis=dict(autorange="reversed"),
                      xaxis_title="Effect on price (%)")
    st.plotly_chart(style(fig, 320).update_layout(hovermode="closest"), width="stretch")

    with st.expander("Feature level SHAP values"):
        detail = result["features"].rename("shap").to_frame()
        detail["effect_pct"] = (np.exp(detail["shap"]) - 1) * 100
        st.dataframe(detail.reindex(detail["shap"].abs().sort_values(ascending=False).index).round(4), width="stretch")

    st.info(
        f"How far to trust this: when retrained each year, this model's typical error on unseen sales was "
        f"{meta['rolling_mdape']:.1%}, and only {meta['rolling_within_10']:.0%} of estimates were within 10% of the "
        f"real price ({meta['rolling_within_20']:.0%} within 20%). Price Paid Data has no floor area, rooms or "
        "condition, so two homes of the same type on the same street get the same estimate. "
        "This is a research tool, not a formal valuation.")


def drift_tab():
    st.subheader("Model error over time")
    by_year = load("by_year.csv")
    model = st.selectbox("Model", list(MODEL_NAMES), index=4, format_func=MODEL_NAMES.get)
    t = by_year[by_year["model"] == model].copy()
    t["design"] = t["design"].map({"temporal": "Static, trained 2015 to 2019", "rolling": "Rolling 5-year retrain"})
    fig = px.line(t, x="year", y=t["mdape"] * 100, color="design", markers=True,
                  color_discrete_sequence=SERIES, labels={"y": "MdAPE (%)", "year": "Test year", "design": ""})
    fig.update_traces(line_width=2, hovertemplate="%{y:.1f}%")
    st.plotly_chart(style(fig, 320), width="stretch")

    st.subheader("Population Stability Index against 2015 to 2019")
    mon = load("monitoring_quarterly.csv")
    mon["date"] = pd.PeriodIndex(mon["quarter"], freq="Q").to_timestamp()
    cols = {"log_price": "Sale price", "property_type": "Property type", "region_name": "Region",
            "new_build": "New build"}
    long = mon.melt(id_vars="date", value_vars=list(cols), var_name="feature", value_name="psi")
    long["feature"] = long["feature"].map(cols)
    fig = px.line(long, x="date", y="psi", color="feature", color_discrete_sequence=SERIES,
                  labels={"psi": "PSI", "date": "", "feature": ""})
    fig.add_hline(y=0.1, line_dash="dot", line_color=GREY, annotation_text="0.1", annotation_font_size=10)
    fig.add_hline(y=0.25, line_dash="dot", line_color=GREY, annotation_text="0.25", annotation_font_size=10)
    fig.update_traces(line_width=2, hovertemplate="%{y:.3f}")
    st.plotly_chart(shade_covid(style(fig, 340)), width="stretch")
    st.caption("Inputs barely drift, but the price distribution does. The jump in the new build flag at the end "
               "of 2025 reflects late registration of new build sales, not a real market change.")

    st.subheader("How the drivers of price changed (SHAP)")
    choice = st.radio("Effect", ["Property type", "Region", "Deprivation", "Tenure"], horizontal=True)
    if choice == "Tenure":
        t = load("shap_tenure_effect_seed1.csv")
        t["regime"] = t["regime"].map(REGIME_NAMES)
        fig = px.bar(t, x="regime", y="leasehold_vs_freehold_pct", color="regime", color_discrete_sequence=SERIES,
                     labels={"leasehold_vs_freehold_pct": "Leasehold vs freehold (%)", "regime": ""})
        fig.update_traces(hovertemplate="%{y:.1f}%")
        st.plotly_chart(style(fig, 320).update_layout(showlegend=False), width="stretch")
        st.caption("From one seed of each regime model.")
        return
    name, ref, unit = {"Property type": ("shap_type_effect.csv", "T", "vs terraced"),
                       "Region": ("shap_region_effect.csv", "North East", "vs North East"),
                       "Deprivation": ("shap_imd_effect.csv", 1, "vs most deprived decile")}[choice]
    t = load(name)
    t = t[t["level"].astype(str) != str(ref)].copy()
    t["regime_name"] = t["regime"].map(REGIME_NAMES)
    t["level_name"] = t["level"].map(TYPE_NAMES) if choice == "Property type" else t["level"].astype(str)
    t["err_plus"] = t["pct_max_seed"] - t["pct_vs_reference"]
    t["err_minus"] = t["pct_vs_reference"] - t["pct_min_seed"]
    fig = px.scatter(t, x="pct_vs_reference", y="level_name", color="regime_name", error_x="err_plus",
                     error_x_minus="err_minus", color_discrete_sequence=SERIES,
                     category_orders={"regime_name": list(REGIME_NAMES.values())},
                     labels={"pct_vs_reference": f"Effect on price {unit} (%)", "level_name": "", "regime_name": ""})
    fig.update_traces(marker_size=10, hovertemplate="%{x:.1f}%")
    st.plotly_chart(style(fig, 420).update_layout(hovermode="closest"), width="stretch")
    st.caption("One LightGBM model per regime, 3 seeds each. Error bars show the range across seeds.")


def map_tab():
    la = load("local_authorities.parquet").copy()
    options = {"median_2025": "Median price 2025 (£)", "growth_2019_2025": "Price growth 2019 to 2025 (%)",
               "mdape_spatial": "LightGBM error, spatial validation (%)",
               "mdape_random": "LightGBM error, random validation (%)"}
    measure = st.radio("Colour by", list(options), format_func=options.get, horizontal=True)
    la["value"] = la[measure] * (100 if measure != "median_2025" else 1)
    scale = ["#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b"]
    fig = px.scatter_map(la, lat="lat", lon="lon", color="value", size="sales_2025", size_max=22,
                         color_continuous_scale=scale, hover_name="lad_name",
                         range_color=la["value"].quantile([0.05, 0.95]).tolist(),
                         hover_data={"region_name": True, "value": ":,.1f", "lat": False, "lon": False,
                                     "sales_2025": ":,"},
                         labels={"value": options[measure], "region_name": "Region", "sales_2025": "Sales 2025"},
                         zoom=5.6, center={"lat": 52.7, "lon": -2.0}, map_style="carto-positron")
    fig.update_layout(height=640, margin=dict(l=0, r=0, t=0, b=0))
    st.plotly_chart(fig, width="stretch")
    st.caption("Each circle is a local authority, placed at the average location of its sales and sized by the "
               "number of sales in 2025. The colour scale runs from the 5th to the 95th percentile so London does "
               "not wash out the rest. Errors come from the 330,000 sale modelling sample.")
    with st.expander("Table"):
        st.dataframe(la.drop(columns=["value"]).sort_values("lad_name"), width="stretch")


def about_tab():
    st.markdown("""
I built this dashboard for my MSc project on house prices and market drift in England and Wales. It uses every
standard residential sale recorded by HM Land Registry from 2015 to 2025 (9.5 million after cleaning), linked to the
ONS Postcode Directory, the English and Welsh deprivation indices and Bank Rate.

**What it shows**

- **Price trends:** quarterly medians for any region, local authority or postcode district.
- **Valuation:** a LightGBM estimate with a SHAP explanation of what pushed it up or down.
- **Drift:** how a model trained before COVID lost accuracy, why input monitoring missed it, and how the drivers of
  price shifted between the pre-COVID, COVID and stamp duty holiday, and higher rate periods.
- **Map:** prices, growth and model error by local authority.

**Privacy**

House numbers, flat numbers and street names are removed when the data is loaded, and the dashboard only ever shows
aggregates. Medians are hidden for any quarter with fewer than five sales.

**Limitations**

Price Paid Data does not record floor area, rooms or condition, so estimates are only as specific as property type,
tenure, new build status and location allow. Recent new build sales are under-recorded because they take longer to
register.
""")
    st.caption(ATTRIBUTION)


st.title("House Prices and Market Drift in England and Wales")
tabs = st.tabs(["Price trends", "Valuation", "Model drift", "Map", "About and data"])
with tabs[0]:
    trends_tab()
with tabs[1]:
    valuation_tab()
with tabs[2]:
    drift_tab()
with tabs[3]:
    map_tab()
with tabs[4]:
    about_tab()
st.caption(ATTRIBUTION)
