import zipfile

import numpy as np
import pandas as pd

from . import config

ONSPD_FIELDS = {
    "pcds": "postcode",
    "ctry26cd": "country_code",
    "rgn26cd": "region_code",
    "lad26cd": "lad_code",
    "lsoa11cd": "lsoa11",
    "lat": "lat",
    "long": "lon",
    "imd20ind": "imd_rank_onspd",
}


def build_postcodes(zip_path):
    keep = []
    with zipfile.ZipFile(zip_path) as z:
        with z.open(config.ONSPD_MEMBER) as f:
            reader = pd.read_csv(
                f, usecols=list(ONSPD_FIELDS), chunksize=500_000,
                dtype={c: "string" for c in ONSPD_FIELDS if c not in ("lat", "long", "imd20ind")},
            )
            for chunk in reader:
                keep.append(chunk[chunk["ctry26cd"].isin([config.ENGLAND, config.WALES])])
        regions = _lookup(z, config.ONSPD_REGION_NAMES)
        lads = _lookup(z, config.ONSPD_LAD_NAMES)

    pc = pd.concat(keep, ignore_index=True).rename(columns=ONSPD_FIELDS)
    # ONSPD marks postcodes without a grid reference with 99.999999 / 0
    no_grid = pc["lat"].ge(99) | pc["lat"].isna()
    pc.loc[no_grid, ["lat", "lon"]] = np.nan
    pc["imd_rank_onspd"] = pd.to_numeric(pc["imd_rank_onspd"], errors="coerce").astype("Int64")

    pc["nation"] = np.where(pc["country_code"] == config.ENGLAND, "England", "Wales")
    pc["region_name"] = pc["region_code"].map(regions)
    pc.loc[pc["nation"] == "Wales", "region_name"] = "Wales"
    pc["lad_name"] = pc["lad_code"].map(lads)
    return pc


def _lookup(z, member):
    d = pd.read_csv(z.open(member), encoding="utf-8-sig", dtype="string")
    return pd.Series(d.iloc[:, 1].values, index=d.iloc[:, 0].values)


def load_deprivation(imd_path, wimd_path):
    en = pd.read_excel(imd_path, sheet_name="IMD2019")
    en = pd.DataFrame({
        "lsoa11": en["LSOA code (2011)"],
        "imd_rank": en["Index of Multiple Deprivation (IMD) Rank"],
        "imd_decile": en["Index of Multiple Deprivation (IMD) Decile"],
        "nation": "England",
    })
    wa = pd.read_excel(wimd_path, engine="odf", sheet_name="Deciles_quintiles_quartiles", header=3)
    wa.columns = wa.columns.str.strip()
    wa = pd.DataFrame({
        "lsoa11": wa["LSOA code"],
        "imd_rank": wa["WIMD 2019 overall rank"],
        "imd_decile": wa["WIMD 2019 overall decile"],
        "nation": "Wales",
    })
    dep = pd.concat([en, wa], ignore_index=True)
    dep["lsoa11"] = dep["lsoa11"].astype("string")
    dep[["imd_rank", "imd_decile"]] = dep[["imd_rank", "imd_decile"]].astype("Int64")
    return dep


def build_geography(postcodes, deprivation):
    geo = postcodes.merge(
        deprivation[["lsoa11", "imd_rank", "imd_decile"]], on="lsoa11", how="left", validate="many_to_one"
    )
    both = geo.dropna(subset=["imd_rank", "imd_rank_onspd"]).drop_duplicates("lsoa11")
    stats = {
        "postcodes_england_wales": int(len(geo)),
        "postcodes_without_coordinates": int(geo["lat"].isna().sum()),
        "postcodes_without_deprivation": int(geo["imd_decile"].isna().sum()),
        "lads_without_name": int(geo.loc[geo["lad_name"].isna(), "lad_code"].nunique()),
        "lsoas_compared_with_onspd_rank": int(len(both)),
        "lsoa_rank_agreement_with_onspd": float((both["imd_rank"] == both["imd_rank_onspd"]).mean()),
    }
    return geo.drop(columns=["imd_rank_onspd"]), stats


def attach_geography(sales, geo):
    out = sales.merge(geo, on="postcode", how="left", validate="many_to_one")
    has_postcode = out["postcode"].notna()
    matched = out["lat"].notna() & out["lad_code"].notna()
    stats = {
        "missing_postcode": int((~has_postcode).sum()),
        "postcode_not_in_onspd_or_no_coordinates": int((has_postcode & ~matched).sum()),
        "matched": int(matched.sum()),
    }
    return out[matched].reset_index(drop=True), stats
