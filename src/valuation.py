import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from .explain import feature_group
from .model_data import TE_LEVELS, assemble, encode_with_tables
from .ppd import normalise_postcode


class Valuer:
    def __init__(self, data_dir: Path):
        self.meta = json.loads((data_dir / "valuation_meta.json").read_text())
        self.booster = lgb.Booster(model_file=str(data_dir / "valuation_lightgbm.txt"))
        te = pd.read_parquet(data_dir / "target_encoding.parquet")
        self.tables = {lv: te[te["level"] == lv].set_index("key")["value"] for lv in TE_LEVELS}
        pc = pd.read_parquet(data_dir / "postcodes.parquet")
        self.postcodes = pc.set_index("postcode")

    def lookup(self, postcode):
        key = normalise_postcode(pd.Series([postcode], dtype="string")).iloc[0]
        if pd.isna(key) or key not in self.postcodes.index:
            return None
        return self.postcodes.loc[key]

    def features(self, location, property_type, tenure, new_build):
        row = pd.DataFrame([{
            "lat": float(location["lat"]), "lon": float(location["lon"]),
            "months_since_start": self.meta["valuation_months_since_start"],
            "month": self.meta["valuation_month"], "imd_decile": float(location["imd_decile"]),
            "new_build": float(bool(new_build)), "property_type": property_type, "tenure": tenure,
            "region_code": str(location["region_code"]), "lad_code": str(location["lad_code"]),
            "postcode_district": str(location["postcode_district"]),
            "postcode_sector": str(location["postcode_sector"]),
        }])
        te = encode_with_tables(row, self.tables, self.meta["prior"])
        X = assemble(row, te, self.meta["regions"])
        return X[self.meta["feature_columns"]]

    def value(self, location, property_type, tenure, new_build):
        X = self.features(location, property_type, tenure, new_build)
        contrib = self.booster.predict(X, pred_contrib=True)[0]
        shap = pd.Series(contrib[:-1], index=X.columns)
        base = float(contrib[-1])
        log_pred = base + float(shap.sum())
        groups = shap.groupby(feature_group).sum().sort_values(key=np.abs, ascending=False)
        return {
            "price": float(np.exp(log_pred)),
            "low": float(np.exp(log_pred - self.meta["residual_q90"])),
            "high": float(np.exp(log_pred - self.meta["residual_q10"])),
            "base_price": float(np.exp(base)),
            "log_prediction": log_pred,
            "base": base,
            "groups": groups,
            "features": shap,
        }
