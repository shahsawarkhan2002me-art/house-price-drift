import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

MODELS = ["area_median", "hedonic", "random_forest", "xgboost", "lightgbm"]

DEFAULT_PARAMS = {
    "random_forest": {"n_estimators": 100, "min_samples_leaf": 20, "max_features": 0.5, "max_samples": 0.3},
    "xgboost": {"n_estimators": 600, "max_depth": 8, "learning_rate": 0.05, "subsample": 0.8,
                "colsample_bytree": 0.8, "min_child_weight": 10},
    "lightgbm": {"n_estimators": 600, "num_leaves": 63, "learning_rate": 0.05, "subsample": 0.8,
                 "subsample_freq": 1, "colsample_bytree": 0.8, "min_child_samples": 50},
}


class AreaMedianBaseline:
    levels = [["postcode_district", "property_type"], ["lad_code", "property_type"],
              ["region_code", "property_type"], ["property_type"]]

    def fit(self, frame, y):
        data = frame.assign(_y=y.values)
        self.tables = [data.groupby(cols)["_y"].median() for cols in self.levels]
        self.overall = float(y.median())
        return self

    def predict(self, frame):
        pred = pd.Series(np.nan, index=frame.index)
        for cols, table in zip(self.levels, self.tables):
            keys = pd.MultiIndex.from_frame(frame[cols]) if len(cols) > 1 else frame[cols[0]]
            pred = pred.fillna(pd.Series(table.reindex(keys).values, index=frame.index))
        return pred.fillna(self.overall).values


def make_model(name, params=None, seed=0):
    p = {**DEFAULT_PARAMS.get(name, {}), **(params or {})}
    if name == "hedonic":
        return LinearRegression()
    if name == "random_forest":
        return RandomForestRegressor(**p, n_jobs=-1, random_state=seed)
    if name == "xgboost":
        return xgb.XGBRegressor(**p, tree_method="hist", n_jobs=4, random_state=seed)
    if name == "lightgbm":
        return lgb.LGBMRegressor(**p, n_jobs=4, random_state=seed, verbose=-1)
    raise ValueError(name)


def fit_predict(name, train, test, X_train, X_test, params=None, seed=0):
    y = train["log_price"]
    if name == "area_median":
        return AreaMedianBaseline().fit(train, y).predict(test)
    if name == "hedonic":
        X_train, X_test = hedonic_design(X_train), hedonic_design(X_test)
    model = make_model(name, params, seed)
    model.fit(X_train, y.values)
    return model.predict(X_test)


def hedonic_design(X):
    # one reference level per dummy group keeps the design matrix full rank, and
    # float64 avoids the unstable least squares solution seen with float32 inputs
    reference = [c for c in X.columns if c in ("property_type_D", "tenure_F")]
    regions = sorted(c for c in X.columns if c.startswith("region_code_"))
    return X.drop(columns=reference + regions[:1]).astype("float64")
