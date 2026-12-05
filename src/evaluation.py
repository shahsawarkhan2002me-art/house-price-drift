import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def metrics(y_log, pred_log):
    y_log, pred_log = np.asarray(y_log, float), np.asarray(pred_log, float)
    price, pred = np.exp(y_log), np.exp(pred_log)
    ape = np.abs(pred - price) / price
    ss_res = np.sum((y_log - pred_log) ** 2)
    ss_tot = np.sum((y_log - y_log.mean()) ** 2)
    return {
        "n": len(y_log),
        "mae": float(np.mean(np.abs(pred - price))),
        "rmse": float(np.sqrt(np.mean((pred - price) ** 2))),
        "mape": float(np.mean(ape)),
        "mdape": float(np.median(ape)),
        "within_10": float(np.mean(ape <= 0.10)),
        "within_20": float(np.mean(ape <= 0.20)),
        "r2_log": float(1 - ss_res / ss_tot),
    }


def summarise(pred, by):
    rows = []
    for keys, g in pred.groupby(by, observed=True, sort=True):
        keys = keys if isinstance(keys, tuple) else (keys,)
        rows.append({**dict(zip(by, keys)), **metrics(g["y"], g["pred"])})
    return pd.DataFrame(rows)


def paired_test(errors_a, errors_b):
    a, b = np.asarray(errors_a, float), np.asarray(errors_b, float)
    stat = wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
    diff = a - b
    return {"n": len(a), "median_difference": float(np.median(diff)),
            "share_a_better": float(np.mean(diff < 0)), "statistic": float(stat.statistic),
            "p_value": float(stat.pvalue)}
