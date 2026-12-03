"""Metrics, segment-level error tables and paired bootstrap comparisons."""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .config import POLICY_DATE, SEED
from .features import HOUR_LABELS


def metrics(y, p):
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    return dict(RMSE=mean_squared_error(y, p) ** 0.5, MAE=mean_absolute_error(y, p),
                R2=r2_score(y, p), bias=float(np.mean(p - y)))


def metrics_table(y, preds, extra=None):
    """One row per model; `extra` maps model -> dict of additional columns (e.g. fit time)."""
    rows = []
    for name, p in preds.items():
        rows.append({"model": name, **metrics(y, p), **((extra or {}).get(name, {}))})
    return pd.DataFrame(rows).set_index("model")


DIST_BINS = [0, 2, 5, 10, 20, np.inf]
DIST_LABELS = ["< 2 km", "2-5 km", "5-10 km", "10-20 km", "> 20 km"]


def segment_masks(X):
    """Named boolean masks over evaluation rows: airports, borough geometry, period, hour, distance."""
    n = len(X)
    pu_m, do_m = X.pu_manhattan.to_numpy() > 0, X.do_manhattan.to_numpy() > 0
    airport = X.airport.to_numpy()
    masks = {"all": np.ones(n, bool)}
    for a in ["JFK", "LGA", "EWR"]:
        masks[a] = airport == a
    masks["JFK-Manhattan"] = X.jfk_manhattan.to_numpy() > 0
    masks["non-airport"] = airport == "none"
    masks["Manhattan internal"] = (pu_m & do_m) & (airport == "none")
    masks["cross-river"] = (pu_m ^ do_m) & (airport == "none")
    masks["outer boroughs only"] = (~pu_m & ~do_m) & (airport == "none")
    period = X.pickup_dt.to_numpy() >= np.datetime64(POLICY_DATE)
    masks["pre Sep-2012"], masks["post Sep-2012"] = ~period, period
    hb = X.hour_bin.to_numpy()
    for lab in HOUR_LABELS:
        masks[lab] = hb == lab
    db = pd.cut(X.km, DIST_BINS, labels=DIST_LABELS).astype(str).to_numpy()
    for lab in DIST_LABELS:
        masks[lab] = db == lab
    return masks


def segment_table(X, y, preds, stats=("RMSE", "MAE", "bias")):
    y = np.asarray(y, dtype=float)
    rows = []
    for seg, m in segment_masks(X).items():
        if m.sum() == 0:
            continue
        r = {"segment": seg, "n": int(m.sum()), "mean_fare": y[m].mean()}
        for name, p in preds.items():
            mt = metrics(y[m], np.asarray(p)[m])
            for s in stats:
                r[(name, s)] = mt[s]
        rows.append(r)
    out = pd.DataFrame(rows).set_index("segment")
    return out


def paired_bootstrap_rmse(y, p_a, p_b, n_boot=1000, seed=SEED):
    """RMSE(a) - RMSE(b) on the same rows, with a percentile 95% CI over resampled trips."""
    y, p_a, p_b = (np.asarray(v, dtype=float) for v in (y, p_a, p_b))
    ea, eb = (p_a - y) ** 2, (p_b - y) ** 2
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        i = rng.integers(0, n, n)
        diffs[b] = np.sqrt(ea[i].mean()) - np.sqrt(eb[i].mean())
    point = np.sqrt(ea.mean()) - np.sqrt(eb.mean())
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return dict(diff=point, ci_low=lo, ci_high=hi)
