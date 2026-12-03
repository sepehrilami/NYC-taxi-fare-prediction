"""Report figures and summary numbers for the Phase 2 report.

Refits the five Phase 2 models on both splits with the zone settings (results/ols_zone_grid.csv)
and post-processing rules selected on validation in phase2_analysis.ipynb, checks their test
RMSE against results/test_metrics_*.csv, and writes figures/fig_*.png and results/report_*.csv.
Run after the Phase 2 notebook; about 3 minutes.
"""
import numpy as np
import pandas as pd

from taxi import data, evaluate as E, features as F, models as M, plots, postprocess as P, splits
from taxi.config import POLICY_DATE, RESULTS_DIR

FINAL = {"OLS (generic)": (M.ols, "GENERIC"), "OLS (domain)": (M.ols, "DOMAIN"),
         "OLS (engineered)": (M.ols, "ENGINEERED"), "MLP (generic)": (M.mlp, "GENERIC"),
         "MLP (engineered)": (M.mlp, "ENGINEERED")}
SEGMENTS = {"Manhattan internal": "Within\nManhattan", "cross-river": "Cross-\nriver", "LGA": "LaGuardia",
            "outer boroughs only": "Outer\nboroughs"}


def rmse(y, p):
    return E.metrics(y, p)["RMSE"]


def zone_settings():
    grid = pd.read_csv(RESULTS_DIR / "ols_zone_grid.csv")
    best = {s: g.loc[g.val_RMSE.idxmin()] for s, g in grid.groupby("split")}
    return {s: dict(n_zones=int(b.n_zones), od_smoothing=int(b.od_smoothing), od_encoder=b.od_encoder)
            for s, b in best.items()}


def data_summary(raw, X):
    years = X.pickup_dt.dt.year.value_counts().sort_index()
    return pd.Series({
        "raw trips": len(raw), "raw columns": raw.shape[1], "cleaned trips": len(X),
        "first pickup": X.pickup_dt.min().date(), "last pickup": X.pickup_dt.max().date(),
        "trips per full year, min": years.loc[2009:2014].min(), "trips per full year, max": years.loc[2009:2014].max(),
        "share 1 passenger": (X.passenger_count == 1).mean(), "share 1-2 passengers": (X.passenger_count <= 2).mean(),
        "km median": X.km.median(), "km 90th pct": X.km.quantile(0.9), "share km < 5": (X.km < 5).mean(),
        "share km > 30": (X.km > 30).mean(), "fare median": X.fare_amount.median(),
        "fare 90th pct": X.fare_amount.quantile(0.9), "fare 99th pct": X.fare_amount.quantile(0.99),
        "share fare > 80": (X.fare_amount > 80).mean(), "fare skewness": X.fare_amount.skew(),
        "share airport trips": (X.airport != "none").mean(),
    })


def test_predictions(X, y, idx, pipe_kw):
    """Post-processed test predictions of every model, with rules chosen on validation."""
    (Xtr, ytr), (Xva, yva), (Xte, yte) = ((X.iloc[idx[p]], y.iloc[idx[p]]) for p in ("train", "val", "test"))
    out = {}
    for name, (make, fs) in FINAL.items():
        pipe = M.build_pipeline(make(), F.FEATURE_SETS[fs], **pipe_kw)
        pred = M.fit_predict(pipe, Xtr, ytr, {"val": Xva, "test": Xte})[0]
        rule = P.rule_set_scores(Xtr, ytr, Xva, yva, pred["val"], rmse).idxmin()
        out[name] = P.apply_rule_set(rule, Xtr, ytr, Xte, pred["test"])
    return Xte, yte, out


def main():
    plots.set_style()
    raw = data.load_raw()
    X = F.build_features(data.clean(raw, tariff_rule=True)[0])
    y = X.fare_amount
    summary = data_summary(raw, X)
    summary.to_csv(RESULTS_DIR / "report_data_summary.csv", header=["value"])
    print(summary.to_string())
    plots.data_distributions(X)

    pipe_kw = zone_settings()
    idx = {"random": splits.random_split(len(X)), "temporal": splits.temporal_split(X.pickup_dt)}
    overall, test = {}, {}
    for s in idx:
        Xte, yte, preds = test_predictions(X, y, idx[s], pipe_kw[s])
        saved = pd.read_csv(RESULTS_DIR / f"test_metrics_{s}.csv", index_col="model").RMSE
        overall[s] = pd.Series({m: rmse(yte, p) for m, p in preds.items()})
        assert np.allclose(overall[s], saved.loc[overall[s].index], atol=1e-6), (s, overall[s] - saved)
        pd.DataFrame({"fare": yte, **preds}, index=Xte.index).to_csv(RESULTS_DIR / f"report_test_predictions_{s}.csv")
        test[s] = Xte, yte, preds
    overall = pd.DataFrame(overall)

    Xte, yte, preds = test["random"]
    month = Xte.pickup_dt.dt.to_period("M").dt.to_timestamp()
    monthly = pd.DataFrame({m: p - yte.to_numpy() for m, p in preds.items()}, index=Xte.index).groupby(month).mean()
    post = monthly.index >= POLICY_DATE.to_period("M").to_timestamp()
    smooth = pd.concat([monthly[~post].rolling(3, center=True, min_periods=1).mean(),
                        monthly[post].rolling(3, center=True, min_periods=1).mean()])
    masks = E.segment_masks(Xte)
    y_np = yte.to_numpy()
    seg_rmse = pd.DataFrame({SEGMENTS[s]: {m: rmse(y_np[masks[s]], p[masks[s]]) for m, p in preds.items()}
                             for s in SEGMENTS}).T
    seg_gain = 100 * (1 - seg_rmse.div(seg_rmse["OLS (generic)"], axis=0))
    seg_n = {SEGMENTS[s]: int(masks[s].sum()) for s in SEGMENTS}
    seg_rmse.assign(n=pd.Series(seg_n)).to_csv(RESULTS_DIR / "report_segment_rmse.csv")
    print(overall.round(3).to_string(), seg_rmse.round(2).to_string(), seg_gain.round(1).to_string(), sep="\n\n")
    print("\n3-month bias range by model:\n", smooth.agg(["min", "max"]).round(2).to_string())
    plots.main_results(overall, smooth, seg_gain, seg_n)
    plots.report_residual_maps(Xte, yte, {m: preds[m] for m in ["OLS (generic)", "OLS (engineered)", "MLP (generic)"]})


if __name__ == "__main__":
    main()
