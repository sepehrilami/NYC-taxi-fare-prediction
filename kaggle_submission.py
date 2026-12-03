"""Late submissions to the Kaggle competition New York City Taxi Fare Prediction.

Refits three random-split models exactly as evaluated in the notebooks:
  ols_proposal : the proposal's linear model (generic features);
  linear       : the selected linear baseline (engineered features, ridge penalty on the zones);
  mlp          : ten MLPs with the Phase 3 tuned settings (seeds 42-51), predictions averaged.
                 On the random split's validation set this ensemble scores $2.751, against
                 $2.754 for the ensemble of the later "improved" settings, at a tenth of the cost.
Each model trains on the random split's training trips; early stopping and the tariff rules are
chosen on its validation trips, and the script checks that each model reproduces its saved test
RMSE before it predicts the competition's test trips.

Test trips that the cleaning rules would drop still need a fare:
  * straight-line distance under 0.1 km: the mean fare of such trips in the raw data, by fare
    period (with no usable distance, the constant that minimizes squared error);
  * an endpoint outside the NYC box, distance up to FAR_KM: the straight-line tariff
    a_t + b_t * km fitted on the training trips (postprocess.TariffBaseline);
  * an endpoint outside the box, distance over FAR_KM: the mean fare of such raw trips. These
    distances come mostly from placeholder coordinates: the raw data has 80 trips touching one
    point (41.366 N, 73.137 W), and those "95-100 km" trips to Manhattan paid $4.50-$60.

Reads kaggle/test.csv (competition data, not part of this repository) and writes
kaggle/submission_{ols_proposal,linear,mlp}.csv. About 5 minutes with 4 parallel fits.
"""
import numpy as np
import pandas as pd

from taxi import data, evaluate as E, features as F, models as M, postprocess as P, splits, tuning as T
from taxi.config import RESULTS_DIR, ROOT
from taxi.geo import haversine_km

KAGGLE = ROOT / "kaggle"
SEEDS = tuple(range(42, 52))
ENG = F.FEATURE_SETS["ENGINEERED"]
FAR_KM = 60


def rmse(y, p):
    return E.metrics(y, p)["RMSE"]


def best_random(table):
    g = pd.read_csv(RESULTS_DIR / table)
    g = g[g.split == "random"]
    return g.loc[g.val_RMSE.idxmin()]


def expected_test_rmse():
    phase2 = pd.read_csv(RESULTS_DIR / "test_metrics_random.csv", index_col="model").RMSE
    phase3 = pd.read_csv(RESULTS_DIR / "phase3_test_random.csv", index_col=0).RMSE
    ens = pd.read_csv(ROOT / "experiments" / "tuned_ensemble_results" / "summary.csv", index_col=[0, 1]).test_RMSE
    return {"ols_proposal": phase2["OLS (generic)"], "linear": phase3["OLS (engineered, ridge zones)"],
            "mlp": ens["random", "Phase 3 tuned, seed ensemble of 10"]}


def tuned_mlp():
    """The Phase 3 tuned configuration of the random split (best mean of the 5-seed reruns)."""
    g = pd.read_csv(RESULTS_DIR / "mlp_reruns.csv")
    g = g[g.split == "random"]
    config = g.groupby("config").val_RMSE.mean().idxmin()
    saved = g[g.config == config].set_index("seed").val_RMSE
    c = g[g.config == config].iloc[0]
    variant = dict(data="std", hidden=(int(c.width),) * int(c.depth), alpha=float(c.alpha), lr=float(c.lr),
                   batch_size=int(c.batch_size))
    return variant, saved


def in_box(df):
    return (data._in_bbox(df.pickup_longitude, df.pickup_latitude)
            & data._in_bbox(df.dropoff_longitude, df.dropoff_latitude)).to_numpy()


def fallback_fares(raw, X_train, y_train, test, tiny, outside):
    """Fares for the test trips the models cannot price (NaN elsewhere), and the constants used."""
    raw_km = haversine_km(raw.pickup_longitude, raw.pickup_latitude, raw.dropoff_longitude, raw.dropoff_latitude)
    valid = raw.fare_amount.between(2.5, 250).to_numpy()
    raw_post = data.is_post_policy(raw.pickup_dt)
    raw_far = ~in_box(raw) & (raw[data.COORDS] != 0).all(axis=1).to_numpy() & (raw_km > FAR_KM).to_numpy()
    tiny_level = {p: float(raw.fare_amount[(raw_km < 0.1).to_numpy() & valid & (raw_post == p)].mean())
                  for p in (False, True)}
    far_level = float(raw.fare_amount[raw_far & valid].mean())
    far = outside & (test.km.to_numpy() > FAR_KM)
    near = outside & ~far
    out = np.full(len(test), np.nan)
    post = test.post_policy.to_numpy().astype(bool)
    out[tiny] = np.where(post[tiny], tiny_level[True], tiny_level[False])
    out[near] = P.TariffBaseline().fit(X_train, y_train).predict(test[near])
    out[far] = far_level
    return out, dict(tiny=tiny_level, far=far_level, n_near=int(near.sum()), n_far=int(far.sum()))


def main():
    raw = data.load_raw()
    X = F.build_features(data.clean(raw, tariff_rule=True)[0])
    y = X.fare_amount
    idx = splits.random_split(len(X))
    (Xtr, ytr), (Xva, yva), (Xte, yte) = ((X.iloc[idx[p]], y.iloc[idx[p]]) for p in ("train", "val", "test"))

    test = data.load_raw(KAGGLE / "test.csv")
    sample = pd.read_csv(KAGGLE / "sample_submission.csv")
    assert (test.key.to_numpy() == sample.key.to_numpy()).all()
    test["km"] = haversine_km(test.pickup_longitude, test.pickup_latitude, test.dropoff_longitude,
                              test.dropoff_latitude)
    tiny = test.km.to_numpy() < 0.1
    outside = ~in_box(test) & ~tiny
    modeled = ~tiny & ~outside
    with np.errstate(divide="ignore", invalid="ignore"):
        Xk = F.build_features(test)
    evals = {"val": Xva, "test": Xte, "kaggle": Xk[modeled]}

    zone = best_random("ols_zone_grid.csv")
    ridge = best_random("ridge_zone_grid.csv")
    zone_kw = dict(n_zones=int(zone.n_zones), od_smoothing=int(zone.od_smoothing), od_encoder=zone.od_encoder)
    preds = {
        "ols_proposal": M.fit_predict(M.build_pipeline(M.ols(), F.FEATURE_SETS["GENERIC"]), Xtr, ytr, evals)[0],
        "linear": M.fit_predict(M.build_pipeline(M.zone_ridge(float(ridge.alpha)), ENG,
                                                 **dict(zone_kw, n_zones=int(ridge.n_zones))), Xtr, ytr, evals)[0],
    }

    variant, saved = tuned_mlp()
    prep = M.build_pipeline(M.mlp(), ENG, **zone_kw)[:-1]
    d = dict(Z_train=prep.fit_transform(Xtr, ytr), y_train=ytr.to_numpy(), Z_val=prep.transform(Xva),
             y_val=yva.to_numpy(), off_train=0.0, off_val=0.0)
    print(f"fitting {len(SEEDS)} networks {variant['hidden']}", flush=True)
    tab, _, nets = T.run_variants({"tuned": variant}, {"std": d}, SEEDS, n_jobs=4)
    curve_min = tab.set_index("seed").curve_min
    assert np.allclose(curve_min.loc[saved.index], saved, rtol=0, atol=1e-6)
    Z = {k: (d["Z_val"] if k == "val" else prep.transform(v)) for k, v in evals.items()}
    preds["mlp"] = {k: np.mean([T.predict(nets["tuned", s], z) for s in SEEDS], axis=0) for k, z in Z.items()}

    fallback, level = fallback_fares(raw, Xtr, ytr, Xk, tiny, outside)
    expected = expected_test_rmse()
    summary = {}
    for name, p in preds.items():
        scores = P.rule_set_scores(Xtr, ytr, Xva, yva, p["val"], rmse)
        rule = scores.idxmin()
        test_rmse = rmse(yte, P.apply_rule_set(rule, Xtr, ytr, Xte, p["test"]))
        assert np.isclose(test_rmse, expected[name], rtol=0, atol=1e-6), (name, test_rmse, expected[name])
        fare = fallback.copy()
        fare[modeled] = P.apply_rule_set(rule, Xtr, ytr, Xk[modeled], p["kaggle"])
        assert np.isfinite(fare).all() and len(fare) == len(sample)
        pd.DataFrame({"key": test.key, "fare_amount": fare.round(4)}).to_csv(KAGGLE / f"submission_{name}.csv",
                                                                             index=False)
        summary[name] = dict(rules=rule, val_RMSE=scores[rule], our_test_RMSE=test_rmse, mean_fare=fare.mean(),
                             min_fare=fare.min(), max_fare=fare.max())

    print(f"\n{modeled.sum():,} test trips priced by the models; {tiny.sum()} under 0.1 km get the raw-data mean "
          f"(${level['tiny'][False]:.2f} before / ${level['tiny'][True]:.2f} after Sep 2012); outside the NYC box, "
          f"{level['n_near']} get the straight-line tariff and {level['n_far']} (over {FAR_KM} km) get "
          f"${level['far']:.2f}")
    print(pd.DataFrame(summary).T.round(3).to_string())


if __name__ == "__main__":
    main()
