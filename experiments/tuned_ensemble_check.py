"""Ten-network seed ensemble of the Phase 3 tuned MLP, scored on validation and test.

In phase3_mlp.ipynb the temporal split's ensemble was built from the improved (L-BFGS) networks,
so its test gain over the tuned single network mixes two effects: averaging and the new
configuration. This script averages the tuned configuration itself, with the same seeds (42-51),
data, preprocessing and rule selection, and compares the result with the notebook's numbers.
Usage: python experiments/tuned_ensemble_check.py OUT_DIR   (about 10-15 minutes, 4 parallel fits)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd

from taxi import data, evaluate as E, features as F, models as M, postprocess as P, splits, tuning as T
from taxi.config import RESULTS_DIR

OUT = Path(sys.argv[1])
SEEDS = tuple(range(42, 52))
rmse = lambda y, p: E.metrics(y, p)["RMSE"]
log = lambda *a: print(*a, flush=True)

X = F.build_features(data.clean(data.load_raw(), tariff_rule=True)[0])
y = X.fare_amount
SPLITS = {"random": splits.random_split(len(X)), "temporal": splits.temporal_split(X.pickup_dt)}
zone_grid = pd.read_csv(RESULTS_DIR / "ols_zone_grid.csv")
reruns = pd.read_csv(RESULTS_DIR / "mlp_reruns.csv")
OUT.mkdir(parents=True, exist_ok=True)

summary, curves, boot = [], [], {}
for s, idx in SPLITS.items():
    (Xtr, ytr), (Xva, yva), (Xte, yte) = ((X.iloc[idx[p]], y.iloc[idx[p]]) for p in ("train", "val", "test"))
    z = zone_grid[zone_grid.split == s].pipe(lambda g: g.loc[g.val_RMSE.idxmin()])
    prep = M.build_pipeline(M.mlp(), F.FEATURE_SETS["ENGINEERED"], n_zones=int(z.n_zones),
                            od_smoothing=int(z.od_smoothing), od_encoder=z.od_encoder)[:-1]
    d = dict(Z_train=prep.fit_transform(Xtr, ytr), y_train=ytr.to_numpy(), Z_val=prep.transform(Xva),
             y_val=yva.to_numpy(), off_train=0.0, off_val=0.0)
    g = reruns[reruns.split == s]
    config = g.groupby("config").val_RMSE.mean().idxmin()
    c = g[g.config == config].iloc[0]
    tuned = dict(data="std", hidden=(int(c.width),) * int(c.depth), alpha=float(c.alpha), lr=float(c.lr),
                 batch_size=int(c.batch_size))
    log(f"{s}: fitting {len(SEEDS)} networks, config {config} {tuned['hidden']}")
    tab, val_preds, nets = T.run_variants({"tuned": tuned}, {"std": d}, SEEDS, n_jobs=4)
    saved = g[g.config == config].set_index("seed").val_RMSE
    assert np.allclose(tab.set_index("seed").curve_min.loc[saved.index], saved, rtol=0, atol=1e-6), s

    Z_test = prep.transform(Xte)
    pv = [val_preds["tuned", x] for x in SEEDS]
    pt = [T.predict(nets["tuned", x], Z_test) for x in SEEDS]
    for b in range(1, len(SEEDS) + 1):
        curves.append(dict(split=s, B=b, val_RMSE=rmse(yva, np.mean(pv[:b], axis=0))))

    def finish(p_val, p_test):
        scores = P.rule_set_scores(Xtr, ytr, Xva, yva, p_val, rmse)
        rule = scores.idxmin()
        return P.apply_rule_set(rule, Xtr, ytr, Xte, p_test), rule, scores[rule]

    single = [finish(v, t) for v, t in zip(pv, pt)]
    ens_test, ens_rule, ens_val = finish(np.mean(pv, axis=0), np.mean(pt, axis=0))
    nb = pd.read_csv(RESULTS_DIR / f"phase3_mlp_test_{s}.csv", index_col=0)
    for i, x in enumerate(SEEDS[:3]):
        assert np.isclose(rmse(yte, single[i][0]), nb.loc[f"MLP (Phase 3 tuned), seed {x}", "RMSE"], atol=1e-6), (s, x)
    single_test = np.array([rmse(yte, p) for p, _, _ in single])
    summary += [
        dict(split=s, model="Phase 3 tuned, one network (mean of 10 seeds)", val_RMSE=np.mean([v for _, _, v in single]),
             test_RMSE=single_test.mean(), test_RMSE_sd=single_test.std(ddof=1), rules="per seed"),
        dict(split=s, model="Phase 3 tuned, seed ensemble of 10", val_RMSE=ens_val, test_RMSE=rmse(yte, ens_test),
             test_RMSE_sd=np.nan, rules=ens_rule),
    ]
    for name in ["MLP (improved), seed ensemble of 10", "MLP (improved), bagged, 10"]:
        r = nb.loc[name]
        summary.append(dict(split=s, model=f"{name} (phase3_mlp.ipynb)", val_RMSE=r.val_RMSE,
                            test_RMSE=r.RMSE, test_RMSE_sd=np.nan, rules=r.rules))
    boot[s] = E.paired_bootstrap_rmse(yte, ens_test, single[0][0])
    log(f"{s}: done")

summary = pd.DataFrame(summary).set_index(["split", "model"])
boot = pd.DataFrame(boot).T.rename_axis("split")
summary.to_csv(OUT / "summary.csv")
pd.DataFrame(curves).to_csv(OUT / "val_curve.csv", index=False)
boot.to_csv(OUT / "bootstrap_ensemble_vs_seed42.csv")
pd.set_option("display.width", 200)
print(summary.round(3).to_string())
print("\ntuned ensemble minus tuned seed 42, test RMSE, 95% paired-bootstrap CI")
print(boot.round(3).to_string())
