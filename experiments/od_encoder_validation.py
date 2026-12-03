"""Validation-only comparison of the ratio and tariff-residual OD encoders. Test sets are never touched."""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from taxi import data, evaluate as E, features as F, models as M, splits

OUT = Path(sys.argv[1])
rmse = lambda y, p: float(np.sqrt(np.mean((np.asarray(y) - p) ** 2)))
log = lambda *a: print(*a, flush=True)

X = F.build_features(data.clean(data.load_raw(), tariff_rule=True)[0])
y = X.fare_amount
parts = {}
for name, sp in [("random", splits.random_split(len(X))), ("temporal", splits.temporal_split(X.pickup_dt))]:
    parts[name] = {p: (X.iloc[sp[p]], y.iloc[sp[p]]) for p in ("train", "val")}
ENG, DOM = F.FEATURE_SETS["ENGINEERED"], F.FEATURE_SETS["DOMAIN"]


def fit_val(split, enc, k, m, make=M.ols, spec=ENG):
    (Xtr, ytr), (Xva, _) = parts[split]["train"], parts[split]["val"]
    pipe = M.build_pipeline(make(), spec, n_zones=k, od_smoothing=m, od_encoder=enc)
    preds, sec = M.fit_predict(pipe, Xtr, ytr, {"val": Xva})
    return preds["val"], pipe, sec


# 1. Zone grid on random-split validation
yva = parts["random"]["val"][1]
rows = []
for enc in ["ratio", "residual"]:
    for k in [15, 30, 60, 100, 150, 250]:
        for m in [2, 10, 50, 200]:
            pred, _, sec = fit_val("random", enc, k, m)
            rows.append(dict(encoder=enc, n_zones=k, smoothing=m, val_RMSE=rmse(yva, pred), fit_s=sec))
            log(rows[-1])
grid = pd.DataFrame(rows)
grid.to_csv(OUT / "grid_random_val.csv", index=False)
best = {e: g.loc[g.val_RMSE.idxmin()] for e, g in grid.groupby("encoder")}
best_m_at = {(e, k): int(g.loc[g.val_RMSE.idxmin(), "smoothing"]) for (e, k), g in grid.groupby(["encoder", "n_zones"])}
log({e: (int(b.n_zones), int(b.smoothing), round(b.val_RMSE, 4)) for e, b in best.items()})

# 2. Mechanism: validation RMSE by trip length relative to its cell mean, and by training trips in the cell
Xtr, ytr = parts["random"]["train"]
Xva, yva = parts["random"]["val"]
mech = []
for k in [30, 100]:
    preds = {}
    for enc in ["ratio", "residual"]:
        preds[enc], pipe, _ = fit_val("random", enc, k, best_m_at[(enc, k)])
    zones = pipe.named_steps["zones"]
    Ztr, Zva = zones.transform(Xtr), zones.transform(Xva)
    dbar = Ztr.groupby("od_pair").km.mean()
    n_o = Ztr.groupby("od_pair").size()
    rel = (Zva.km / Zva.od_pair.map(dbar)).to_numpy()
    cnt = Zva.od_pair.map(n_o).fillna(0).to_numpy()
    rel_bin = pd.cut(rel, [0, 0.5, 0.75, 0.9, 1.1, 1.33, 2, np.inf]).astype(str)
    rel_bin = np.where(np.isnan(rel), "unseen pair", rel_bin)
    cnt_bin = pd.cut(cnt, [-1, 0, 9, 49, 199, np.inf], labels=["0", "1-9", "10-49", "50-199", "200+"]).astype(str)
    for kind, b in [("km / cell mean km", rel_bin), ("training trips in pair", cnt_bin)]:
        for lab in pd.unique(b):
            msk = b == lab
            mech.append(dict(n_zones=k, kind=kind, bin=lab, n=int(msk.sum()),
                             ratio_RMSE=rmse(yva[msk], preds["ratio"][msk]),
                             residual_RMSE=rmse(yva[msk], preds["residual"][msk]),
                             ratio_bias=float(np.mean(preds["ratio"][msk] - yva[msk])),
                             residual_bias=float(np.mean(preds["residual"][msk] - yva[msk]))))
    log("mechanism done", k)
pd.DataFrame(mech).to_csv(OUT / "mechanism_random_val.csv", index=False)

# 3. Validation segments: domain OLS, ratio as reported (k=100, m=10), residual at its best
seg_preds = {"OLS (domain)": fit_val("random", "ratio", 30, 50, spec=DOM)[0],
             "OLS eng, ratio k=100 m=10": fit_val("random", "ratio", 100, 10)[0],
             f"OLS eng, residual k={int(best['residual'].n_zones)} m={int(best['residual'].smoothing)}":
                 fit_val("random", "residual", int(best["residual"].n_zones), int(best["residual"].smoothing))[0]}
seg = []
for lab, msk in E.segment_masks(Xva).items():
    seg.append(dict(segment=lab, n=int(msk.sum()), **{name: rmse(yva[msk], p[msk]) for name, p in seg_preds.items()}))
pd.DataFrame(seg).to_csv(OUT / "segments_random_val.csv", index=False)
log("segments done")

# 4. Temporal validation: k sweep at each encoder's best random-split smoothing
yva_t = parts["temporal"]["val"][1]
trows = [dict(encoder="domain OLS", n_zones=np.nan, smoothing=np.nan,
              val_RMSE=rmse(yva_t, fit_val("temporal", "ratio", 30, 50, spec=DOM)[0]))]
for enc in ["ratio", "residual"]:
    m = int(best[enc].smoothing)
    for k in [15, 30, 60, 100, 150, 250]:
        trows.append(dict(encoder=enc, n_zones=k, smoothing=m, val_RMSE=rmse(yva_t, fit_val("temporal", enc, k, m)[0])))
        log(trows[-1])
pd.DataFrame(trows).to_csv(OUT / "grid_temporal_val.csv", index=False)

# 5. Engineered MLP on validation, both splits
mrows = []
for split in ["random", "temporal"]:
    yv = parts[split]["val"][1]
    for enc, k, m in [("ratio", 100, 10), ("residual", int(best["residual"].n_zones), int(best["residual"].smoothing))]:
        pred, _, sec = fit_val(split, enc, k, m, make=M.mlp)
        mrows.append(dict(split=split, encoder=enc, n_zones=k, smoothing=m, val_RMSE=rmse(yv, pred),
                          val_bias=float(np.mean(pred - yv)), fit_s=sec))
        log(mrows[-1])
pd.DataFrame(mrows).to_csv(OUT / "mlp_val.csv", index=False)
log("all done")
