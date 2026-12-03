"""MLP tuning on the explicit validation set: epoch-wise early stopping, random search, staged variants."""
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline

from .config import SEED

SEARCH_SPACE = dict(features=("GENERIC", "ENGINEERED"), depth=(1, 2, 3), width=(16, 32, 64, 128),
                    alpha=(1e-6, 1e-2), lr=(3e-4, 3e-3), batch_size=(128, 256, 512))
HP_COLS = ["features", "depth", "width", "alpha", "lr", "batch_size"]
VARIANT_COLS = ["data", "hidden", "activation", "solver", "target", "alpha", "lr", "batch_size", "lr_decay",
                "bootstrap"]


def _rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


class TargetMap:
    """The network's training target and the map back to dollars.

    raw      : the fare itself (Phase 3 default)
    standard : (fare - mean) / sd
    tariff   : (fare - offset - mean) / sd, where offset is a simple fare formula
               (postprocess.TariffBaseline), so the network learns the deviation from it
    """

    def __init__(self, kind="raw"):
        self.kind = kind

    def _base(self, offset):
        return offset if self.kind == "tariff" else 0.0

    def fit(self, y, offset):
        r = y - self._base(offset)
        self.mean_, self.sd_ = (0.0, 1.0) if self.kind == "raw" else (float(r.mean()), float(r.std()))
        return self

    def forward(self, y, offset):
        return (y - self._base(offset) - self.mean_) / self.sd_

    def inverse(self, z, offset):
        return self._base(offset) + self.mean_ + self.sd_ * z


def train_mlp(Z_train, y_train, Z_val, y_val, hidden=(64, 64), alpha=1e-4, lr=1e-3, batch_size=256,
              seed=SEED, max_epochs=200, patience=10, tol=1e-4, activation="relu", solver="adam",
              target="raw", offsets=(0.0, 0.0), rows=None, lr_decay=None, decay_patience=3, lbfgs_iter=25):
    """MLP trained on the full training matrix with early stopping on validation RMSE in dollars.

    Adam (or SGD) runs one epoch per step through partial_fit, with a RandomState object (not an
    int) so that each epoch draws a new minibatch order. L-BFGS is full batch: a step is
    `lbfgs_iter` iterations, continued from the current weights (warm start). After each step the
    validation RMSE is recorded; the best weights are kept and training stops after `patience`
    steps without an improvement larger than `tol` dollars.

    target   : TargetMap kind. When the target is rescaled, alpha is divided by its variance so
               the penalty keeps about the same weight relative to the squared error in dollars.
    offsets  : (train, val) fare-formula predictions, used by the "tariff" target.
    rows     : training-row indices to train on (e.g. a bootstrap resample).
    lr_decay : Adam only; multiply the learning rate by this factor after every `decay_patience`
               steps without improvement (sets the optimizer's private learning_rate_init).
    """
    y_train, y_val = np.asarray(y_train, dtype=float), np.asarray(y_val, dtype=float)
    off_train, off_val = (np.broadcast_to(np.asarray(o, dtype=float), y.shape) for o, y in
                          zip(offsets, (y_train, y_val)))
    if rows is not None:
        Z_train, y_train, off_train = Z_train[rows], y_train[rows], off_train[rows]
    tmap = TargetMap(target).fit(y_train, off_train)
    z_train = tmap.forward(y_train, off_train)
    lbfgs = solver == "lbfgs"
    net = MLPRegressor(hidden_layer_sizes=hidden, activation=activation, solver=solver,
                       alpha=alpha / tmap.sd_ ** 2, batch_size=batch_size, learning_rate_init=lr,
                       max_iter=lbfgs_iter if lbfgs else 200, warm_start=lbfgs,
                       random_state=seed if lbfgs else np.random.RandomState(seed))
    best, best_epoch, curve, times = np.inf, 0, [], []
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for epoch in range(1, max_epochs + 1):
            if lbfgs:
                net.fit(Z_train, z_train)
            else:
                net.partial_fit(Z_train, z_train)
            curve.append(_rmse(y_val, tmap.inverse(net.predict(Z_val), off_val)))
            times.append(time.perf_counter() - t0)
            if curve[-1] < best - tol:
                best, best_epoch = curve[-1], epoch
                weights = [w.copy() for w in net.coefs_], [b.copy() for b in net.intercepts_]
            elif epoch - best_epoch >= patience:
                break
            elif lr_decay and (epoch - best_epoch) % decay_patience == 0:
                net._optimizer.learning_rate_init *= lr_decay
    if best_epoch == 0:
        raise ValueError("no finite validation score")
    net.coefs_, net.intercepts_ = weights
    net.best_epoch_, net.val_curve_, net.time_curve_ = best_epoch, curve, times
    net.fit_s_, net.target_ = times[-1], tmap
    return net


def predict(net, Z, offset=0.0):
    """Predictions in dollars of a network returned by train_mlp."""
    return net.target_.inverse(net.predict(Z), offset)


def sample_configs(n, seed=SEED):
    """n configurations drawn uniformly from SEARCH_SPACE (alpha and lr log-uniform)."""
    rng = np.random.default_rng(seed)
    s = SEARCH_SPACE
    log_u = lambda lo, hi: float(10 ** rng.uniform(np.log10(lo), np.log10(hi)))
    return pd.DataFrame([dict(config=i, features=str(rng.choice(s["features"])), depth=int(rng.choice(s["depth"])),
                              width=int(rng.choice(s["width"])), alpha=log_u(*s["alpha"]), lr=log_u(*s["lr"]),
                              batch_size=int(rng.choice(s["batch_size"])))
                         for i in range(n)]).set_index("config")


def _fit_one(cfg, seed, data, train_kw):
    Z_train, y_train, Z_val, y_val = data[cfg["features"]]
    net = train_mlp(Z_train, y_train, Z_val, y_val, hidden=(cfg["width"],) * cfg["depth"], alpha=cfg["alpha"],
                    lr=cfg["lr"], batch_size=cfg["batch_size"], seed=seed, **train_kw)
    row = dict(cfg, seed=seed, val_RMSE=min(net.val_curve_), best_epoch=net.best_epoch_,
               epochs=len(net.val_curve_), fit_s=net.fit_s_)
    return row, net


def mlp_search(configs, data, seeds=(SEED,), n_jobs=4, return_models=False, **train_kw):
    """Train every (configuration, seed) pair in parallel.

    configs: DataFrame indexed by config id with HP_COLS. data: feature-set name ->
    (Z_train, y_train, Z_val, y_val). Returns one row per pair, and the fitted networks keyed by
    (config, seed) if return_models.
    """
    jobs = [(cid, dict(configs.loc[cid, HP_COLS]), s) for cid in configs.index for s in seeds]
    out = Parallel(n_jobs=n_jobs)(delayed(_fit_one)(cfg, s, data, train_kw) for _, cfg, s in jobs)
    table = pd.DataFrame([dict(config=cid, **row) for (cid, _, _), (row, _) in zip(jobs, out)])
    if return_models:
        return table, {(cid, s): net for (cid, _, s), (_, net) in zip(jobs, out)}
    return table


def _fit_variant(variant, seed, d):
    kw = {k: v for k, v in variant.items() if k not in ("data", "bootstrap")}
    n = len(d["y_train"])
    rows = np.random.default_rng(seed).integers(0, n, n) if variant.get("bootstrap") else None
    config = {k: (str(variant[k]) if k == "hidden" else variant[k]) for k in VARIANT_COLS if k in variant}
    try:
        net = train_mlp(d["Z_train"], d["y_train"], d["Z_val"], d["y_val"], seed=seed, rows=rows,
                        offsets=(d["off_train"], d["off_val"]), **kw)
    except ValueError as err:
        return dict(config, val_RMSE=np.nan, curve_min=np.nan, note=str(err)[:60]), None, None
    pred = predict(net, d["Z_val"], d["off_val"])
    row = dict(config, val_RMSE=_rmse(d["y_val"], pred), curve_min=min(net.val_curve_), best_epoch=net.best_epoch_,
               epochs=len(net.val_curve_), fit_s=net.fit_s_, note="")
    return row, pred, net


def run_variants(variants, data, seeds=(SEED,), n_jobs=4):
    """Train every (variant, seed) pair in parallel.

    variants: name -> train_mlp keyword arguments plus `data` (a key of `data`) and an optional
    `bootstrap` flag (train on a bootstrap resample of the training rows drawn from the seed).
    data: key -> dict(Z_train, y_train, Z_val, y_val, off_train, off_val); each job receives only
    its own entry. Returns the table (one row per pair; val_RMSE is that of the returned
    network), and the validation predictions in dollars and the networks keyed by (name, seed).
    """
    jobs = [(name, v, s) for name, v in variants.items() for s in seeds]
    out = Parallel(n_jobs=n_jobs)(delayed(_fit_variant)(v, s, data[v["data"]]) for _, v, s in jobs)
    table = pd.DataFrame([dict(variant=name, seed=s, **row) for (name, _, s), (row, _, _) in zip(jobs, out)])
    preds = {(name, s): p for (name, _, s), (_, p, _) in zip(jobs, out)}
    nets = {(name, s): net for (name, _, s), (_, _, net) in zip(jobs, out)}
    return table, preds, nets


def select(table, incumbent, delta=0.01):
    """Stage decision on mean validation RMSE over seeds.

    The best variant replaces the incumbent only if its mean is lower by more than `delta`
    dollars. A variant with any diverged seed has no mean and cannot be chosen.
    """
    means = table.groupby("variant", sort=False).val_RMSE.agg(
        mean=lambda v: v.mean(skipna=False), sd="std", diverged=lambda v: int(v.isna().sum()))
    means["vs incumbent"] = means["mean"] - means.loc[incumbent, "mean"]
    best = means["mean"].idxmin()
    return (best if -means.loc[best, "vs incumbent"] > delta else incumbent), means


def as_pipeline(prep, net):
    """A fitted preprocessing pipeline followed by a network trained on its output."""
    return Pipeline(list(prep.steps) + [("model", net)])
