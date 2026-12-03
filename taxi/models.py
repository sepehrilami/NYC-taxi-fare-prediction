"""Model pipelines: every fitted step (zones, encoders, scaler, model) sees training data only."""
import time

import numpy as np
import pandas as pd
import scipy.linalg
import statsmodels.api as sm
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import (OneHotEncoder, PowerTransformer, QuantileTransformer, RobustScaler,
                                   StandardScaler)

from .config import SEED
from .features import OD_ENCODERS, SpatialZones

ZONE_PREFIX = "zone_onehot__"

# Scalers for the numeric block and the OD-pair effect; one-hot columns always stay 0/1.
SCALERS = {
    "none": lambda: "passthrough",
    "standard": StandardScaler,
    "robust": RobustScaler,
    "power": lambda: make_pipeline(StandardScaler(), PowerTransformer(method="yeo-johnson")),
    "quantile": lambda: QuantileTransformer(output_distribution="normal", random_state=SEED),
}


class ZoneRidge(RegressorMixin, BaseEstimator):
    """Least squares with an L2 penalty on the KMeans zone dummies only.

    Expects a DataFrame whose penalised columns start with `prefix` (build_pipeline switches the
    preprocessing to pandas output for this estimator). All other coefficients and the intercept
    are unpenalised. alpha acts as a pseudo-count: the dummy of a zone with n training trip ends
    is shrunk by roughly n / (n + alpha). The solver and rank cutoff `tol` match LinearRegression,
    so alpha = 0 reproduces OLS (the engineered set has exactly collinear columns).
    """

    def __init__(self, alpha=0.0, prefix=ZONE_PREFIX, tol=1e-6):
        self.alpha = alpha
        self.prefix = prefix
        self.tol = tol

    def fit(self, X, y):
        (self.coef_, self.intercept_), = self.path(X, y, [self.alpha])
        self.penalized_ = np.asarray(X.columns.str.startswith(self.prefix))
        return self

    def path(self, X, y, alphas):
        """(coef, intercept) for each alpha from one QR factorisation of the centred data.

        With [X_c, y_c] = Q R, the penalised problem reduces to least squares on the small
        system [R_X; sqrt(alpha) E] beta = [Q'y_c; 0], E selecting the zone columns.
        """
        pen = np.asarray(X.columns.str.startswith(self.prefix))
        Xy = np.column_stack([X.to_numpy(dtype=float), np.asarray(y, dtype=float)])
        means = Xy.mean(axis=0)
        Xy -= means
        p = Xy.shape[1] - 1
        R = np.linalg.qr(Xy, mode="r")
        del Xy
        R_x, qty, E = R[:p, :p], R[:p, p], np.eye(p)[pen]
        out = []
        for a in alphas:
            A, b = (np.vstack([R_x, np.sqrt(a) * E]), np.concatenate([qty, np.zeros(len(E))])) if a > 0 else (R_x, qty)
            coef = scipy.linalg.lstsq(A, b, cond=self.tol, check_finite=False)[0]
            out.append((coef, means[p] - means[:p] @ coef))
        return out

    def predict(self, X):
        return np.asarray(X, dtype=float) @ self.coef_ + self.intercept_


def ols():
    return LinearRegression()


def zone_ridge(alpha=0.0):
    return ZoneRidge(alpha=alpha)


def mlp(hidden=(64, 64), alpha=1e-4, lr=1e-3, batch_size=256, max_iter=200, seed=SEED):
    """ReLU MLP trained with Adam; early stopping on an internal 10% of the training data."""
    return MLPRegressor(hidden_layer_sizes=hidden, activation="relu", alpha=alpha,
                        batch_size=batch_size, learning_rate_init=lr, max_iter=max_iter,
                        early_stopping=True, validation_fraction=0.1, n_iter_no_change=10,
                        random_state=seed)


def build_pipeline(estimator, spec, n_zones=30, od_smoothing=50, od_encoder="residual", seed=SEED,
                   scaler="standard"):
    """od_encoder: "residual" (mean tariff residual) or "ratio" (smoothed fare per km).

    scaler: key of SCALERS, applied to the numeric block and to the OD-pair effect.
    """
    steps = []
    if spec.zones or spec.od_rate:
        steps.append(("zones", SpatialZones(n_zones=n_zones, random_state=seed)))
    transformers = [("num", SCALERS[scaler](), list(spec.num))]
    if spec.cat:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(spec.cat)))
    if spec.zones:
        transformers.append((ZONE_PREFIX[:-2], OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                             ["pu_zone", "do_zone"]))
    if spec.od_rate:
        encoder, cols = OD_ENCODERS[od_encoder]
        transformers.append(("od", make_pipeline(encoder(smoothing=od_smoothing, random_state=seed),
                                                 SCALERS[scaler]()), cols))
    prep = ColumnTransformer(transformers)
    if isinstance(estimator, ZoneRidge):
        prep.set_output(transform="pandas")
    steps += [("prep", prep), ("model", estimator)]
    return Pipeline(steps)


def zone_grid(spec, X_train, y_train, X_val, y_val, n_zones, od_smoothing, encoders=tuple(OD_ENCODERS),
              seed=SEED):
    """Validation RMSE of OLS on `spec` (which must use zones) over zone count x OD encoder x smoothing.

    KMeans is fit once per zone count and shared by the fits that follow; this gives the same
    predictions as fitting each full pipeline.
    """
    rows = []
    for k in n_zones:
        zones = SpatialZones(n_zones=k, random_state=seed).fit(X_train)
        Z_train, Z_val = zones.transform(X_train), zones.transform(X_val)
        for enc in encoders:
            for m in od_smoothing:
                rest = build_pipeline(ols(), spec, n_zones=k, od_smoothing=m, od_encoder=enc, seed=seed)[1:]
                err = np.asarray(y_val) - rest.fit(Z_train, y_train).predict(Z_val)
                rows.append(dict(od_encoder=enc, n_zones=k, od_smoothing=m,
                                 val_RMSE=float(np.sqrt(np.mean(err ** 2)))))
    return pd.DataFrame(rows)


def zone_ridge_grid(spec, X_train, y_train, X_val, y_val, n_zones, alphas, seed=SEED, **pipe_kw):
    """Validation RMSE of ZoneRidge over zone count x penalty.

    Zones and preprocessing are fit once per zone count; only the regression is refit per alpha.
    Returns the table and the validation predictions keyed by (n_zones, alpha).
    """
    rows, preds = [], {}
    for k in n_zones:
        prep = build_pipeline(zone_ridge(), spec, n_zones=k, seed=seed, **pipe_kw)[:-1]
        Z_train = prep.fit_transform(X_train, y_train)
        Z_val = prep.transform(X_val).to_numpy(dtype=float)
        for a, (coef, icpt) in zip(alphas, ZoneRidge().path(Z_train, y_train, alphas)):
            p = Z_val @ coef + icpt
            preds[(k, a)] = p
            rows.append(dict(n_zones=k, alpha=a, val_RMSE=float(np.sqrt(np.mean((np.asarray(y_val) - p) ** 2)))))
    return pd.DataFrame(rows), preds


def fit_predict(pipe, X_train, y_train, X_eval):
    """Fit on training data and predict each frame in the dict `X_eval`."""
    t0 = time.perf_counter()
    pipe.fit(X_train, y_train)
    fit_sec = time.perf_counter() - t0
    return {k: pipe.predict(v) for k, v in X_eval.items()}, fit_sec


def ols_coef_table(X, y, cols):
    """OLS in raw units with HC3 standard errors; adds the effect of a 1-SD change ($)."""
    res = sm.OLS(np.asarray(y, dtype=float), sm.add_constant(X[cols].astype(float))).fit(cov_type="HC3")
    ci = res.conf_int()
    tab = pd.DataFrame({"coef": res.params, "se_HC3": res.bse, "t": res.tvalues,
                        "ci_low": ci[0], "ci_high": ci[1]})
    sd = X[cols].std()
    tab["per_SD"] = tab.coef * sd.reindex(tab.index)
    tab["per_SD_low"] = tab.ci_low * sd.reindex(tab.index)
    tab["per_SD_high"] = tab.ci_high * sd.reindex(tab.index)
    return tab, res


def fit_many(specs, X_train, y_train, X_eval, **pipe_kw):
    """specs: name -> (estimator factory, FeatureSpec).

    Returns name -> dict(pipe, fit_s, and one prediction array per frame in X_eval).
    """
    out = {}
    for name, (make, spec) in specs.items():
        pipe = build_pipeline(make(), spec, **pipe_kw)
        preds, sec = fit_predict(pipe, X_train, y_train, X_eval)
        out[name] = dict(pipe=pipe, fit_s=sec, **preds)
    return out
