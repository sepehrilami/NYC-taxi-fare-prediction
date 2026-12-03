"""Rule-based post-processing derived from the NYC taxi tariff."""
import numpy as np
import pandas as pd

from .data import tariff_lower_bound


class TariffPostProcessor:
    """Apply tariff rules to model predictions.

    floor     : raise predictions to the metered minimum for the straight-line distance.
    jfk_flat  : replace predictions for JFK <-> Manhattan trips with the training-set level
                of that segment in the same fare period (flat fare plus typical toll).
                `stat="mean"` is the constant that minimises squared error in training.
    """

    def __init__(self, floor=True, jfk_flat=True, stat="mean"):
        self.floor = floor
        self.jfk_flat = jfk_flat
        self.stat = stat

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        seg = X.jfk_manhattan.to_numpy().astype(bool)
        post = X.post_policy.to_numpy().astype(bool)
        agg = np.mean if self.stat == "mean" else np.median
        self.jfk_level_ = {p: float(agg(y[seg & (post == p)])) for p in (False, True)}
        self.jfk_n_ = {p: int((seg & (post == p)).sum()) for p in (False, True)}
        return self

    def transform(self, X, pred):
        out = np.asarray(pred, dtype=float).copy()
        post = X.post_policy.to_numpy().astype(bool)
        if self.floor:
            out = np.maximum(out, tariff_lower_bound(X.km.to_numpy(), post))
        if self.jfk_flat:
            seg = X.jfk_manhattan.to_numpy().astype(bool)
            out[seg] = np.where(post[seg], self.jfk_level_[True], self.jfk_level_[False])
        return out


RULE_SETS = {"none": (False, False), "floor": (True, False), "JFK flat": (False, True),
             "floor + JFK flat": (True, True)}


def apply_rule_set(name, X_train, y_train, X_eval, pred):
    floor, jfk = RULE_SETS[name]
    return TariffPostProcessor(floor, jfk).fit(X_train, y_train).transform(X_eval, pred)


def rule_set_scores(X_train, y_train, X_val, y_val, pred_val, metric):
    """Validation score of each rule set; the adopted set is the argmin."""
    return pd.Series({name: metric(y_val, apply_rule_set(name, X_train, y_train, X_val, pred_val))
                      for name in RULE_SETS})


class TariffBaseline:
    """A simple fare formula used as the MLP's target offset.

    Metered trips: fare = a_t + b_t * km, fitted by least squares on training trips in each fare
    period t (before / after Sep 4, 2012), JFK <-> Manhattan trips excluded. JFK <-> Manhattan
    trips: the training mean of that segment in the same period (flat fare plus typical toll).
    """

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        km, post = X.km.to_numpy(), X.post_policy.to_numpy().astype(bool)
        metered = ~X.jfk_manhattan.to_numpy().astype(bool)
        self.coef_ = {p: np.polyfit(km[metered & (post == p)], y[metered & (post == p)], 1) for p in (False, True)}
        self.jfk_ = TariffPostProcessor(floor=False, jfk_flat=True).fit(X, y)
        return self

    def predict(self, X):
        km, post = X.km.to_numpy(), X.post_policy.to_numpy().astype(bool)
        linear = np.where(post, np.polyval(self.coef_[True], km), np.polyval(self.coef_[False], km))
        return self.jfk_.transform(X, linear)
