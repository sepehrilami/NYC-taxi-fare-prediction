"""Feature engineering.

`build_features` adds deterministic columns (no parameters learned from data). Components
that learn from data (KMeans zones, OD-pair encoders) are sklearn transformers so that
they are fit inside the model pipeline, on the training split only.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.model_selection import KFold

from .config import AIRPORT_RADIUS_KM, AIRPORTS, LANDMARKS, POLICY_DATE, SEED, ST14, ST59
from .geo import bearing_deg, dist_to_km, haversine_km, in_polygon, to_grid, to_local_km

HOUR_BINS = [-1, 5, 9, 15, 19, 23]
HOUR_LABELS = ["night 0-5", "am peak 6-9", "midday 10-15", "pm peak 16-19", "evening 20-23"]


def add_time_features(out):
    dt = out.pickup_dt
    out["year"] = dt.dt.year
    out["frac_year"] = dt.dt.year + (dt.dt.dayofyear - 1) / 365.25
    out["hour"] = dt.dt.hour
    out["weekday"] = dt.dt.dayofweek
    out["hour_sin"] = np.sin(2 * np.pi * out.hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * out.hour / 24)
    out["dow_sin"] = np.sin(2 * np.pi * out.weekday / 7)
    out["dow_cos"] = np.cos(2 * np.pi * out.weekday / 7)
    out["post_policy"] = (dt >= POLICY_DATE).astype(float)

    holidays = USFederalHolidayCalendar().holidays(dt.min().normalize(), dt.max().normalize())
    weekend = out.weekday >= 5
    holiday = dt.dt.normalize().isin(holidays)
    workday = ~weekend & ~holiday
    out["is_weekend"] = weekend.astype(float)
    out["is_holiday"] = holiday.astype(float)
    out["is_offday"] = (~workday).astype(float)
    out["is_rush"] = (workday & (out.hour.between(7, 9) | out.hour.between(16, 19))).astype(float)
    out["is_night"] = ((out.hour >= 20) | (out.hour < 6)).astype(float)
    out["hour_bin"] = pd.cut(out.hour, HOUR_BINS, labels=HOUR_LABELS).astype(str)
    out["hourbin_daytype"] = out.hour_bin + np.where(workday, " | workday", " | off-day")
    return out


def add_geometry_features(out):
    plo, pla, dlo, dla = (out.pickup_longitude, out.pickup_latitude,
                          out.dropoff_longitude, out.dropoff_latitude)
    if "km" not in out:
        out["km"] = haversine_km(plo, pla, dlo, dla)
    out["log_km"] = np.log(out.km)
    out["pu_u"], out["pu_v"] = to_grid(plo, pla)
    out["do_u"], out["do_v"] = to_grid(dlo, dla)
    du, dv = (out.do_u - out.pu_u).abs(), (out.do_v - out.pu_v).abs()
    out["grid_km"] = du + dv
    out["crosstown_frac"] = du / (du + dv)
    b = np.radians(bearing_deg(plo, pla, dlo, dla))
    out["bear_sin"], out["bear_cos"] = np.sin(b), np.cos(b)
    return out


def _subzone(manhattan, v, v14, v59):
    return np.select([~manhattan, v < v14, v < v59], ["outside", "downtown", "midtown"], "uptown")


def add_zone_features(out):
    plo, pla, dlo, dla = (out.pickup_longitude, out.pickup_latitude,
                          out.dropoff_longitude, out.dropoff_latitude)
    pu_m, do_m = in_polygon(plo, pla), in_polygon(dlo, dla)
    out["pu_manhattan"], out["do_manhattan"] = pu_m.astype(float), do_m.astype(float)
    out["both_manhattan"] = (pu_m & do_m).astype(float)
    out["cross_river"] = (pu_m ^ do_m).astype(float)
    v14, v59 = to_grid(*ST14)[1], to_grid(*ST59)[1]
    out["pu_subzone"] = _subzone(pu_m, out.pu_v.to_numpy(), v14, v59)
    out["do_subzone"] = _subzone(do_m, out.do_v.to_numpy(), v14, v59)
    out["touches_midtown"] = ((out.pu_subzone == "midtown") | (out.do_subzone == "midtown")).astype(float)

    out["airport"] = "none"
    for name, pt in AIRPORTS.items():
        near = (dist_to_km(plo, pla, pt) < AIRPORT_RADIUS_KM) | (dist_to_km(dlo, dla, pt) < AIRPORT_RADIUS_KM)
        out.loc[near & (out.airport == "none"), "airport"] = name
        out[f"is_{name}"] = near.astype(float)
    out["is_airport"] = out[[f"is_{n}" for n in AIRPORTS]].max(axis=1)
    out["jfk_manhattan"] = (out.is_JFK.astype(bool) & (pu_m | do_m)).astype(float)

    for name, pt in LANDMARKS.items():
        out[f"pu_d_{name}"] = dist_to_km(plo, pla, pt)
        out[f"do_d_{name}"] = dist_to_km(dlo, dla, pt)
    return out


def add_interactions(out):
    km, post = out.km, out.post_policy
    out["km_x_post"] = km * post
    out["km_x_rush"] = km * out.is_rush
    out["km_x_night"] = km * out.is_night
    out["km_x_offday"] = km * out.is_offday
    out["km_x_midtown"] = km * out.touches_midtown
    out["km_x_cross"] = km * out.cross_river
    out["km_x_airport"] = km * out.is_airport
    out["airport_x_post"] = out.is_airport * post
    out["jfk_x_post"] = out.is_JFK * post
    out["jfkmanh_x_post"] = out.jfk_manhattan * post
    return out


def build_features(df):
    out = df.copy()
    for step in (add_time_features, add_geometry_features, add_zone_features, add_interactions):
        out = step(out)
    return out


def sweep_dates(trips, dates):
    """Replicate each trip (rows of a cleaned frame, indexed by a label) over `dates`.

    Location, distance and passengers stay fixed; every time-dependent feature is rebuilt.
    """
    rows = []
    for label in trips.index:
        rep = trips.loc[[label] * len(dates)].reset_index(drop=True)
        rep["pickup_dt"] = pd.DatetimeIndex(dates)
        rep["trip"] = label
        rows.append(rep)
    return build_features(pd.concat(rows, ignore_index=True))


@dataclass(frozen=True)
class FeatureSpec:
    num: tuple
    cat: tuple = ()
    zones: bool = False      # KMeans pickup/dropoff zones, one-hot encoded
    od_rate: bool = False    # cross-fitted target encoding of the zone pair (OD_ENCODERS)

    def __post_init__(self):
        object.__setattr__(self, "num", tuple(dict.fromkeys(self.num)))
        object.__setattr__(self, "cat", tuple(dict.fromkeys(self.cat)))


COORDS = ["pickup_longitude", "pickup_latitude", "dropoff_longitude", "dropoff_latitude"]
RAW_NUM = COORDS + ["passenger_count", "frac_year", "hour", "weekday"]
GENERIC_NUM = ["km"] + COORDS + ["passenger_count", "frac_year",
                                 "hour_sin", "hour_cos", "dow_sin", "dow_cos"]
DOMAIN_NUM = GENERIC_NUM + ["is_JFK", "is_LGA", "is_EWR", "post_policy", "km_x_post", "jfk_x_post"]
B2_GEOMETRY = ["log_km", "grid_km", "crosstown_frac", "bear_sin", "bear_cos",
               "pu_u", "pu_v", "do_u", "do_v"]
B3_ZONES_NUM = ["pu_manhattan", "do_manhattan", "both_manhattan", "cross_river", "touches_midtown",
                "is_JFK", "is_LGA", "is_EWR", "jfk_manhattan",
                "pu_d_midtown", "do_d_midtown", "pu_d_downtown", "do_d_downtown"]
B3_ZONES_CAT = ["pu_subzone", "do_subzone"]
B5_TIME_NUM = ["post_policy", "is_weekend", "is_holiday", "is_rush", "is_night"]
B5_TIME_CAT = ["hourbin_daytype"]
B6_INTERACTIONS = ["km_x_post", "km_x_rush", "km_x_night", "km_x_offday", "km_x_midtown",
                   "km_x_cross", "km_x_airport", "airport_x_post", "jfk_x_post", "jfkmanh_x_post"]

_L2 = GENERIC_NUM + B2_GEOMETRY
_L3 = _L2 + B3_ZONES_NUM
_L5 = _L3 + B5_TIME_NUM
LADDER = {
    "L0 raw inputs": FeatureSpec(RAW_NUM),
    "L1 + distance, cyclic time (proposal)": FeatureSpec(GENERIC_NUM),
    "L2 + grid geometry": FeatureSpec(_L2),
    "L3 + urban zones": FeatureSpec(_L3, B3_ZONES_CAT),
    "L4 + KMeans zones": FeatureSpec(_L3, B3_ZONES_CAT, zones=True),
    "L5 + OD-pair effect": FeatureSpec(_L3, B3_ZONES_CAT, zones=True, od_rate=True),
    "L6 + time regime & windows": FeatureSpec(_L5, B3_ZONES_CAT + B5_TIME_CAT, zones=True, od_rate=True),
    "L7 + interactions": FeatureSpec(_L5 + B6_INTERACTIONS, B3_ZONES_CAT + B5_TIME_CAT,
                                     zones=True, od_rate=True),
}
FEATURE_SETS = {
    "RAW": LADDER["L0 raw inputs"],
    "GENERIC": FeatureSpec(GENERIC_NUM),
    "DOMAIN": FeatureSpec(DOMAIN_NUM),
    "ENGINEERED": LADDER["L7 + interactions"],
}


class SpatialZones(TransformerMixin, BaseEstimator):
    """KMeans neighbourhoods learned from training pickups and dropoffs.

    Adds integer columns pu_zone, do_zone and od_pair to a DataFrame.
    """

    def __init__(self, n_zones=30, random_state=SEED):
        self.n_zones = n_zones
        self.random_state = random_state

    @staticmethod
    def _xy(lon, lat):
        return np.column_stack(to_local_km(lon, lat))

    def fit(self, X, y=None):
        pts = np.vstack([self._xy(X.pickup_longitude, X.pickup_latitude),
                         self._xy(X.dropoff_longitude, X.dropoff_latitude)])
        self.kmeans_ = KMeans(n_clusters=self.n_zones, n_init=4,
                              random_state=self.random_state).fit(pts)
        return self

    def transform(self, X):
        X = X.copy()
        pu = self.kmeans_.predict(self._xy(X.pickup_longitude, X.pickup_latitude))
        do = self.kmeans_.predict(self._xy(X.dropoff_longitude, X.dropoff_latitude))
        X["pu_zone"], X["do_zone"] = pu, do
        X["od_pair"] = pu * self.n_zones + do
        return X


class ODRateEncoder(TransformerMixin, BaseEstimator):
    """Smoothed fare per km of each origin-destination zone pair.

    Input columns: (od_pair, km). Output: (od_rate, od_rate * km). The rate is a ratio of
    totals, sum(fare) / sum(km), shrunk toward the global rate with `smoothing` pseudo-trips
    of mean length. fit_transform cross-fits over `cv` folds, so a training row's encoding
    never uses its own fare; transform uses the full-training-set rates.
    """

    def __init__(self, smoothing=50, cv=5, random_state=SEED):
        self.smoothing = smoothing
        self.cv = cv
        self.random_state = random_state

    @staticmethod
    def _cols(X):
        X = X.to_numpy() if hasattr(X, "to_numpy") else np.asarray(X)
        return X[:, 0].astype(np.int64), X[:, 1].astype(float)

    def _rates(self, od, km, y):
        g = pd.DataFrame({"od": od, "km": km, "y": y}).groupby("od").agg(fare=("y", "sum"), km=("km", "sum"))
        glob = y.sum() / km.sum()
        prior_km = self.smoothing * km.mean()
        return (g.fare + prior_km * glob) / (g.km + prior_km), glob

    @staticmethod
    def _encode(od, km, rates, glob):
        r = pd.Series(od).map(rates).fillna(glob).to_numpy()
        return np.column_stack([r, r * km])

    def fit(self, X, y):
        od, km = self._cols(X)
        self.rates_, self.global_rate_ = self._rates(od, km, np.asarray(y, dtype=float))
        return self

    def transform(self, X):
        od, km = self._cols(X)
        return self._encode(od, km, self.rates_, self.global_rate_)

    def fit_transform(self, X, y, **fit_params):
        od, km = self._cols(X)
        y = np.asarray(y, dtype=float)
        out = np.empty((len(od), 2))
        folds = KFold(self.cv, shuffle=True, random_state=self.random_state)
        for tr, te in folds.split(od):
            rates, glob = self._rates(od[tr], km[tr], y[tr])
            out[te] = self._encode(od[te], km[te], rates, glob)
        self.fit(X, y)
        return out

    def get_feature_names_out(self, input_features=None):
        return np.array(["od_rate", "od_rate_x_km"], dtype=object)


class ODResidualEncoder(TransformerMixin, BaseEstimator):
    """Mean tariff residual of each origin-destination zone pair.

    Input columns: (od_pair, km, post_policy). A linear tariff, fare = a_t + b_t * km, is fit by
    least squares in each fare period t; the encoding is the pair's mean residual from it,
    shrunk toward zero with `smoothing` pseudo-trips. Sparse and unseen pairs fall back to the
    tariff, and a pair's effect enters additively, as tolls and flat fares do. Cross-fitting as
    in ODRateEncoder, with the tariff refit inside each fold.
    """

    def __init__(self, smoothing=10, cv=5, random_state=SEED):
        self.smoothing = smoothing
        self.cv = cv
        self.random_state = random_state

    @staticmethod
    def _cols(X):
        X = X.to_numpy() if hasattr(X, "to_numpy") else np.asarray(X)
        return X[:, 0].astype(np.int64), X[:, 1].astype(float), X[:, 2].astype(float) > 0

    def _effects(self, od, km, post, y):
        tariff = {t: np.polyfit(km[post == t], y[post == t], 1) if (post == t).sum() > 1
                  else np.polyfit(km, y, 1) for t in (False, True)}
        fitted = np.where(post, np.polyval(tariff[True], km), np.polyval(tariff[False], km))
        g = pd.DataFrame({"od": od, "r": y - fitted}).groupby("od").r.agg(["sum", "count"])
        return g["sum"] / (g["count"] + self.smoothing), tariff

    @staticmethod
    def _encode(od, effects):
        return pd.Series(od).map(effects).fillna(0.0).to_numpy()[:, None]

    def fit(self, X, y):
        od, km, post = self._cols(X)
        self.effects_, self.tariff_ = self._effects(od, km, post, np.asarray(y, dtype=float))
        return self

    def transform(self, X):
        return self._encode(self._cols(X)[0], self.effects_)

    def fit_transform(self, X, y, **fit_params):
        od, km, post = self._cols(X)
        y = np.asarray(y, dtype=float)
        out = np.empty((len(od), 1))
        folds = KFold(self.cv, shuffle=True, random_state=self.random_state)
        for tr, te in folds.split(od):
            out[te] = self._encode(od[te], self._effects(od[tr], km[tr], post[tr], y[tr])[0])
        self.fit(X, y)
        return out

    def get_feature_names_out(self, input_features=None):
        return np.array(["od_resid"], dtype=object)


OD_ENCODERS = {
    "ratio": (ODRateEncoder, ["od_pair", "km"]),
    "residual": (ODResidualEncoder, ["od_pair", "km", "post_policy"]),
}


BLOCKS = {
    "grid geometry": dict(num=B2_GEOMETRY),
    "urban zones": dict(num=B3_ZONES_NUM, cat=B3_ZONES_CAT),
    "KMeans zones (one-hot)": dict(zones=True),
    "OD-pair effect": dict(od_rate=True),
    "time regime & windows": dict(num=B5_TIME_NUM, cat=B5_TIME_CAT),
    "interactions": dict(num=B6_INTERACTIONS),
}


def engineered_without(block):
    """ENGINEERED minus one block (generic inputs always kept), for leave-one-block-out tests."""
    b, full = BLOCKS[block], FEATURE_SETS["ENGINEERED"]
    drop_num = set(b.get("num", [])) - set(GENERIC_NUM)
    return FeatureSpec([c for c in full.num if c not in drop_num],
                       [c for c in full.cat if c not in b.get("cat", [])],
                       zones=full.zones and not b.get("zones", False),
                       od_rate=full.od_rate and not b.get("od_rate", False))
