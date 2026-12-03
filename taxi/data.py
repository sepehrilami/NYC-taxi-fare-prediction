"""Loading, data-quality audit and sequential cleaning of the raw trip records."""
import numpy as np
import pandas as pd

from .config import BBOX, DATA_PATH, KM_PER_MILE, POLICY_DATE, TARIFF
from .geo import haversine_km

COORDS = ["pickup_longitude", "pickup_latitude", "dropoff_longitude", "dropoff_latitude"]


def load_raw(path=DATA_PATH):
    """Read uber.csv (directly from archive.zip or extracted) and parse the pickup time.

    The timestamps carry a ' UTC' suffix but follow NYC local time (see the notebook's
    hourly-profile check), so the suffix is dropped without a timezone conversion.
    """
    df = pd.read_csv(path).drop(columns=["Unnamed: 0"], errors="ignore")
    df["pickup_dt"] = pd.to_datetime(df.pickup_datetime.str.replace(" UTC", "", regex=False))
    return df


def is_post_policy(dt):
    return np.asarray(dt >= POLICY_DATE)


def tariff_lower_bound(km, post):
    """Minimum metered fare for a trip of straight-line length `km`.

    The meter charges a $2.50 drop plus a per-distance rate on road distance, and road
    distance is at least the great-circle distance.
    """
    rate = np.where(np.asarray(post, dtype=bool), TARIFF["per_mile_post"], TARIFF["per_mile_pre"])
    return TARIFF["base"] + rate * np.asarray(km) / KM_PER_MILE


def _in_bbox(lon, lat):
    return lon.between(*BBOX["lon"]) & lat.between(*BBOX["lat"])


def quality_flags(df, lb_frac=0.5):
    """Overlapping data-quality flags on the raw records (a row can carry several)."""
    km = haversine_km(df.pickup_longitude, df.pickup_latitude,
                      df.dropoff_longitude, df.dropoff_latitude)
    inside = (_in_bbox(df.pickup_longitude, df.pickup_latitude)
              & _in_bbox(df.dropoff_longitude, df.dropoff_latitude))
    lb = tariff_lower_bound(km.fillna(0), is_post_policy(df.pickup_dt))
    flags = pd.DataFrame({
        "missing coordinate": df[COORDS].isna().any(axis=1),
        "zero coordinate": (df[COORDS] == 0).any(axis=1),
        "endpoint outside NYC box": ~inside,
        "fare <= $0": df.fare_amount <= 0,
        "fare in ($0, $2.50)": df.fare_amount.between(0, 2.5, inclusive="neither"),
        "fare > $250": df.fare_amount > 250,
        "passenger_count = 0": df.passenger_count == 0,
        "passenger_count > 6": df.passenger_count > 6,
        "distance < 0.1 km": km < 0.1,
        f"fare < {lb_frac:g} x tariff bound (in box)": inside & (df.fare_amount > 0)
                                                       & (df.fare_amount < lb_frac * lb),
    })
    summary = pd.DataFrame({"n": flags.sum(), "share_%": 100 * flags.mean()}).round(3)
    return flags, summary


def clean(df, tariff_rule=True, lb_frac=0.5, verbose=False):
    """Sequential cleaning; returns the cleaned frame (with `km`) and the funnel table.

    tariff_rule=False reproduces the rule set of the 2-page draft.
    """
    steps = [("raw", len(df))]
    df = df.dropna(subset=COORDS + ["fare_amount", "passenger_count"])
    steps.append(("drop missing", len(df)))
    df = df[_in_bbox(df.pickup_longitude, df.pickup_latitude)
            & _in_bbox(df.dropoff_longitude, df.dropoff_latitude)]
    steps.append(("both ends inside NYC box", len(df)))
    df = df[df.fare_amount.between(2.5, 250)]
    steps.append(("fare in [$2.50, $250]", len(df)))
    df = df[df.passenger_count.between(1, 6)]
    steps.append(("passengers in [1, 6]", len(df)))
    df = df.assign(km=haversine_km(df.pickup_longitude, df.pickup_latitude,
                                   df.dropoff_longitude, df.dropoff_latitude))
    df = df[df.km >= 0.1]
    steps.append(("distance >= 0.1 km", len(df)))
    if tariff_rule:
        lb = tariff_lower_bound(df.km, is_post_policy(df.pickup_dt))
        df = df[df.fare_amount >= lb_frac * lb]
        steps.append((f"fare >= {lb_frac:g} x tariff bound", len(df)))
    funnel = pd.DataFrame(steps, columns=["step", "remaining"])
    funnel["dropped"] = (-funnel.remaining.diff()).fillna(0).astype(int)
    funnel["kept_%"] = (100 * funnel.remaining / funnel.remaining.iloc[0]).round(2)
    if verbose:
        print(funnel.to_string(index=False))
    return df.reset_index(drop=True), funnel
