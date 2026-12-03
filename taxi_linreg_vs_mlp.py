"""NYC taxi fares: multivariate linear regression (baseline) vs a simple MLP.

Both models get the SAME generic features (coordinates, distance, time, passengers),
with no airport or fare-policy indicators, so the comparison asks whether the MLP
learns those irregularities on its own. A third "linear + domain features" model is
a reference: what a linear model reaches when it is told about them explicitly.

Usage: python taxi_linreg_vs_mlp.py --data uber.csv --fig taxi_linreg_vs_mlp.png
"""
import argparse
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
BBOX = dict(lon=(-74.3, -73.7), lat=(40.5, 41.0))          # NYC + EWR
AIRPORTS = {"JFK": (-73.7781, 40.6413), "LGA": (-73.8740, 40.7769),
            "EWR": (-74.1745, 40.6895)}
AIRPORT_RADIUS_KM = 2.0
POLICY_DATE = pd.Timestamp("2012-09-04")                  # NYC taxi fare increase


def haversine_km(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = map(np.radians, [lon1, lat1, lon2, lat2])
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def load_and_clean(path):
    df = pd.read_csv(path)
    steps = [("raw", len(df))]
    df = df.dropna()
    steps.append(("drop missing", len(df)))
    inbox = lambda lo, la: lo.between(*BBOX["lon"]) & la.between(*BBOX["lat"])
    df = df[inbox(df.pickup_longitude, df.pickup_latitude)
            & inbox(df.dropoff_longitude, df.dropoff_latitude)]
    steps.append(("both ends inside NYC box", len(df)))
    df = df[df.fare_amount.between(2.5, 250)]
    steps.append(("fare in [$2.50, $250]", len(df)))
    df = df[df.passenger_count.between(1, 6)]
    steps.append(("passengers in [1, 6]", len(df)))
    df = df.assign(km=haversine_km(df.pickup_longitude, df.pickup_latitude,
                                   df.dropoff_longitude, df.dropoff_latitude))
    df = df[df.km >= 0.1]
    steps.append(("distance >= 0.1 km", len(df)))
    for name, n in steps:
        print(f"  {name:28s} {n:7d}")
    return df.reset_index(drop=True)


def add_features(df):
    dt = pd.to_datetime(df.pickup_datetime.str.replace(" UTC", "", regex=False))
    df = df.assign(dt=dt)
    df["frac_year"] = dt.dt.year + (dt.dt.dayofyear - 1) / 365.25
    df["hour_sin"], df["hour_cos"] = np.sin(2 * np.pi * dt.dt.hour / 24), np.cos(2 * np.pi * dt.dt.hour / 24)
    df["dow_sin"], df["dow_cos"] = np.sin(2 * np.pi * dt.dt.dayofweek / 7), np.cos(2 * np.pi * dt.dt.dayofweek / 7)
    # Labels used for the error analysis (and only as inputs to the reference model)
    df["airport"] = "none"
    for name, (lo, la) in AIRPORTS.items():
        near = ((haversine_km(df.pickup_longitude, df.pickup_latitude, lo, la) < AIRPORT_RADIUS_KM)
                | (haversine_km(df.dropoff_longitude, df.dropoff_latitude, lo, la) < AIRPORT_RADIUS_KM))
        df.loc[near & (df.airport == "none"), "airport"] = name
        df[f"is_{name}"] = near.astype(float)
    df["post_policy"] = (dt >= POLICY_DATE).astype(float)
    df["km_x_post"] = df.km * df.post_policy
    df["jfk_x_post"] = df.is_JFK * df.post_policy
    return df


GENERIC = ["km", "pickup_longitude", "pickup_latitude", "dropoff_longitude",
           "dropoff_latitude", "passenger_count", "frac_year",
           "hour_sin", "hour_cos", "dow_sin", "dow_cos"]
DOMAIN = GENERIC + ["is_JFK", "is_LGA", "is_EWR", "post_policy", "km_x_post", "jfk_x_post"]


def metrics(y, p):
    return dict(RMSE=mean_squared_error(y, p) ** 0.5, MAE=mean_absolute_error(y, p),
                R2=r2_score(y, p), bias=np.mean(p - y))


def main(path, fig_path):
    print("Cleaning:")
    df = add_features(load_and_clean(path))
    tr, te = train_test_split(df, test_size=0.2, random_state=SEED)
    print(f"Train {len(tr)}, test {len(te)}")

    models = {
        "Linear (generic)": (make_pipeline(StandardScaler(), LinearRegression()), GENERIC),
        "MLP (generic)": (make_pipeline(StandardScaler(), MLPRegressor(
            hidden_layer_sizes=(64, 64), activation="relu", alpha=1e-4,
            batch_size=256, learning_rate_init=1e-3, max_iter=200,
            early_stopping=True, validation_fraction=0.1, n_iter_no_change=10,
            random_state=SEED)), GENERIC),
        "Linear + domain feats (ref.)": (make_pipeline(StandardScaler(), LinearRegression()), DOMAIN),
    }
    preds, rows = {}, []
    for name, (model, cols) in models.items():
        t0 = time.time()
        model.fit(tr[cols], tr.fare_amount)
        preds[name] = model.predict(te[cols])
        rows.append({"model": name, **metrics(te.fare_amount, preds[name]),
                     "fit_sec": time.time() - t0})
    mlp = models["MLP (generic)"][0][-1]
    print(f"MLP stopped after {mlp.n_iter_} epochs")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
    print("\nOverall test performance:\n", pd.DataFrame(rows).set_index("model").round(3))

    # Error by segment: airports and fare-policy period
    seg = pd.Series(np.where(te.airport != "none", te.airport, "non-airport"), index=te.index)
    period = np.where(te.dt < POLICY_DATE, "pre Sep-2012", "post Sep-2012")
    out = []
    for label, mask in ([("all", np.ones(len(te), bool))]
                        + [(s, (seg == s).values) for s in ["JFK", "LGA", "EWR", "non-airport"]]
                        + [(p, period == p) for p in ["pre Sep-2012", "post Sep-2012"]]):
        r = {"segment": label, "n": int(mask.sum()), "mean_fare": te.fare_amount[mask].mean()}
        for name in preds:
            m = metrics(te.fare_amount[mask], preds[name][mask])
            r[f"{name} MAE"], r[f"{name} bias"] = m["MAE"], m["bias"]
        out.append(r)
    print("\nTest error by segment (bias = mean predicted - actual):\n",
          pd.DataFrame(out).set_index("segment").round(2).to_string())
    plot(te, preds, seg, fig_path)


def plot(te, preds, seg, fig_path):
    lin, mlp = preds["Linear (generic)"], preds["MLP (generic)"]
    c_lin, c_mlp, c_ref = "#c0504d", "#1f77b4", "#7f7f7f"
    fig, ax = plt.subplots(2, 2, figsize=(13, 10))

    # (a) predicted vs actual for JFK trips
    a = ax[0, 0]; j = (seg == "JFK").values
    a.scatter(te.fare_amount[j], lin[j], s=6, alpha=.4, c=c_lin, label="Linear")
    a.scatter(te.fare_amount[j], mlp[j], s=6, alpha=.4, c=c_mlp, label="MLP")
    a.plot([0, 100], [0, 100], "k--", lw=1)
    a.set(xlim=(0, 100), ylim=(0, 100), xlabel="Actual fare ($)", ylabel="Predicted fare ($)",
          title="(a) JFK trips: predicted vs actual")
    a.legend()

    # (b) monthly mean residual over time (policy break)
    a = ax[0, 1]; month = te.dt.dt.to_period("M").dt.to_timestamp()
    for p, c, lab in [(lin, c_lin, "Linear"), (mlp, c_mlp, "MLP"),
                      (preds["Linear + domain feats (ref.)"], c_ref, "Linear + domain (ref.)")]:
        r = pd.Series(p - te.fare_amount.values, index=te.index).groupby(month).mean()
        a.plot(r.index, r.values, c=c, lw=1.5, label=lab)
    a.axhline(0, c="k", lw=.8); a.axvline(POLICY_DATE, c="k", ls=":", lw=1.2)
    a.text(POLICY_DATE, a.get_ylim()[1] * .9, " Sep-2012 fare increase", fontsize=9)
    a.set(ylabel="Mean (predicted - actual) $", title="(b) Monthly bias over time")
    a.legend(fontsize=9)

    # (c, d) spatial map of mean signed residual by dropoff location
    xb = np.linspace(-74.05, -73.75, 61); yb = np.linspace(40.60, 40.88, 57)
    for a, p, title in [(ax[1, 0], lin, "(c) Linear"), (ax[1, 1], mlp, "(d) MLP")]:
        H, _, _ = np.histogram2d(te.dropoff_longitude, te.dropoff_latitude, bins=[xb, yb])
        S, _, _ = np.histogram2d(te.dropoff_longitude, te.dropoff_latitude, bins=[xb, yb],
                                 weights=p - te.fare_amount.values)
        M = np.where(H >= 5, S / np.maximum(H, 1), np.nan)
        im = a.pcolormesh(xb, yb, M.T, cmap="RdBu_r", vmin=-6, vmax=6, shading="flat")
        for n, (lo, la) in AIRPORTS.items():
            if xb[0] < lo < xb[-1]:
                a.annotate(n, (lo, la), fontsize=9, fontweight="bold")
        a.set(title=f"{title}: mean bias by dropoff cell (red = over-predicts)",
              xlabel="Longitude", ylabel="Latitude", aspect=1.3)
        fig.colorbar(im, ax=a, shrink=.8, label="$")
    fig.tight_layout(); fig.savefig(fig_path, dpi=150)
    print(f"\nFigure saved to {fig_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="uber.csv")
    ap.add_argument("--fig", default="taxi_linreg_vs_mlp.png")
    a = ap.parse_args()
    main(a.data, a.fig)
