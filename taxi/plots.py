"""Figures for EDA and model diagnostics. Each function returns the figure and saves a PNG."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from cycler import cycler
from matplotlib.colors import LinearSegmentedColormap, LogNorm

from .config import (AIRPORTS, COLORS, DIVERGING, FIG_DIR, INK, LANDMARKS, MANHATTAN_POLY,
                     MODEL_COLORS, POLICY_DATE, SEQ_BLUE, ST14, ST59, TARIFF)
from .data import tariff_lower_bound
from .evaluate import DIST_LABELS
from .features import HOUR_LABELS
from .geo import from_grid, to_grid, to_local_km

SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#ffffff"] + SEQ_BLUE)
SEQ_SOLID = LinearSegmentedColormap.from_list("seq_blue_solid", SEQ_BLUE)
DIV = LinearSegmentedColormap.from_list("div_blue_red", DIVERGING)
MAP_ASPECT = 1 / np.cos(np.radians(40.75))
NYC_EXTENT = (-74.30, -73.70, 40.50, 41.00)
CORE_EXTENT = (-74.05, -73.75, 40.60, 40.88)
MANHATTAN_EXTENT = (-74.03, -73.90, 40.69, 40.83)
SUBZONE_COLORS = {"downtown": COLORS["blue"], "midtown": COLORS["orange"],
                  "uptown": COLORS["aqua"], "outside": INK["muted"]}


def set_style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "figure.facecolor": "white", "axes.facecolor": INK["surface"],
        "axes.edgecolor": INK["axis"], "axes.linewidth": 0.8,
        "axes.labelcolor": INK["secondary"], "axes.titlecolor": INK["primary"],
        "axes.titlesize": 10.5, "axes.titlelocation": "left", "axes.labelsize": 9.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": INK["grid"], "grid.linewidth": 0.6,
        "xtick.color": INK["axis"], "ytick.color": INK["axis"],
        "xtick.labelcolor": INK["secondary"], "ytick.labelcolor": INK["secondary"],
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "font.size": 9.5,
        "lines.linewidth": 2, "legend.frameon": False, "legend.fontsize": 8.5,
        "axes.prop_cycle": cycler(color=list(COLORS.values())),
    })


def _save(fig, name):
    FIG_DIR.mkdir(exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png")
    return fig


def _model_color(name, i):
    return MODEL_COLORS.get(name, list(COLORS.values())[i % len(COLORS)])


def _map_axes(ax, extent, title):
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect(MAP_ASPECT)
    ax.grid(False)
    ax.set(xlabel="Longitude", ylabel="Latitude", title=title)


def _overlay_city(ax, extent, landmarks=True, street_lines=False):
    poly = np.array(MANHATTAN_POLY + [MANHATTAN_POLY[0]])
    ax.plot(poly[:, 0], poly[:, 1], color=INK["primary"], lw=0.9)
    for name, (lo, la) in AIRPORTS.items():
        if extent[0] < lo < extent[1] and extent[2] < la < extent[3]:
            ax.plot(lo, la, "o", ms=8, mfc="none", mec=INK["primary"], mew=1.2)
            ax.annotate(name, (lo, la), xytext=(6, 4), textcoords="offset points",
                        fontsize=8.5, color=INK["primary"], fontweight="bold")
    if landmarks:
        for name, (lo, la) in LANDMARKS.items():
            if extent[0] < lo < extent[1] and extent[2] < la < extent[3]:
                ax.plot(lo, la, "s", ms=5, color=INK["primary"])
                ax.annotate(name.capitalize(), (lo, la), xytext=(5, -10), textcoords="offset points",
                            fontsize=8, color=INK["secondary"])
    if street_lines:
        for label, pt in [("14th St", ST14), ("59th St", ST59)]:
            v = to_grid(*pt)[1]
            lon, lat = from_grid(np.linspace(-3, 3, 2), np.full(2, v))
            ax.plot(lon, lat, color=INK["secondary"], lw=1, ls="--")
            ax.annotate(label, (lon[1], lat[1]), fontsize=8, color=INK["secondary"])


def hourly_profile(df):
    weekend = df.pickup_dt.dt.dayofweek >= 5
    hour = df.pickup_dt.dt.hour
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    shares = {}
    for mask, label, color in [(~weekend, "Mon-Fri", COLORS["blue"]), (weekend, "Sat-Sun", COLORS["orange"])]:
        shares[label] = 100 * hour[mask].value_counts(normalize=True).sort_index()
        ax.plot(shares[label].index, shares[label].values, color=color, marker="o", ms=4, label=label)
    wk, we = shares["Mon-Fri"], shares["Sat-Sun"]
    ax.annotate("Mon-Fri", (8, wk[8]), xytext=(0, 7), textcoords="offset points", ha="center",
                color=INK["secondary"], fontsize=8.5)
    ax.annotate("Sat-Sun", (1, we[1]), xytext=(7, 2), textcoords="offset points",
                color=INK["secondary"], fontsize=8.5)
    ax.annotate("16:00 dip\n(shift change)", (16, wk[16]), xytext=(13.2, wk[16] - 1.7),
                fontsize=8, color=INK["secondary"], arrowprops=dict(arrowstyle="-", color=INK["muted"]))
    ax.annotate("04:00-05:00 trough", (4, wk[4]), xytext=(6.4, wk[4] + 0.9), fontsize=8,
                color=INK["secondary"], arrowprops=dict(arrowstyle="-", color=INK["muted"]))
    ax.legend(loc="lower right")
    ax.set(xlabel="Pickup hour as recorded (labelled UTC)", ylabel="Share of trips (%)",
           xticks=range(0, 24, 2), xlim=(-0.5, 23.5),
           title="Trips by hour of day: the profile matches NYC local time, not UTC")
    return _save(fig, "eda_hourly_profile")


def target_distribution(df):
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.3))
    ax[0].hist(df.fare_amount, bins=np.arange(2.5, 80.5, 0.5), color=COLORS["blue"], histtype="stepfilled")
    ax[0].set(xlabel="Fare ($)", ylabel="Trips", title="(a) Fare distribution, $2.50-$80")
    ax[1].hist(df.fare_amount, bins=np.arange(2.5, 100.5, 0.5), color=COLORS["blue"], histtype="stepfilled")
    ax[1].set_yscale("log")
    for x, lab in [(TARIFF["jfk_flat_pre"], "$45"), (TARIFF["jfk_flat_post"], "$52")]:
        ax[1].axvline(x, color=INK["secondary"], ls=":", lw=1)
        ax[1].annotate(f"JFK flat {lab}", (x, ax[1].get_ylim()[1]), xytext=(2, -12),
                       textcoords="offset points", fontsize=8, color=INK["secondary"])
    ax[1].set(xlabel="Fare ($)", ylabel="Trips (log scale)", title="(b) Log scale: flat-fare spikes")
    return _save(fig, "eda_target")


def fare_vs_distance(df):
    post = df.post_policy.to_numpy() > 0
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4), sharey=True)
    km_grid = np.linspace(0, 30, 100)
    for ax, mask, title, p in [(axes[0], ~post, "(a) Before Sep 4, 2012", False),
                               (axes[1], post, "(b) From Sep 4, 2012", True)]:
        hb = ax.hexbin(df.km[mask], df.fare_amount[mask], gridsize=(90, 60), extent=(0, 30, 0, 100),
                       bins="log", cmap=SEQ_SOLID, mincnt=1, linewidths=0)
        ax.plot(km_grid, tariff_lower_bound(km_grid, np.full_like(km_grid, p, dtype=bool)),
                color=INK["primary"], lw=1.2, ls="--")
        flat = TARIFF["jfk_flat_post" if p else "jfk_flat_pre"]
        ax.axhline(flat, color=COLORS["orange"], lw=1.2, ls=":")
        ax.annotate(f"JFK flat fare ${flat:.0f}", (0.5, flat + 1.5), fontsize=8, color=INK["secondary"])
        ax.annotate("tariff lower bound", (22, tariff_lower_bound(22, p) - 7), fontsize=8,
                    color=INK["secondary"])
        ax.set(xlabel="Straight-line distance (km)", title=title, xlim=(0, 30), ylim=(0, 100))
    axes[0].set_ylabel("Fare ($)")
    fig.colorbar(hb, ax=axes, shrink=0.85, label="Trips per cell (log)")
    return _save(fig, "eda_fare_vs_distance")


def temporal_patterns(df):
    m = df.km >= 1
    rate = (df.fare_amount / df.km)[m]
    dt = df.pickup_dt[m]
    monthly = rate.groupby(dt.dt.to_period("M")).median()
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 3.6), gridspec_kw=dict(width_ratios=[1.35, 1]))
    ax[0].plot(monthly.index.to_timestamp(), monthly.values, color=COLORS["blue"])
    ax[0].axvline(POLICY_DATE, color=INK["secondary"], ls=":", lw=1.2)
    ax[0].annotate(" Sep 4, 2012 fare change", (POLICY_DATE, monthly.max()), fontsize=8,
                   color=INK["secondary"], va="top")
    ax[0].set(ylabel="Median fare per km ($/km)", title="(a) Monthly median fare per km (trips >= 1 km)")
    heat = rate.groupby([dt.dt.dayofweek, dt.dt.hour]).median().unstack()
    im = ax[1].imshow(heat.values, aspect="auto", cmap=SEQ_SOLID)
    ax[1].set_yticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    ax[1].set_xticks(range(0, 24, 3), [f"{h:02d}" for h in range(0, 24, 3)])
    ax[1].grid(False)
    ax[1].set(xlabel="Hour of day", title="(b) Median fare per km by weekday and hour")
    fig.colorbar(im, ax=ax[1], label="$/km")
    return _save(fig, "eda_temporal")


def spatial_density(df):
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 5.8))
    for a, extent, bins, title, lines in [
            (ax[0], NYC_EXTENT, (360, 300), "(a) Pickup density, study area", False),
            (ax[1], MANHATTAN_EXTENT, (220, 240), "(b) Manhattan: polygon and Midtown bounds", True)]:
        a.hist2d(df.pickup_longitude, df.pickup_latitude, bins=bins,
                 range=[extent[:2], extent[2:]], cmap=SEQ, norm=LogNorm())
        _overlay_city(a, extent, street_lines=lines)
        _map_axes(a, extent, title)
    return _save(fig, "eda_spatial_density")


def _cell_stat(lon, lat, values, extent, nx, ny, min_n, stat="median"):
    xb = np.linspace(extent[0], extent[1], nx + 1)
    yb = np.linspace(extent[2], extent[3], ny + 1)
    ix = np.digitize(lon, xb) - 1
    iy = np.digitize(lat, yb) - 1
    ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    g = pd.DataFrame({"ix": ix[ok], "iy": iy[ok], "v": np.asarray(values)[ok]}).groupby(["ix", "iy"]).v
    agg = g.agg([stat, "size"])
    M = np.full((nx, ny), np.nan)
    keep = agg[agg["size"] >= min_n]
    M[keep.index.get_level_values(0), keep.index.get_level_values(1)] = keep[stat].to_numpy()
    return xb, yb, M


def rate_map(df):
    m = (df.km >= 1).to_numpy()
    rate = (df.fare_amount / df.km).to_numpy()[m]
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 5.6))
    for a, end, title in [(ax[0], "pickup", "(a) By pickup cell"), (ax[1], "dropoff", "(b) By dropoff cell")]:
        xb, yb, M = _cell_stat(df[f"{end}_longitude"].to_numpy()[m], df[f"{end}_latitude"].to_numpy()[m],
                               rate, CORE_EXTENT, 60, 56, 20)
        im = a.pcolormesh(xb, yb, M.T, cmap=SEQ_SOLID, vmin=1.5, vmax=4.0, shading="flat")
        _overlay_city(a, CORE_EXTENT, landmarks=False)
        _map_axes(a, CORE_EXTENT, title)
    fig.suptitle("Median fare per km (trips >= 1 km; cells with >= 20 trips)", x=0.06, ha="left",
                 fontsize=11, color=INK["primary"])
    fig.colorbar(im, ax=ax, shrink=0.8, label="$/km")
    return _save(fig, "eda_rate_map")


def airport_fares(df):
    jfk = df.is_JFK.to_numpy() > 0
    jm = df.jfk_manhattan.to_numpy() > 0
    post = df.post_policy.to_numpy() > 0
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.3), sharey=True)
    bins = np.arange(0, 81, 1)
    for a, p, title in [(ax[0], False, "(a) JFK trips before Sep 4, 2012"),
                        (ax[1], True, "(b) JFK trips from Sep 4, 2012")]:
        sel = post == p
        a.hist(df.fare_amount[jm & sel], bins=bins, histtype="step", lw=2, color=COLORS["blue"],
               label=f"JFK-Manhattan (n={int((jm & sel).sum())})")
        a.hist(df.fare_amount[jfk & ~jm & sel], bins=bins, histtype="step", lw=2, color=COLORS["orange"],
               label=f"JFK-other (n={int((jfk & ~jm & sel).sum())})")
        flat = TARIFF["jfk_flat_post" if p else "jfk_flat_pre"]
        a.axvline(flat, color=INK["secondary"], ls=":", lw=1)
        a.annotate(f"flat fare ${flat:.0f}", (flat, 0.55 * a.get_ylim()[1]), xytext=(-4, 0),
                   textcoords="offset points", ha="right", fontsize=8, color=INK["secondary"])
        a.set(xlabel="Fare ($)", title=title, xlim=(0, 80))
        a.legend(loc="upper left")
    ax[0].set_ylabel("Trips")
    return _save(fig, "eda_airports")


def grid_frame(df, n=25000, seed=0):
    s = df.sample(min(n, len(df)), random_state=seed)
    fig, ax = plt.subplots(1, 2, figsize=(12, 5.4), gridspec_kw=dict(width_ratios=[1, 1.1]))
    for zone, color in SUBZONE_COLORS.items():
        z = s[s.pu_subzone == zone]
        ax[0].scatter(z.pickup_longitude, z.pickup_latitude, s=1.5, color=color, alpha=0.5,
                      rasterized=True, label=f"{zone} ({100 * (s.pu_subzone == zone).mean():.0f}%)")
    o = LANDMARKS["midtown"]
    for du, dv, lab in [(2.5, 0, "u (along streets)"), (0, 2.5, "v (along avenues)")]:
        lon, lat = from_grid(np.array([0, du]), np.array([0, dv]))
        ax[0].annotate("", xy=(lon[1], lat[1]), xytext=(lon[0], lat[0]),
                       arrowprops=dict(arrowstyle="-|>", color=INK["primary"], lw=1.4))
        ax[0].annotate(lab, (lon[1], lat[1]), xytext=(4, 2), textcoords="offset points",
                       fontsize=8, color=INK["primary"])
    _overlay_city(ax[0], MANHATTAN_EXTENT, landmarks=False, street_lines=True)
    _map_axes(ax[0], MANHATTAN_EXTENT, "(a) Pickup sub-zones and the 29-degree grid frame")
    ax[0].legend(loc="lower right", markerscale=6)
    hb = ax[1].hexbin(df.km, df.grid_km, gridsize=70, extent=(0, 20, 0, 28), bins="log",
                      cmap=SEQ_SOLID, mincnt=1, linewidths=0)
    x = np.array([0, 20])
    ax[1].plot(x, x, color=INK["primary"], lw=1, ls="--")
    ax[1].plot(x, np.sqrt(2) * x, color=INK["primary"], lw=1, ls=":")
    ax[1].annotate("grid = straight line", (13.5, 11.0), fontsize=8, color=INK["secondary"])
    ax[1].annotate("grid = sqrt(2) x straight line", (1.0, 19.5), fontsize=8, color=INK["secondary"])
    ax[1].set(xlabel="Straight-line distance (km)", ylabel="Grid (L1) distance (km)",
              title="(b) Grid distance vs straight-line distance", xlim=(0, 20), ylim=(0, 28))
    fig.colorbar(hb, ax=ax[1], label="Trips per cell (log)")
    return _save(fig, "fe_grid_frame")


def kmeans_zones(zones, df, extent=CORE_EXTENT, res=500):
    lon = np.linspace(extent[0], extent[1], res)
    lat = np.linspace(extent[2], extent[3], res)
    LO, LA = np.meshgrid(lon, lat)
    lab = zones.kmeans_.predict(np.column_stack(to_local_km(LO.ravel(), LA.ravel()))).reshape(LO.shape)
    edge = np.zeros_like(lab, dtype=bool)
    edge[:, 1:] |= lab[:, 1:] != lab[:, :-1]
    edge[1:, :] |= lab[1:, :] != lab[:-1, :]
    fig, ax = plt.subplots(figsize=(7, 6.4))
    ax.hist2d(df.pickup_longitude, df.pickup_latitude, bins=(300, 280),
              range=[extent[:2], extent[2:]], cmap=SEQ, norm=LogNorm())
    ax.contour(LO, LA, edge.astype(float), levels=[0.5], colors=INK["secondary"], linewidths=0.6)
    cx, cy = zones.kmeans_.cluster_centers_.T
    clon = LANDMARKS["midtown"][0] + cx / (111.320 * np.cos(np.radians(LANDMARKS["midtown"][1])))
    clat = LANDMARKS["midtown"][1] + cy / 110.574
    for i, (a, b) in enumerate(zip(clon, clat)):
        if extent[0] < a < extent[1] and extent[2] < b < extent[3]:
            ax.annotate(str(i), (a, b), fontsize=7.5, ha="center", va="center", color=INK["primary"],
                        fontweight="bold")
    _overlay_city(ax, extent, landmarks=False)
    _map_axes(ax, extent, f"KMeans zones (k={zones.n_zones}) fit on training pickups and dropoffs")
    return _save(fig, "fe_kmeans_zones")


def ladder(ladder_df, col="val_RMSE"):
    d = ladder_df.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(d) + 1))
    ax.barh(range(len(d)), d[col], color=COLORS["blue"], height=0.62)
    for i, v in enumerate(d[col]):
        ax.annotate(f"{v:.3f}", (v, i), xytext=(4, 0), textcoords="offset points", va="center",
                    fontsize=8.5, color=INK["primary"])
    ax.set_yticks(range(len(d)), d.index)
    ax.grid(axis="y", visible=False)
    ax.set(xlabel="Validation RMSE ($)", xlim=(0, d[col].max() * 1.12),
           title="OLS feature ladder: each rung adds a block of engineered features")
    return _save(fig, "ols_feature_ladder")


def coefficients(tab, top=None):
    t = tab.drop(index="const").copy()
    t = t.reindex(t.per_SD.abs().sort_values().index)
    if top:
        t = t.iloc[-top:]
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(t) + 1))
    y = np.arange(len(t))
    ax.errorbar(t.per_SD, y, xerr=[t.per_SD - t.per_SD_low, t.per_SD_high - t.per_SD], fmt="o",
                color=COLORS["blue"], ms=5, capsize=2, lw=1.2)
    ax.axvline(0, color=INK["axis"], lw=1)
    ax.set_yticks(y, t.index)
    ax.grid(axis="y", visible=False)
    ax.set(xlabel="Effect of a one-SD increase on fare ($), 95% CI (HC3)",
           title="OLS on the proposal's generic features")
    return _save(fig, "ols_coefficients")


def pred_vs_actual(y, preds, name="diag_pred_vs_actual"):
    k = len(preds)
    fig, ax = plt.subplots(1, k, figsize=(3.6 * k, 3.6), sharey=True)
    ax = np.atleast_1d(ax)
    for a, (m, p) in zip(ax, preds.items()):
        a.hexbin(y, p, gridsize=70, extent=(0, 80, 0, 80), bins="log", cmap=SEQ_SOLID, mincnt=1, linewidths=0)
        a.plot([0, 80], [0, 80], color=INK["primary"], lw=1, ls="--")
        rmse = np.sqrt(np.mean((np.asarray(p) - np.asarray(y)) ** 2))
        a.set(xlabel="Actual fare ($)", title=f"{m}\nRMSE {rmse:.2f}", xlim=(0, 80), ylim=(0, 80))
        a.set_aspect("equal")
    ax[0].set_ylabel("Predicted fare ($)")
    return _save(fig, name)


def bias_over_time_and_hour(X, y, preds, name="diag_bias_time_hour"):
    y = np.asarray(y, dtype=float)
    month = X.pickup_dt.dt.to_period("M").dt.to_timestamp().to_numpy()
    hour = X.hour.to_numpy()
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 3.6), gridspec_kw=dict(width_ratios=[1.5, 1]))
    for i, (m, p) in enumerate(preds.items()):
        r = pd.Series(np.asarray(p) - y)
        c = _model_color(m, i)
        bm = r.groupby(month).mean()
        ax[0].plot(bm.index, bm.values, color=c, lw=1.5, label=m)
        bh = r.groupby(hour).mean()
        ax[1].plot(bh.index, bh.values, color=c, lw=2, marker="o", ms=3.5, label=m)
    for a in ax:
        a.axhline(0, color=INK["primary"], lw=0.8)
    if month.min() < np.datetime64(POLICY_DATE) < month.max():
        ax[0].axvline(POLICY_DATE, color=INK["secondary"], ls=":", lw=1.2)
    ax[0].set(ylabel="Mean (predicted - actual), $", title="(a) Monthly bias")
    ax[1].set(xlabel="Hour of day", xticks=range(0, 24, 3), title="(b) Bias by pickup hour")
    ax[0].legend(ncol=2, loc="lower left")
    return _save(fig, name)


def residual_maps(X, y, preds, name="diag_residual_maps", extent=CORE_EXTENT, vmax=6):
    k = len(preds)
    fig, ax = plt.subplots(1, k, figsize=(5.4 * k, 5.2))
    ax = np.atleast_1d(ax)
    r_all = {m: np.asarray(p) - np.asarray(y) for m, p in preds.items()}
    for a, (m, r) in zip(ax, r_all.items()):
        xb, yb, M = _cell_stat(X.dropoff_longitude.to_numpy(), X.dropoff_latitude.to_numpy(), r,
                               extent, 60, 56, 5, stat="mean")
        im = a.pcolormesh(xb, yb, M.T, cmap=DIV, vmin=-vmax, vmax=vmax, shading="flat")
        _overlay_city(a, extent, landmarks=False)
        _map_axes(a, extent, m)
    fig.suptitle("Mean test bias by dropoff cell (cells with >= 5 trips)", x=0.06, ha="left",
                 fontsize=11, color=INK["primary"])
    fig.colorbar(im, ax=ax, shrink=0.8, label="Mean (predicted - actual), $  (red = over-predicts)")
    return _save(fig, name)


def segment_bars(seg, models, segments, stat="MAE", name="diag_segments"):
    d = seg.loc[segments]
    k = len(models)
    h = 0.8 / k
    fig, ax = plt.subplots(figsize=(8.5, 0.5 * len(segments) + 1.2))
    y = np.arange(len(segments))[::-1]
    for i, m in enumerate(models):
        ax.barh(y + (k - 1) / 2 * h - i * h, d[(m, stat)], height=h * 0.9, color=_model_color(m, i), label=m)
    ax.set_yticks(y, [f"{s} (n={d.loc[s, 'n']:,})" for s in segments])
    ax.grid(axis="y", visible=False)
    ax.axvline(0, color=INK["axis"], lw=1)
    ax.set(xlabel=f"{stat} ($)", title=f"Test {stat} by segment")
    ax.legend(loc="lower right")
    return _save(fig, name)


def time_extrapolation(curves, train_range, name="diag_time_extrapolation"):
    """curves: DataFrame with columns frac_year, trip, model, pred."""
    trips = curves.trip.unique()
    fig, ax = plt.subplots(1, len(trips), figsize=(4.2 * len(trips), 3.4), sharex=True)
    ax = np.atleast_1d(ax)
    for a, t in zip(ax, trips):
        c = curves[curves.trip == t]
        for i, (m, g) in enumerate(c.groupby("model", sort=False)):
            a.plot(g.frac_year, g.pred, color=_model_color(m, i), label=m)
        a.axvspan(*train_range, color=INK["grid"], alpha=0.5, lw=0)
        a.axvline(POLICY_DATE.year + (POLICY_DATE.dayofyear - 1) / 365.25, color=INK["secondary"], ls=":", lw=1)
        a.set(xlabel="Pickup time (year)", title=t)
    ax[0].set_ylabel("Predicted fare ($)")
    ax[0].legend(loc="upper left")
    return _save(fig, name)


def correlation_heatmap(corr, name="eda_correlations"):
    fig, ax = plt.subplots(figsize=(7.2, 6))
    im = ax.imshow(corr.values, cmap=DIV, vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=60, ha="right")
    ax.set_yticks(range(len(corr)), corr.index)
    for i in range(len(corr)):
        for j in range(len(corr)):
            v = corr.values[i, j]
            ax.annotate(f"{v:.2f}", (j, i), ha="center", va="center", fontsize=7,
                        color="#ffffff" if abs(v) > 0.6 else INK["primary"])
    ax.grid(False)
    ax.set_title("Pearson correlations: generic inputs and fare")
    fig.colorbar(im, ax=ax, shrink=0.8)
    return _save(fig, name)


def mlp_curves(runs, name="mlp_training_curves"):
    """runs: name -> fitted Pipeline whose last step is an MLPRegressor with early stopping."""
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.3))
    for i, (m, pipe) in enumerate(runs.items()):
        est = pipe[-1]
        c = _model_color(m, i)
        ax[0].plot(np.arange(1, len(est.loss_curve_) + 1), est.loss_curve_, color=c, label=m)
        ax[1].plot(np.arange(1, len(est.validation_scores_) + 1), est.validation_scores_, color=c, label=m)
    ax[0].set(xlabel="Epoch", ylabel="Training loss (squared error / 2 + L2)", yscale="log",
              title="(a) Training loss")
    ax[1].set(xlabel="Epoch", ylabel="R² on internal 10% hold-out", title="(b) Early-stopping score")
    ax[0].legend()
    return _save(fig, name)


def ridge_path(grid, name="ridge_zone_path"):
    """grid: rows (split, n_zones, alpha, val_RMSE, outer_MAE). Circles mark each split's selection."""
    ks = sorted(grid.n_zones.unique())
    shades = SEQ_BLUE[-len(ks):]
    pos = sorted(a for a in grid.alpha.unique() if a > 0)
    zero_at = pos[0] / 3
    x = lambda a: np.where(np.asarray(a) > 0, a, zero_at)
    panels = [("random", "val_RMSE", "(a) Random split: validation RMSE ($)"),
              ("temporal", "val_RMSE", "(b) Temporal split: validation RMSE ($)"),
              ("random", "outer_MAE", "(c) Random split: outer-borough validation MAE ($)")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
    for ax, (split, col, title) in zip(axes, panels):
        g = grid[grid.split == split]
        for k, c in zip(ks, shades):
            d = g[g.n_zones == k].sort_values("alpha")
            ax.plot(x(d.alpha), d[col], color=c, marker="o", ms=4, lw=1.6, label=f"k = {k}")
        best = g.loc[g.val_RMSE.idxmin()]
        ax.plot(x([best.alpha]), [best[col]], marker="o", ms=11, mfc="none", mec=INK["primary"], mew=1.4, ls="none")
        ax.set_xscale("log")
        ticks = [zero_at] + pos
        ax.set_xticks(ticks, ["0"] + [f"{a:g}" if np.log10(a) % 1 == 0 else "" for a in pos])
        ax.minorticks_off()
        ax.set(xlabel="Ridge penalty α on the zone dummies", title=title)
    axes[0].legend(ncol=2)
    return _save(fig, name)


def search_results(search, reruns, name="mlp_search"):
    """search: one row per (split, config) at seed 42; reruns: (split, config, seed) rows for the top configs."""
    feat_color = {"GENERIC": MODEL_COLORS["MLP (generic)"], "ENGINEERED": MODEL_COLORS["MLP (engineered)"]}
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
    for i, (ax, split) in enumerate(zip(axes, ["random", "temporal"])):
        d = search[search.split == split].sort_values("val_RMSE").reset_index(drop=True)
        for f, c in feat_color.items():
            m = (d.features == f).to_numpy()
            ax.scatter(np.flatnonzero(m) + 1, d.val_RMSE[m], color=c, s=24, zorder=3, label=f"{f.lower()} features")
        rank = {cfg: j + 1 for j, cfg in enumerate(d.config)}
        r = reruns[reruns.split == split].groupby("config").val_RMSE.agg(["mean", "std"])
        ax.errorbar([rank[c] for c in r.index], r["mean"], yerr=r["std"], fmt="D", ms=4, color=INK["primary"],
                    mfc="white", elinewidth=1.2, capsize=3, zorder=4, label="top 3: mean ± SD of 5 seeds")
        ax.set(xlabel="Configuration, ranked by validation RMSE (seed 42)", ylabel="Validation RMSE ($)",
               title=f"({'ab'[i]}) {split.capitalize()} split")
    axes[0].legend()
    return _save(fig, name)


REPORT_LABELS = {"OLS (generic)": "OLS, proposal features", "OLS (domain)": "OLS + airport & fare-change flags",
                 "OLS (engineered)": "OLS, engineered features", "MLP (generic)": "MLP, proposal features",
                 "MLP (engineered)": "MLP, engineered features"}
REPORT_RC = {"font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 7,
             "ytick.labelsize": 7, "legend.fontsize": 7, "lines.linewidth": 1.4}


def data_distributions(X, km_max=30, fare_max=80, name="fig_data_distributions"):
    """Share of cleaned trips by straight-line distance and by fare, medians marked."""
    panels = [(X.km.to_numpy(), np.arange(0, km_max + 0.5, 0.5), "Trip distance (km, straight line)", "km",
               "(a) Trip distance"),
              (X.fare_amount.to_numpy(), np.arange(0, fare_max + 1, 1), "Fare ($)", "$", "(b) Fare")]
    with plt.rc_context(REPORT_RC):
        fig, axes = plt.subplots(1, 2, figsize=(7.0, 1.7))
        for ax, (v, bins, xlabel, unit, title) in zip(axes, panels):
            h, _, _ = ax.hist(v, bins=bins, weights=np.full(len(v), 100 / len(v)), color=COLORS["blue"],
                              edgecolor=INK["surface"], linewidth=0.3)
            med = np.median(v)
            ax.axvline(med, color=INK["primary"], lw=0.9, ls="--")
            label = f"median {med:.1f} km" if unit == "km" else f"median ${med:.2f}"
            ax.annotate(label, (med, h.max() * 0.92), xytext=(4, 0), textcoords="offset points",
                        color=INK["primary"], va="center")
            ax.grid(axis="x", visible=False)
            ax.set(xlabel=xlabel, ylabel="Share of trips (%)", title=title, xlim=(bins[0], bins[-1]))
        i = np.searchsorted(panels[1][1], 57.33) - 1
        axes[1].annotate("JFK–Manhattan\nflat fare", (57.5, h[i]), xytext=(57.5, h.max() * 0.45),
                         ha="center", color=INK["secondary"],
                         arrowprops=dict(arrowstyle="-", color=INK["secondary"], lw=0.8))
        fig.tight_layout(w_pad=2)
    return _save(fig, name)


SHORT_LABELS = {"OLS (generic)": "OLS\nproposal", "OLS (domain)": "OLS + airport,\nfare flags",
                "OLS (engineered)": "OLS\nengineered", "MLP (generic)": "MLP\nproposal",
                "MLP (engineered)": "MLP\nengineered"}


def main_results(overall, monthly, seg_gain, seg_n, name="fig_main_results"):
    """(a) test RMSE by model and split; (b) monthly mean bias; (c) segment RMSE reduction vs. proposal OLS.

    overall: model x {random, temporal}; monthly: month x model, drawn separately before and after
    the fare change; seg_gain: segment x model (%); seg_n: segment -> test trips.
    """
    models = list(overall.index)
    with plt.rc_context(REPORT_RC):
        fig = plt.figure(figsize=(7.1, 2.3))
        gs = fig.add_gridspec(1, 3, width_ratios=[0.9, 1.3, 1.25], wspace=0.38)
        ax = [fig.add_subplot(g) for g in gs]

        y = np.arange(len(models))[::-1]
        for yi, m in zip(y, models):
            c = MODEL_COLORS[m]
            ax[0].plot(overall.loc[m], [yi, yi], color=INK["axis"], lw=1, zorder=1)
            ax[0].scatter(overall.loc[m, "random"], yi, s=30, color=c, zorder=3)
            ax[0].scatter(overall.loc[m, "temporal"], yi, s=30, facecolor=INK["surface"], edgecolor=c, lw=1.4, zorder=3)
        ax[0].set_yticks(y, [SHORT_LABELS[m] for m in models])
        ax[0].set_ylim(-0.6, len(models) - 0.4)
        ax[0].grid(axis="y", visible=False)
        ax[0].scatter([], [], s=30, color=INK["secondary"], label="random split")
        ax[0].scatter([], [], s=30, facecolor=INK["surface"], edgecolor=INK["secondary"], lw=1.4,
                      label="temporal split")
        ax[0].legend(loc="lower right", handletextpad=0.1, borderaxespad=0.1)
        ax[0].set(xlabel="Test RMSE ($)", title="(a) Overall error")

        pre = monthly.index < POLICY_DATE
        for m in [m for m in models if m != "OLS (domain)"]:
            for part in (pre, ~pre):
                ax[1].plot(monthly.index[part], monthly.loc[part, m], color=MODEL_COLORS[m], lw=1.3)
        ax[1].axhline(0, color=INK["axis"], lw=0.9)
        ax[1].axvline(POLICY_DATE, color=INK["secondary"], ls=":", lw=1)
        ax[1].annotate("Sep 2012\nfare increase", (POLICY_DATE, ax[1].get_ylim()[1]), xytext=(3, -2),
                       textcoords="offset points", va="top", color=INK["secondary"])
        ax[1].set(xlabel="Pickup month", ylabel="Mean bias: predicted − actual ($)",
                  title="(b) Bias over calendar time")

        segs = list(seg_gain.index)
        bar_models = [m for m in models if m != "OLS (generic)"]
        w = 0.8 / len(bar_models)
        x = np.arange(len(segs))
        for i, m in enumerate(bar_models):
            ax[2].bar(x - 0.4 + (i + 0.5) * w, seg_gain[m], width=w * 0.88, color=MODEL_COLORS[m])
        ax[2].axhline(0, color=INK["primary"], lw=0.9)
        ax[2].set_xticks(x, [f"{s}\n({seg_n[s]:,})" for s in segs])
        ax[2].grid(axis="x", visible=False)
        ax[2].set(ylabel="RMSE cut vs. proposal OLS (%)", title="(c) Gain by trip type")

        handles = [plt.Line2D([], [], color=MODEL_COLORS[m], lw=5) for m in models]
        fig.legend(handles, [SHORT_LABELS[m].replace("\n", " ") for m in models], loc="lower center",
                   ncol=len(models), bbox_to_anchor=(0.5, 0.0), handlelength=1.2, columnspacing=1.6)
        fig.subplots_adjust(bottom=0.33, left=0.1, right=0.995, top=0.9)
    return _save(fig, name)


def report_residual_maps(X, y, preds, name="fig_residual_maps", extent=CORE_EXTENT, vmax=6):
    """Mean test bias by dropoff cell, sized for print and without coordinate axes."""
    k = len(preds)
    with plt.rc_context(REPORT_RC):
        fig, axes = plt.subplots(1, k, figsize=(1.35 * k + 0.75, 1.7))
        for ax, (m, p) in zip(np.atleast_1d(axes), preds.items()):
            r = np.asarray(p) - np.asarray(y)
            xb, yb, M = _cell_stat(X.dropoff_longitude.to_numpy(), X.dropoff_latitude.to_numpy(), r,
                                   extent, 60, 56, 5, stat="mean")
            im = ax.pcolormesh(xb, yb, M.T, cmap=DIV, vmin=-vmax, vmax=vmax, shading="flat")
            poly = np.array(MANHATTAN_POLY + [MANHATTAN_POLY[0]])
            ax.plot(poly[:, 0], poly[:, 1], color=INK["primary"], lw=0.8)
            for code in ["LGA", "JFK"]:
                lo, la = AIRPORTS[code]
                ax.plot(lo, la, "o", ms=5, mfc="none", mec=INK["primary"], mew=1)
                ax.annotate(code, (lo, la), xytext=(0, 5), textcoords="offset points", ha="center",
                            color=INK["primary"], fontweight="bold")
            _map_axes(ax, extent, SHORT_LABELS[m].replace("\n", " "))
            ax.set(xticks=[], yticks=[], xlabel="", ylabel="")
            for spine in ax.spines.values():
                spine.set_visible(False)
        fig.colorbar(im, ax=axes, shrink=0.9, pad=0.02, label="Mean bias ($)\nred = over-predicts")
    return _save(fig, name)


SPLIT_STYLE = {"random": dict(color=COLORS["blue"], filled=True), "temporal": dict(color=COLORS["orange"], filled=False)}


def _split_marker(ax, x, y, split, s=30, **kw):
    st = SPLIT_STYLE[split]
    face = st["color"] if st["filled"] else INK["surface"]
    return ax.scatter(x, y, s=s, facecolor=face, edgecolor=st["color"], lw=1.4, zorder=3, **kw)


def stage_deltas(stages, delta=0.01, xlim=(-0.08, 0.16), name="mlp_stages"):
    """Validation RMSE of each variant minus its stage incumbent on the same seeds, mean ± SD.

    stages: rows (stage, split, variant, seed, val_RMSE, incumbent), incumbent True on the rows
    of each stage's incumbent. Values beyond xlim are drawn at the edge with their value.
    """
    rows = []
    for (stage, split), g in stages.groupby(["stage", "split"], sort=False):
        inc = g[g.incumbent].set_index("seed").val_RMSE
        for v, gv in g[~g.incumbent].groupby("variant", sort=False):
            d = gv.set_index("seed").val_RMSE - inc
            rows.append(dict(stage=stage, split=split, variant=v, mean=d.mean(skipna=False), sd=d.std()))
    d = pd.DataFrame(rows)
    ypos, ticks, y = {}, [], 0
    for stage in reversed(list(dict.fromkeys(d.stage))):
        for v in reversed(list(dict.fromkeys(d[d.stage == stage].variant))):
            ypos[stage, v] = y
            ticks.append((y, v))
            y += 1
        ticks.append((y, None))
        ypos[stage, None] = y
        y += 1.2
    fig, ax = plt.subplots(figsize=(6.4, 0.3 * y + 0.8))
    ax.axvspan(-delta, delta, color=INK["grid"], alpha=0.7, lw=0, zorder=0)
    ax.axvline(0, color=INK["secondary"], lw=0.9, zorder=1)
    for r in d.itertuples():
        yy = ypos[r.stage, r.variant] + (0.2 if r.split == "random" else -0.2)
        if np.isnan(r.mean):
            ax.annotate("diverged", (xlim[1], yy), xytext=(-2, 0), textcoords="offset points", ha="right",
                        va="center", fontsize=7.5, color=INK["secondary"])
            continue
        x = float(np.clip(r.mean, *xlim))
        if x != r.mean:
            ax.annotate(f"{r.mean:+.2f}", (x, yy), xytext=(-8 if x > 0 else 8, 0), textcoords="offset points",
                        ha="right" if x > 0 else "left", va="center", fontsize=7.5, color=INK["secondary"])
        else:
            ax.errorbar(x, yy, xerr=r.sd, color=SPLIT_STYLE[r.split]["color"], lw=1, capsize=2, zorder=2)
        _split_marker(ax, x, yy, r.split, marker="o" if x == r.mean else ">" if x > 0 else "<")
    for (stage, v), yy in ypos.items():
        if v is None:
            ax.annotate(stage, (0, yy - 0.2), xycoords=("axes fraction", "data"), xytext=(-4, 0),
                        textcoords="offset points", ha="right", fontweight="bold", color=INK["primary"], fontsize=8.5)
    ax.set_yticks([t for t, v in ticks if v], [v for _, v in ticks if v])
    ax.set_ylim(-0.7, y - 0.8)
    ax.set_xlim(*xlim)
    ax.grid(axis="y", visible=False)
    for split in SPLIT_STYLE:
        _split_marker(ax, [], [], split, label=f"{split} split")
    ax.legend(loc="lower right")
    ax.set(xlabel=f"Validation RMSE minus the stage's incumbent (\\$); shaded: ±\\${delta:.2f}",
           title="Each change, against the configuration it would replace")
    return _save(fig, name)


def lr_batch_grid(grid, name="mlp_lr_batch"):
    """grid: rows (split, lr, batch_size, seed, val_RMSE) of the learning-rate x batch-size stage."""
    splits = list(dict.fromkeys(grid.split))
    fig, axes = plt.subplots(1, len(splits), figsize=(4.8 * len(splits), 2.9))
    fig.subplots_adjust(wspace=0.55)
    for i, (ax, split) in enumerate(zip(np.atleast_1d(axes), splits)):
        m = grid[grid.split == split].pivot_table(index="batch_size", columns="lr", values="val_RMSE", aggfunc="mean")
        v = m.to_numpy()
        im = ax.imshow(v, cmap=SEQ_SOLID, aspect="auto")
        lo, hi = np.nanmin(v), np.nanmax(v)
        for (r, c), val in np.ndenumerate(v):
            dark = (val - lo) / (hi - lo + 1e-12) > 0.55
            ax.text(c, r, f"{val:.3f}", ha="center", va="center", fontsize=8.5,
                    color=INK["surface"] if dark else INK["primary"], fontweight="bold" if val == lo else "normal")
        ax.set_xticks(range(v.shape[1]), [f"{x:g}" for x in m.columns])
        ax.set_yticks(range(v.shape[0]), [str(b) for b in m.index])
        ax.grid(False)
        ax.set(xlabel="Adam learning rate", ylabel="Batch size", title=f"({'ab'[i]}) {split.capitalize()} split")
        fig.colorbar(im, ax=ax, shrink=0.85, label="Mean validation RMSE ($)")
    return _save(fig, name)


def solver_curves(nets, name="mlp_solver_curves"):
    """nets: split -> {solver label: network from tuning.train_mlp}; validation RMSE over training time."""
    fig, axes = plt.subplots(1, len(nets), figsize=(4.6 * len(nets), 3.0))
    for i, (ax, (split, d)) in enumerate(zip(np.atleast_1d(axes), nets.items())):
        lo = min(min(n.val_curve_) for n in d.values())
        for j, (label, net) in enumerate(d.items()):
            c = list(COLORS.values())[j]
            k = net.best_epoch_ - 1
            ax.plot(net.time_curve_, net.val_curve_, color=c, lw=1.6, label=label)
            ax.scatter(net.time_curve_[k], net.val_curve_[k], s=30, color=c, edgecolor=INK["surface"], lw=1.5, zorder=3)
        ax.set_ylim(lo - 0.04, lo + 0.5)
        ax.set(xlabel="Training time (s, one worker)", ylabel="Validation RMSE ($)",
               title=f"({'ab'[i]}) {split.capitalize()} split")
    np.atleast_1d(axes)[0].legend()
    return _save(fig, name)


def bagging_curve(curves, single, name="mlp_bagging"):
    """curves: rows (split, method, B, val_RMSE) for the average of the first B members;
    single: split -> mean validation RMSE of one member."""
    splits = list(dict.fromkeys(curves.split))
    fig, axes = plt.subplots(1, len(splits), figsize=(4.3 * len(splits), 2.9))
    for i, (ax, split) in enumerate(zip(np.atleast_1d(axes), splits)):
        g = curves[curves.split == split]
        for j, (method, gm) in enumerate(g.groupby("method", sort=False)):
            ax.plot(gm.B, gm.val_RMSE, color=list(COLORS.values())[j], lw=1.6, marker="o", ms=4, label=method)
        ax.axhline(single[split], color=INK["secondary"], ls="--", lw=1)
        ax.annotate("one network (mean)", (g.B.max(), single[split]), xytext=(0, 3), textcoords="offset points",
                    ha="right", va="bottom", fontsize=8, color=INK["secondary"])
        ax.set_xticks(sorted(g.B.unique()))
        ax.set(xlabel="Networks averaged (B)", ylabel="Validation RMSE ($)",
               title=f"({'ab'[i]}) {split.capitalize()} split")
    np.atleast_1d(axes)[0].legend()
    return _save(fig, name)
