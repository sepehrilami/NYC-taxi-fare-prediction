"""Constants shared by the pipeline: paths, NYC geography, tariff, plotting palette."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "archive.zip"
FIG_DIR = ROOT / "figures"
RESULTS_DIR = ROOT / "results"

SEED = 42

# Study area: NYC five boroughs plus Newark airport.
BBOX = dict(lon=(-74.3, -73.7), lat=(40.5, 41.0))

AIRPORTS = {"JFK": (-73.7781, 40.6413), "LGA": (-73.8740, 40.7769),
            "EWR": (-74.1745, 40.6895)}
AIRPORT_RADIUS_KM = 2.0

# Central business districts: Times Square (Midtown) and Wall Street (Lower Manhattan).
LANDMARKS = {"midtown": (-73.9855, 40.7580), "downtown": (-74.0090, 40.7060)}

# TLC fare change effective Sep 4, 2012: $0.40 -> $0.50 per 1/5 mile, JFK flat fare $45 -> $52.
POLICY_DATE = pd.Timestamp("2012-09-04")
TARIFF = dict(base=2.50, per_mile_pre=2.00, per_mile_post=2.50,
              jfk_flat_pre=45.0, jfk_flat_post=52.0)
KM_PER_MILE = 1.609344

# Manhattan's street grid is rotated about 29 degrees clockwise from true north.
GRID_ANGLE_DEG = 29.0
GRID_ORIGIN = LANDMARKS["midtown"]

# Fifth Avenue at 14th St and at 59th St: street lines that bound Midtown on the grid axis.
ST14 = (-73.9936, 40.7364)
ST59 = (-73.9730, 40.7644)

# Approximate Manhattan shoreline (lon, lat), clockwise from the Battery. Resolution is
# a few hundred metres; validated visually against the pickup density map.
MANHATTAN_POLY = [
    (-74.0190, 40.7005), (-74.0195, 40.7110), (-74.0145, 40.7260), (-74.0110, 40.7420),
    (-74.0020, 40.7610), (-73.9940, 40.7720), (-73.9780, 40.7990), (-73.9620, 40.8195),
    (-73.9520, 40.8510), (-73.9330, 40.8720), (-73.9230, 40.8790), (-73.9100, 40.8740),
    (-73.9270, 40.8460), (-73.9335, 40.8285), (-73.9330, 40.8125), (-73.9280, 40.8020),
    (-73.9300, 40.7950), (-73.9430, 40.7820), (-73.9590, 40.7575), (-73.9675, 40.7490),
    (-73.9745, 40.7330), (-73.9755, 40.7180), (-73.9785, 40.7110), (-73.9970, 40.7060),
    (-74.0130, 40.7005),
]

# Plot palette (light mode): categorical slots in fixed order, blue sequential ramp,
# blue <-> red diverging with a neutral gray midpoint.
COLORS = dict(blue="#2a78d6", orange="#eb6834", aqua="#1baf7a", yellow="#eda100",
              magenta="#e87ba4", green="#008300", violet="#6250d6", red="#e34948")
MODEL_COLORS = {"OLS (generic)": COLORS["blue"], "MLP (generic)": COLORS["orange"],
                "OLS (domain)": COLORS["aqua"], "OLS (engineered)": COLORS["yellow"],
                "MLP (engineered)": COLORS["magenta"], "OLS (engineered, ridge zones)": COLORS["green"],
                "MLP (tuned)": COLORS["violet"]}
SEQ_BLUE = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
DIVERGING = ["#104281", "#3987e5", "#b7d3f6", "#f0efec", "#f4b9b8", "#e34948", "#9e2121"]
INK = dict(primary="#0b0b0b", secondary="#52514e", muted="#898781",
           grid="#e1e0d9", axis="#c3c2b7", surface="#fcfcfb")
