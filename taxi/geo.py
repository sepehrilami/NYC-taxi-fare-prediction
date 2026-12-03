"""Geometry on NYC coordinates: great-circle and grid distances, rotation, polygons."""
import numpy as np
from matplotlib.path import Path

from .config import GRID_ANGLE_DEG, GRID_ORIGIN, MANHATTAN_POLY

EARTH_RADIUS_KM = 6371.0
KM_PER_DEG_LAT = 110.574
KM_PER_DEG_LON_EQ = 111.320


def haversine_km(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = map(np.radians, [lon1, lat1, lon2, lat2])
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return EARTH_RADIUS_KM * 2 * np.arcsin(np.sqrt(a))


def bearing_deg(lon1, lat1, lon2, lat2):
    """Initial bearing from point 1 to point 2, degrees clockwise from north."""
    lon1, lat1, lon2, lat2 = map(np.radians, [lon1, lat1, lon2, lat2])
    dlon = lon2 - lon1
    x = np.sin(dlon) * np.cos(lat2)
    y = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(dlon)
    return np.degrees(np.arctan2(x, y)) % 360


def to_local_km(lon, lat, origin=GRID_ORIGIN):
    """Equirectangular projection to (east, north) km around `origin`; accurate at city scale."""
    lon0, lat0 = origin
    x = (np.asarray(lon) - lon0) * KM_PER_DEG_LON_EQ * np.cos(np.radians(lat0))
    y = (np.asarray(lat) - lat0) * KM_PER_DEG_LAT
    return x, y


def to_grid(lon, lat, angle_deg=GRID_ANGLE_DEG, origin=GRID_ORIGIN):
    """Coordinates aligned with Manhattan's street grid.

    v runs along the avenues (uptown positive), u runs along the streets (east positive).
    """
    x, y = to_local_km(lon, lat, origin)
    t = np.radians(angle_deg)
    u = x * np.cos(t) - y * np.sin(t)
    v = x * np.sin(t) + y * np.cos(t)
    return u, v


def from_grid(u, v, angle_deg=GRID_ANGLE_DEG, origin=GRID_ORIGIN):
    """Inverse of `to_grid`: street-grid coordinates (km) back to lon/lat."""
    t = np.radians(angle_deg)
    x = np.asarray(u) * np.cos(t) + np.asarray(v) * np.sin(t)
    y = -np.asarray(u) * np.sin(t) + np.asarray(v) * np.cos(t)
    lon0, lat0 = origin
    return (lon0 + x / (KM_PER_DEG_LON_EQ * np.cos(np.radians(lat0))),
            lat0 + y / KM_PER_DEG_LAT)


def grid_l1_km(lon1, lat1, lon2, lat2):
    """Manhattan (L1) distance in the street-grid frame: a road-distance proxy."""
    u1, v1 = to_grid(lon1, lat1)
    u2, v2 = to_grid(lon2, lat2)
    return np.abs(u2 - u1) + np.abs(v2 - v1)


def in_polygon(lon, lat, poly=MANHATTAN_POLY):
    pts = np.column_stack([np.asarray(lon), np.asarray(lat)])
    return Path(poly).contains_points(pts)


def dist_to_km(lon, lat, point):
    return haversine_km(lon, lat, point[0], point[1])
