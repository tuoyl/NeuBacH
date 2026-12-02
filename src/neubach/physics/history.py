"""Irradiation history of the days before an observation, reconstructed from its orbit.

The particle monitor is recorded only during observations, but the activation a
detector carries was produced over the hours and days before. Nearly all of the
dose comes from the passages of the South Atlantic Anomaly, and where the
satellite was is known: a circular orbit fitted to the positions of one
observation gives its ground track days back to better than a degree. A map of
the particle-monitor rate over the Earth then gives the dose rate along that
track, and ``activation.activation_states`` folds it with the mean lives of the
nuclides.

Checked on the first year of blank-sky data (docs/plan.md 8.6): the state with
the mean life of I-123 (19 h) follows the measured intensity of the 191 keV line
of each exposure with a correlation of 0.89, and proportionally.
"""

from __future__ import annotations

import numpy as np

from neubach.physics.activation import activation_states

MU = 398600.4418          # km^3 s^-2
R_EARTH = 6378.137        # km
J2 = 1.08263e-3
EARTH_RATE = 7.2921159e-5  # rad s^-1
FLATTENING = 1 / 298.257

# Mean lives (half-life / ln 2) in hours of iodine isotopes produced in NaI and CsI.
MEAN_LIFE_H = {"I-128": 0.601, "I-121": 3.06, "I-123": 19.07, "I-124": 144.6}


def unit_vector(lat_deg, lon_deg) -> np.ndarray:
    """Earth-fixed unit vector of a geodetic latitude and a longitude."""
    lat = np.arctan((1 - FLATTENING) ** 2 * np.tan(np.radians(lat_deg)))
    lon = np.radians(lon_deg)
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)


def latlon(v: np.ndarray):
    """Geodetic latitude and longitude (degrees) of Earth-fixed unit vectors."""
    lat_c = np.arcsin(np.clip(v[..., 2], -1, 1))
    lat = np.degrees(np.arctan(np.tan(lat_c) / (1 - FLATTENING) ** 2))
    return lat, np.degrees(np.arctan2(v[..., 1], v[..., 0]))


def circular_orbit(params, t) -> np.ndarray:
    """Earth-fixed unit vector of a circular orbit at the times ``t`` (seconds).

    ``params``: inclination, longitude of the ascending node in the Earth-fixed
    frame at t = 0, argument of latitude at t = 0 (radians), mean motion (rad/s).
    The node drifts with the rotation of the Earth and the precession due to J2."""
    inc, node0, u0, n = params
    a = (MU / n ** 2) ** (1 / 3)
    node_rate = -1.5 * J2 * (R_EARTH / a) ** 2 * n * np.cos(inc) - EARTH_RATE
    t = np.asarray(t, float)
    u, node = u0 + n * t, node0 + node_rate * t
    return np.stack([np.cos(node) * np.cos(u) - np.sin(node) * np.sin(u) * np.cos(inc),
                     np.sin(node) * np.cos(u) + np.cos(node) * np.sin(u) * np.cos(inc),
                     np.sin(u) * np.sin(inc)], axis=-1)


def fit_orbit(t, lat_deg, lon_deg, inclination_deg: float = 43.0):
    """Circular orbit through the positions of one observation. ``t`` in seconds from
    any origin; returns (params of ``circular_orbit``, error of every position in degrees)."""
    from scipy.optimize import least_squares

    t = np.asarray(t, float)
    r = unit_vector(lat_deg, lon_deg)
    inc0 = np.radians(inclination_deg)
    local = t - t[0]                             # fitted with the first position at time zero
    best = None
    for branch in (1, -1):                       # moving north or south at the first position
        su = np.clip(r[0, 2] / np.sin(inc0), -1, 1)
        u0 = np.arcsin(su) if branch > 0 else np.pi - np.arcsin(su)
        node0 = np.arctan2(r[0, 1], r[0, 0]) - np.arctan2(np.sin(u0) * np.cos(inc0), np.cos(u0))
        for period in (5600.0, 5700.0, 5800.0):
            res = least_squares(lambda p: (circular_orbit(p, local) - r).ravel(), [inc0, node0, u0, 2 * np.pi / period],
                                x_scale=[1e-3, 1e-3, 1e-3, 1e-8])
            if best is None or res.cost < best.cost:
                best = res
    inc, node0, u0, n = best.x
    a = (MU / n ** 2) ** (1 / 3)
    node_rate = -1.5 * J2 * (R_EARTH / a) ** 2 * n * np.cos(inc) - EARTH_RATE
    params = np.array([inc, node0 - node_rate * t[0], u0 - n * t[0], n])     # referred to the origin of ``t``
    err = np.degrees(np.sqrt(((circular_orbit(params, t) - r) ** 2).sum(axis=1)))
    return params, err


def dose_history(params, t_start: float, t_stop: float, dose_map, step: float = 20.0):
    """Dose rate along the orbit on a regular grid of times: (grid, dose rate).
    ``dose_map(lat_deg, lon_deg)`` returns the rate of the dose tracer at a place."""
    grid = np.arange(t_start, t_stop + step, step)
    lat, lon = latlon(circular_orbit(params, grid))
    return grid, np.asarray(dose_map(lat, lon), float)


def states_at(times, grid, dose, mean_lives_s) -> np.ndarray:
    """Activation states at ``times`` [time, mean life], each as the dose rate averaged
    with an exponential memory of that mean life; the history starts in equilibrium
    with its own mean dose rate."""
    taus = np.asarray(mean_lives_s, float)
    a = activation_states(grid, dose, taus, initial=dose.mean() * taus) / taus
    return np.stack([np.interp(times, grid, a[:, k]) for k in range(len(taus))], axis=1)
