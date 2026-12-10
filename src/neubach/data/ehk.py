"""Extended housekeeping (EHK) recomputed from the orbit and the attitude.

The continuous data (1K) carry no EHK and no SAA-Info file; this module gives the columns of them that the
reduction and the model read, under the names they have in a table reduced from level 1. Every rule below was
found by comparing with the EHK files of level-1 observations (``scripts/server/ehk_check.py`` repeats the
comparison); ``hxmtehkgen`` of HXMTSOFT v2.07 was read for the method, not linked.

* position: the 1K orbit is Earth-fixed (WGS84, from the navigation receiver). ``SAT_LON``, ``SAT_LAT`` and
  ``SAT_ALT`` of a level-1 EHK are exactly its ``Lon``, ``Lat`` and ``Alt``. The inertial position (J2000) that
  the elevation needs is obtained by the Earth rotation (GMST, UTC taken for UT1) and the precession (IAU 1976);
  nutation and polar motion (0.005 degrees) are left out.
* ``ELV``: angle between the pointing and the limb of a spherical Earth of 6378.137 km. ``DYE_ELV``/``NTE_ELV``:
  the same to the sunlit/dark part of the disk; 200 when that part is not in view; when the pointing is on the
  disk and the day-night line is in view, minus/plus the distance to that line.
* ``COR``: bilinear interpolation of the table of hxmtehkgen at the geodetic longitude and latitude.
* ``ANG_DIST``: as level 1, the root of the squared differences of right ascension and declination to the target,
  without the cosine of the declination.
* ``SAA_FLAG``: inside a fixed region in longitude and latitude (``saa_region.csv``, measured from the flags of
  level-1 observations of 2017-2025, which did not move). ``T_SAA``/``TN_SAA``: seconds since leaving/until
  entering it. The level-1 flag is also set in short high-latitude intervals on days of geomagnetic storms
  (0.4% of all seconds); those are not reproduced.
* ``SUN_ANG``: angle between the pointing and the Sun. The level-1 value differs from this by up to 2 degrees
  for a reason that was not found; the true angle is given.

Not computed, and absent from the result: the Euler angles, ``DLT_RA``, ``DLT_DEC``, the ``*_M`` columns, ``MOON_ANG``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

DEG = np.pi / 180.0
ARCSEC = DEG / 3600.0
EARTH_RADIUS = 6378137.0            # m, as atFunctions
EARTH_RATE = 7.2921158553e-5        # rad/s
MJD0 = 55927.0                      # 2012-01-01, origin of the mission time
NOT_IN_VIEW = 200.0                 # value of DYE_ELV / NTE_ELV when no sunlit / dark Earth is seen
# leap seconds after the origin of the mission time: (first second with the new offset, as MJD (UTC)), cumulative
LEAP = ((56109.0, 1), (57204.0, 2), (57754.0, 3))

# cut-off rigidity (GV) of hxmtehkgen.cxx: longitude -30..390 in steps of 30, latitude -50..50 in steps of 5
COR_LON = np.arange(-30.0, 391.0, 30.0)
COR_LAT = np.arange(-50.0, 51.0, 5.0)
COR_TABLE = np.array([
    [3.222, 3.983, 4.915, 5.602, 6.334, 7.417, 8.544, 9.561, 10.354, 11.029, 11.536, 11.851, 11.95, 11.77, 11.208, 10.27, 9.046, 7.063, 4.669, 3.356, 2.01],
    [2.229, 2.777, 3.436, 4.246, 5.262, 6.337, 7.718, 9.111, 10.231, 11.14, 11.908, 12.427, 12.682, 12.634, 12.117, 11.197, 9.766, 8.234, 6.043, 4.223, 2.808],
    [1.673, 2.272, 3.088, 3.949, 5.413, 6.934, 8.352, 9.921, 11.131, 12.067, 12.802, 13.291, 13.48, 13.348, 12.873, 11.779, 10.174, 8.237, 6.244, 4.472, 3.15],
    [1.1, 1.714, 2.539, 3.706, 5.058, 7.255, 9.051, 10.956, 12.379, 13.33, 14.017, 14.413, 14.497, 14.254, 13.678, 12.586, 10.981, 9.098, 6.697, 4.733, 3.351],
    [0.611, 1.165, 1.933, 3.1, 4.635, 6.634, 9.381, 11.5, 13.027, 14.062, 14.77, 15.157, 15.217, 14.95, 14.356, 13.42, 11.663, 9.497, 7.381, 5.084, 3.615],
    [0.488, 1, 1.867, 3.004, 4.593, 6.619, 9.186, 11.194, 12.976, 13.903, 14.518, 14.836, 14.875, 14.638, 14.125, 13.324, 12.086, 9.944, 7.85, 5.471, 3.933],
    [0.722, 1.336, 2.317, 3.625, 5.079, 7.312, 9.156, 11.353, 12.679, 13.417, 13.849, 14.017, 13.954, 13.681, 13.209, 12.535, 11.432, 9.635, 8.057, 5.63, 4.101],
    [1.424, 2.275, 3.541, 4.798, 6.682, 8.392, 10.374, 11.935, 12.691, 13.147, 13.339, 13.306, 13.078, 12.673, 12.108, 11.377, 9.955, 8.114, 6.64, 4.739, 3.54],
    [2.508, 3.659, 4.78, 6.802, 7.678, 9.742, 11.388, 12.061, 12.508, 12.745, 12.781, 12.625, 12.28, 11.758, 11.052, 10.057, 8.356, 6.628, 4.768, 3.527, 2.379],
    [3.96, 5.264, 6.997, 8.396, 10.09, 10.843, 11.412, 11.824, 12.07, 12.154, 12.052, 11.731, 11.122, 10.284, 9.153, 7.927, 5.818, 4.387, 3.124, 2.059, 1.262],
    [5.44, 7.218, 8.234, 9.134, 9.829, 10.45, 10.89, 11.188, 11.356, 11.335, 11.113, 10.51, 9.535, 7.683, 6.44, 5.236, 3.789, 2.932, 1.987, 1.285, 0.743],
    [4.854, 6.086, 6.706, 7.684, 8.533, 9.328, 10.05, 10.527, 10.936, 11.167, 11.248, 11.152, 10.84, 10.188, 8.664, 7.006, 5.136, 3.787, 2.641, 1.717, 1.028],
    [3.222, 3.983, 4.915, 5.602, 6.334, 7.417, 8.544, 9.561, 10.354, 11.029, 11.536, 11.851, 11.95, 11.77, 11.208, 10.27, 9.046, 7.063, 4.669, 3.356, 2.01],
    [2.229, 2.777, 3.436, 4.246, 5.262, 6.337, 7.718, 9.111, 10.231, 11.14, 11.908, 12.427, 12.682, 12.634, 12.117, 11.197, 9.766, 8.234, 6.043, 4.223, 2.808],
    [1.673, 2.272, 3.088, 3.949, 5.413, 6.934, 8.352, 9.921, 11.131, 12.067, 12.802, 13.291, 13.48, 13.348, 12.873, 11.779, 10.174, 8.237, 6.244, 4.472, 3.15],
])

SAA_REGION_FILE = Path(__file__).with_name("saa_region.csv")


# ----------------------------------------------------------------------------
# time and frames
# ----------------------------------------------------------------------------

def mjd_utc(met) -> np.ndarray:
    """MJD (UTC) of a mission time. The mission time counts every second since 2012-01-01T00:00:00 UTC."""
    met = np.asarray(met, float)
    mjd = MJD0 + met / 86400.0
    for first, n in LEAP:
        mjd = np.where(MJD0 + (met - n) / 86400.0 >= first, MJD0 + (met - n) / 86400.0, mjd)
    return mjd


def gmst(mjd) -> np.ndarray:
    """Greenwich mean sidereal time (rad), IAU 1982, with UTC for UT1 (they differ by less than a second)."""
    mjd = np.asarray(mjd, float)
    day = np.floor(mjd)
    t = (day - 51544.5) / 36525.0
    s = 24110.54841 + 8640184.812866 * t + 0.093104 * t * t - 6.2e-6 * t ** 3 + 1.00273790935 * (mjd - day) * 86400.0
    return (s % 86400.0) / 86400.0 * 2.0 * np.pi


def _rz(a):
    c, s, o, z = np.cos(a), np.sin(a), np.ones_like(a), np.zeros_like(a)
    return np.stack([np.stack([c, s, z], -1), np.stack([-s, c, z], -1), np.stack([z, z, o], -1)], -2)


def _ry(a):
    c, s, o, z = np.cos(a), np.sin(a), np.ones_like(a), np.zeros_like(a)
    return np.stack([np.stack([c, z, -s], -1), np.stack([z, o, z], -1), np.stack([s, z, c], -1)], -2)


def precession(mjd) -> np.ndarray:
    """[..., 3, 3]: rotation from the mean equator and equinox of J2000 to those of the date (IAU 1976)."""
    t = (np.asarray(mjd, float) - 51544.5) / 36525.0
    zeta = (2306.2181 * t + 0.30188 * t ** 2 + 0.017998 * t ** 3) * ARCSEC
    z = (2306.2181 * t + 1.09468 * t ** 2 + 0.018203 * t ** 3) * ARCSEC
    theta = (2004.3109 * t - 0.42665 * t ** 2 - 0.041833 * t ** 3) * ARCSEC
    return _rz(-z) @ _ry(theta) @ _rz(-zeta)


def to_earth_fixed(xyz, mjd) -> np.ndarray:
    """J2000 position [n, 3] -> Earth-fixed position."""
    r = np.einsum("nij,nj->ni", _rz(gmst(mjd)) @ precession(mjd), np.asarray(xyz, float))
    return r


def to_inertial(xyz, mjd, velocity=None):
    """Earth-fixed position [n, 3] -> J2000. With an Earth-fixed ``velocity`` both are returned."""
    m = np.swapaxes(_rz(gmst(mjd)) @ precession(mjd), -1, -2)
    xyz = np.asarray(xyz, float)
    r = np.einsum("nij,nj->ni", m, xyz)
    if velocity is None:
        return r
    v = np.asarray(velocity, float) + EARTH_RATE * np.stack([-xyz[:, 1], xyz[:, 0], np.zeros(len(xyz))], -1)
    return r, np.einsum("nij,nj->ni", m, v)


def geodetic(xyz) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Longitude (0..360), geodetic latitude (degrees) and height (m) on WGS84 of an Earth-fixed position."""
    x, y, z = np.asarray(xyz, float).T
    a, f = EARTH_RADIUS, 1.0 / 298.257223563
    e2 = f * (2.0 - f)
    p = np.hypot(x, y)
    lat = np.arctan2(z, p * (1.0 - e2))
    for _ in range(6):
        n = a / np.sqrt(1.0 - e2 * np.sin(lat) ** 2)
        lat = np.arctan2(z + e2 * n * np.sin(lat), p)
    h = p * np.cos(lat) + z * np.sin(lat) - a * np.sqrt(1.0 - e2 * np.sin(lat) ** 2)
    return np.degrees(np.arctan2(y, x)) % 360.0, np.degrees(lat), h


def sun_direction(mjd) -> np.ndarray:
    """[n, 3]: unit vector to the Sun, equator and equinox of J2000 (Astronomical Almanac, 0.01 degrees)."""
    n = np.asarray(mjd, float) - 51544.5
    g = ((357.528 + 0.9856003 * n) % 360.0) * DEG
    lam = ((280.460 + 0.9856474 * n) % 360.0 + 1.915 * np.sin(g) + 0.020 * np.sin(2.0 * g)) * DEG
    lam = lam - 50.29 * ARCSEC * n / 365.25           # from the equinox of the date to J2000
    eps = 23.4393 * DEG
    return np.stack([np.cos(lam), np.cos(eps) * np.sin(lam), np.sin(eps) * np.sin(lam)], -1)


def direction(ra, dec) -> np.ndarray:
    ra, dec = np.asarray(ra, float) * DEG, np.asarray(dec, float) * DEG
    return np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], -1)


def separation(a, b) -> np.ndarray:
    """Angle (degrees) between vectors along the last axis."""
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), np.sum(a * b, axis=-1)))


# ----------------------------------------------------------------------------
# the Earth as seen from the satellite
# ----------------------------------------------------------------------------

def _perpendicular(v):
    """Two unit vectors perpendicular to each unit vector of ``v`` [n, 3] and to each other."""
    ref = np.where(np.abs(v[:, 2:3]) < 0.9, np.array([[0.0, 0.0, 1.0]]), np.array([[1.0, 0.0, 0.0]]))
    a = np.cross(v, ref)
    a /= np.linalg.norm(a, axis=-1, keepdims=True)
    return a, np.cross(v, a)


def _terminator_distance(pos, tgt, sun, samples: int = 65, rounds: int = 3) -> np.ndarray:
    """Smallest angle (degrees) between ``tgt`` and the part of the day-night line that the satellite sees; inf if none."""
    a, b = _perpendicular(sun)
    pa, pb = np.sum(pos * a, -1), np.sum(pos * b, -1)
    rho = np.hypot(pa, pb)                               # distance of the satellite from the Earth-Sun line
    seen = rho > EARTH_RADIUS
    centre = np.arctan2(pb, pa)
    half = np.arccos(np.clip(EARTH_RADIUS / np.maximum(rho, EARTH_RADIUS), -1.0, 1.0))
    lo, hi = centre - half, centre + half
    best = np.full(len(pos), np.inf)
    for _ in range(rounds):
        th = lo[:, None] + (hi - lo)[:, None] * np.linspace(0.0, 1.0, samples)[None, :]
        p = EARTH_RADIUS * (np.cos(th)[:, :, None] * a[:, None, :] + np.sin(th)[:, :, None] * b[:, None, :])
        w = p - pos[:, None, :]
        w /= np.linalg.norm(w, axis=-1, keepdims=True)
        d = np.degrees(np.arccos(np.clip(np.einsum("nkj,nj->nk", w, tgt), -1.0, 1.0)))
        k = d.argmin(axis=1)
        rows = np.arange(len(pos))
        best = np.minimum(best, d[rows, k])
        lo, hi = th[rows, np.maximum(k - 1, 0)], th[rows, np.minimum(k + 1, samples - 1)]
    return np.where(seen, best, np.inf)


def earth_elevation(pos, tgt, sun) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``ELV``, ``DYE_ELV``, ``NTE_ELV`` (degrees) for J2000 positions [n, 3] (m) and unit vectors to the target and the Sun."""
    pos, tgt, sun = (np.asarray(v, float) for v in (pos, tgt, sun))
    dist = np.linalg.norm(pos, axis=-1)
    nadir = -pos / dist[:, None]
    size = np.arcsin(EARTH_RADIUS / dist)
    off = separation(tgt, nadir) * DEG
    elv = np.degrees(off - size)
    # the point of the limb nearest to the target, and whether the ground there is sunlit
    across = tgt - np.sum(tgt * nadir, -1, keepdims=True) * nadir
    norm = np.linalg.norm(across, axis=-1, keepdims=True)
    across = np.where(norm > 1e-12, across / np.maximum(norm, 1e-12), _perpendicular(nadir)[0])
    limb = np.cos(size)[:, None] * nadir + np.sin(size)[:, None] * across
    ground = pos + np.sqrt(dist ** 2 - EARTH_RADIUS ** 2)[:, None] * limb
    # the point of the ground the target direction hits, when it is on the disk
    along = np.sum(-pos * tgt, -1)
    reach = along - np.sqrt(np.clip(along ** 2 - (dist ** 2 - EARTH_RADIUS ** 2), 0.0, None))
    on_disk = elv < 0
    ground = np.where(on_disk[:, None], pos + reach[:, None] * tgt, ground)
    lit = np.sum(ground * sun, -1) > 0
    line = _terminator_distance(pos, tgt, sun)
    seen = np.isfinite(line)
    other = np.where(seen, line, NOT_IN_VIEW)
    same = np.where(on_disk & seen, -line, elv)          # the part the target is on (or nearest to)
    dye = np.where(lit, same, other)
    nte = np.where(lit, other, same)
    return elv, dye, nte


def sunshine(elv, dye, nte) -> np.ndarray:
    """The ``SUNSHINE`` column: 0/1 pointing on the dark/sunlit ground with the day-night line in view, 2/3 the dark/sunlit
    part is the nearest, 4 otherwise (as found in the level-1 files; follows ``setSun`` of hxmtehkgen without its first two tests)."""
    elv, dye, nte = (np.asarray(v, float) for v in (elv, dye, nte))
    out = np.full(len(elv), 4.0)
    out[(dye != nte) & (elv == nte)] = 2.0
    out[(dye != nte) & (elv == dye)] = 3.0
    on = (elv < 0) & (dye + nte == 0)
    out[on] = np.where(dye[on] < 0, 1.0, 0.0)
    return out


# ----------------------------------------------------------------------------
# rigidity and the SAA
# ----------------------------------------------------------------------------

def cutoff_rigidity(lon, lat) -> np.ndarray:
    """``COR`` (GV): bilinear in the table at longitude (degrees, any range) and geodetic latitude (clipped to +-50)."""
    lon, lat = np.asarray(lon, float), np.asarray(lat, float)
    known = np.isfinite(lon) & np.isfinite(lat)
    lon = np.where(known, lon, 0.0) % 360.0
    lat = np.clip(np.where(known, lat, 0.0), -50.0, 50.0)
    i = np.clip(((lon + 30.0) // 30.0).astype(int), 0, len(COR_LON) - 2)
    j = np.clip(((lat + 50.0) // 5.0).astype(int), 0, len(COR_LAT) - 2)
    u = (lon - COR_LON[i]) / 30.0
    v = (lat - COR_LAT[j]) / 5.0
    t = COR_TABLE
    out = (1 - u) * (1 - v) * t[i, j] + u * (1 - v) * t[i + 1, j] + (1 - u) * v * t[i, j + 1] + u * v * t[i + 1, j + 1]
    return np.where(known, out, np.nan)


def load_saa_region(path: Path = SAA_REGION_FILE) -> np.ndarray:
    """[n, 2]: vertices (longitude unwrapped to 150..510, latitude) of the SAA region."""
    return np.loadtxt(path, delimiter=",", comments="#", ndmin=2)


def in_saa(lon, lat, region: np.ndarray | None = None) -> np.ndarray:
    """True inside the SAA region (even-odd rule on the polygon)."""
    region = load_saa_region() if region is None else region
    x = np.asarray(lon, float) % 360.0
    x = np.where(x < 150.0, x + 360.0, x)
    y = np.asarray(lat, float)
    inside = np.zeros(len(x), bool)
    x0, y0 = region[:, 0], region[:, 1]
    x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
    for a, b, c, d in zip(x0, y0, x1, y1):
        if b == d:
            continue
        cross = ((b > y) != (d > y)) & (x < a + (y - b) * (c - a) / (d - b))
        inside ^= cross
    return inside


def saa_timers(time, flag, grid) -> tuple[np.ndarray, np.ndarray]:
    """``T_SAA`` and ``TN_SAA`` on ``grid``, from the flags of a longer stretch of the orbit (``time`` ascending):
    seconds since the last second inside, and seconds until the next second inside less one (the level-1 files
    count like this: 1 on the first second outside, 0 on the last second before going in). 0 inside; NaN when
    the stretch holds no passage on that side."""
    time, flag = np.asarray(time, float), np.asarray(flag, bool)
    grid = np.asarray(grid, float)
    inside = time[flag]
    if len(inside) == 0:
        return np.full(len(grid), np.nan), np.full(len(grid), np.nan)
    k = np.searchsorted(inside, grid, side="right")
    since = np.where(k > 0, grid - inside[np.maximum(k - 1, 0)], np.nan)
    k = np.searchsorted(inside, grid, side="left")
    until = np.where(k < len(inside), np.maximum(inside[np.minimum(k, len(inside) - 1)] - grid - 1.0, 0.0), np.nan)
    now = np.interp(grid, time, flag.astype(float)) >= 0.5
    return np.where(now, 0.0, since), np.where(now, 0.0, until)


PM_SAA = 100.0        # counts/s of the particle monitor (mean of the three): reached inside the SAA only
MISSED_S = 300        # seconds above it without the flag: the flag of the exposure missed a passage


def repair_saa(time, lon, lat, pm, flag, since, until) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """``SAA_FLAG``, ``T_SAA``, ``TN_SAA`` of an exposure whose flag missed a passage through the SAA, and the number
    of seconds newly counted as inside (0: nothing was changed and the arrays are returned as given).

    A few level-1 EHK files carry a flag that stays 0 or holds the fill value 255 through a passage (2019-08-23,
    P0202041020/021: three passages in a row), or that sets in late where the navigation data stood still; the timers
    then run on through the passage, the model is told that the SAA lies hours back and the products use the seconds
    right after it. The particle monitor says where the satellite was: an exposure with ``MISSED_S`` seconds above
    ``PM_SAA`` and no flag is repaired. Inside is then where the flag is set, where the particle monitor is above
    ``PM_SAA``, or where the position lies in the region of the flag (``in_saa``); the timers are counted from that
    (``saa_timers``). Before the first passage of the exposure ``T_SAA`` of the file is kept when every flag up to that
    passage is 0 or 1, and after the last passage ``TN_SAA`` when every flag from there on is 0 or 1 and the value is
    not negative; otherwise they are NaN (in and after a stretch of fill values the timers of the file are not to be
    trusted, and the exposure does not say where the passage before or after it was)."""
    time, flag, since, until = (np.asarray(v, float) for v in (time, flag, since, until))
    lon, lat = np.asarray(lon, float), np.asarray(lat, float)
    hot = np.nan_to_num(np.asarray(pm, float)) > PM_SAA
    if (hot & (flag != 1)).sum() < MISSED_S:
        return flag, since, until, 0
    known = np.isfinite(lon) & np.isfinite(lat)
    inside = (flag == 1) | hot | (known & in_saa(np.nan_to_num(lon), np.nan_to_num(lat)))
    s, u = saa_timers(time, inside, time)
    valid = np.isin(flag, (0.0, 1.0))
    first, last = time[inside][0], time[inside][-1]
    before, after = time < first, time > last
    s = np.where(before, since if valid[before].all() else np.nan, s)
    u = np.where(after, np.where(until >= 0, until, np.nan) if valid[after].all() else np.nan, u)
    return inside.astype(float), s, u, int((inside & (flag != 1)).sum())


# ----------------------------------------------------------------------------
# the table
# ----------------------------------------------------------------------------

def _at(grid, time, values, period: float | None = None, max_gap: float = 30.0) -> np.ndarray:
    """Linear interpolation to ``grid``; NaN outside the samples or across a gap longer than ``max_gap`` (as hxmtehkgen)."""
    time, values = np.asarray(time, float), np.asarray(values, float)
    if period:
        values = np.unwrap(values, period=period)
    out = np.interp(grid, time, values, left=np.nan, right=np.nan)
    k = np.clip(np.searchsorted(time, grid, side="right"), 1, len(time) - 1)
    out[(time[k] - time[k - 1]) > max_gap] = np.nan
    return out % period if period else out


def moving_orbit(orbit: dict) -> tuple[np.ndarray, dict]:
    """The orbit sorted in time, without repeated times and without the samples at which the position did not move
    since the sample before (the navigation data sometimes stand still; a level-1 EHK then carries the frozen
    longitude and latitude, here those seconds get no value)."""
    t = np.asarray(orbit["Time"], float)
    order = np.argsort(t, kind="stable")
    t = t[order]
    o = {k: np.asarray(orbit[k], float)[order] for k in ("X", "Y", "Z", "Lon", "Lat", "Alt")}
    keep = np.isfinite(t) & np.all([np.isfinite(v) for v in o.values()], axis=0)
    keep &= np.concatenate(([True], np.diff(t) > 0))
    xyz = np.stack([o["X"], o["Y"], o["Z"]], -1)
    step = np.linalg.norm(np.diff(xyz, axis=0), axis=1) / np.maximum(np.diff(t), 1e-9)
    radius = np.linalg.norm(xyz, axis=1)
    keep &= np.concatenate(([True], (step > 1000.0) & (step < 20000.0)))      # m/s; the satellite moves at 7600
    keep &= (radius > 6.6e6) & (radius < 7.2e6)
    return t[keep], {k: v[keep] for k, v in o.items()}


def pointing_offset(ra, dec, target) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``Delta_Ra``, ``Delta_Dec`` and ``Delta`` of level 1 for a target (ra, dec) in degrees: the differences of the
    coordinates and the root of the sum of their squares, without the cosine of the declination (so a level-1
    ``ANG_DIST`` is larger than the angle on the sky at high declination; reproduced as it is)."""
    dra = (np.asarray(ra, float) - target[0] + 180.0) % 360.0 - 180.0
    ddec = np.asarray(dec, float) - target[1]
    return dra, ddec, np.hypot(dra, ddec)


def ehk_columns(grid, orbit: dict, attitude: dict, region: np.ndarray | None = None,
                target: tuple[float, float] | None = None) -> dict[str, np.ndarray]:
    """The EHK columns on the seconds ``grid`` (mission time).

    ``orbit``: Time, X, Y, Z (Earth-fixed, m), Lon, Lat (degrees), Alt (m) of the continuous data, reaching well
    beyond the grid on both sides (the SAA timers look for the passages before and after).
    ``attitude``: Time, Ra, Dec of ``ATT_Pointing``, and its Delta when no ``target`` (ra, dec of the target of the
    observation, degrees) is given. In the continuous data Delta does not refer to the target of the observation:
    there the target has to be given.
    """
    grid = np.asarray(grid, float)
    ot, o = moving_orbit(orbit)
    lon = _at(grid, ot, o["Lon"], period=360.0)
    lat, alt = _at(grid, ot, o["Lat"]), _at(grid, ot, o["Alt"])
    fixed = np.stack([_at(grid, ot, o[k]) for k in ("X", "Y", "Z")], -1)
    mjd = mjd_utc(grid)
    pos = to_inertial(fixed, mjd)
    at = np.asarray(attitude["Time"], float)
    aorder = np.argsort(at, kind="stable")
    at = at[aorder]
    ra = _at(grid, at, np.asarray(attitude["Ra"], float)[aorder], period=360.0)
    dec = _at(grid, at, np.asarray(attitude["Dec"], float)[aorder])
    delta = pointing_offset(ra, dec, target)[2] if target is not None else _at(grid, at, np.asarray(attitude["Delta"], float)[aorder])
    tgt, sun = direction(ra, dec), sun_direction(mjd)
    ok = np.isfinite(pos).all(-1) & np.isfinite(tgt).all(-1)
    elv, dye, nte = (np.full(len(grid), np.nan) for _ in range(3))
    if ok.any():
        elv[ok], dye[ok], nte[ok] = earth_elevation(pos[ok], tgt[ok], sun[ok])
    shine = np.full(len(grid), np.nan)
    shine[ok] = sunshine(elv[ok], dye[ok], nte[ok])
    flag_orbit = in_saa(o["Lon"], o["Lat"], region)
    since, until = saa_timers(ot, flag_orbit, grid)
    flag = np.where(np.isfinite(lon), in_saa(np.nan_to_num(lon), np.nan_to_num(lat), region).astype(float), np.nan)
    return {
        "EHK.X": pos[:, 0], "EHK.Y": pos[:, 1], "EHK.Z": pos[:, 2],
        "EHK.SAT_ALT": alt, "EHK.SAT_LON": lon, "EHK.SAT_LAT": lat,
        "EHK.ELV": elv, "EHK.DYE_ELV": dye, "EHK.NTE_ELV": nte,
        "EHK.RA": ra, "EHK.DEC": dec, "EHK.ANG_DIST": delta,
        "EHK.COR": cutoff_rigidity(lon, lat), "EHK.COR2": cutoff_rigidity(lon, lat),
        "EHK.SAA_FLAG": flag, "EHK.T_SAA": since, "EHK.TN_SAA": until,
        "EHK.SUN_ANG": np.where(ok, separation(tgt, sun), np.nan), "EHK.SUNSHINE": shine,
    }
