"""Dose history without gaps: where the particle monitor was not recorded, the satellite is
placed on its orbit and the dose is read from a map of the monitor's own measurements.

    python scripts/cross_year/dose_history.py orbit     orbit model from the recorded positions, checked by leaving segments out
    python scripts/cross_year/dose_history.py map       dose map (place, altitude, slow strength), checked on segments left out
    python scripts/cross_year/dose_history.py history   dose every 10 s since launch, activation states at every row of the table

Needs <root>/orbit_samples.parquet (orbit_samples.py) and <root>/table.parquet. The root is D:/NeuBacH/y123.

Orbit between two recorded segments: argument of latitude by a cubic through the phases and
mean motions of the two, node by a straight line, altitude from a slowly sinking mean, the
eccentricity vector turning around a fixed centre at a fixed rate (both fitted once), and
the flattening of the Earth. Only the dose of a day matters for activation with lifetimes of
hours and longer, so errors of seconds along the track are harmless.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from scipy.optimize import least_squares
from scipy.signal import lfilter

ROOT = Path("D:/NeuBacH/y123")
LAUNCH = 172_108_800.0
SIDEREAL = 360.98564736629 / 86400          # deg / s
GRID = 10.0
BOX = (-100.0, 40.0, -45.0, 6.0)            # lon_min, lon_max, lat_min, lat_max of the map
CELL = (1.5, 1.0)                           # deg in longitude, latitude
ALT0 = 545.0
TAUS = np.geomspace(300.0, 100 * 86400.0, 12)
np.set_printoptions(linewidth=250, suppress=True, precision=3)


def log(s=""):
    print(s, flush=True)


# ---------------------------------------------------------------- orbit ----------------

def segment_anchors(s: pd.DataFrame) -> pd.DataFrame:
    t = s.time.to_numpy()
    seg = np.concatenate([[0], np.cumsum(np.diff(t) > 600)])
    ur = np.radians(s.u.to_numpy())
    H = np.stack([np.ones(len(s)), np.cos(ur), np.sin(ur), np.cos(2 * ur), np.sin(2 * ur)], axis=1)
    rows = []
    for k in np.unique(seg):
        i = np.flatnonzero(seg == k)
        if len(i) < 600:           # 100 minutes: one orbit
            continue
        x = s.iloc[i]
        tc = x.time.mean()
        co, *_ = np.linalg.lstsq(H[i], x.alt.to_numpy() / 1000, rcond=None)
        pu = np.polyfit(x.time.to_numpy() - tc, np.unwrap(ur[i]), 1)
        pn = np.polyfit(x.time.to_numpy() - tc, np.unwrap(np.radians(x.node.to_numpy())), 1)
        rows.append({"seg": k, "t": tc, "t0": x.time.min(), "t1": x.time.max(), "u": np.degrees(pu[1]) % 360, "n": np.degrees(pu[0]),
                     "node": np.degrees(pn[1]) % 360, "c0": co[0], "c1": co[1], "c2": co[2], "c3": co[3], "c4": co[4]})
    return pd.DataFrame(rows).set_index("seg")


def fit_constants(a: pd.DataFrame, s: pd.DataFrame) -> dict:
    """What does not change from segment to segment."""
    z, tt = (a.c1 + 1j * a.c2).to_numpy(), a.t.to_numpy() / 86400

    def resid(p):
        f, w = p[0] + 1j * p[1], np.radians(p[2])
        d = f + (z[:-1] - f) * np.exp(1j * w * np.diff(tt)) - z[1:]
        return np.concatenate([d.real, d.imag])

    best = min((least_squares(resid, [0.0, -4.0, w0]) for w0 in (4.0, 6.0, 8.0)), key=lambda r: r.cost)
    dt = np.diff(a.t.to_numpy())
    close = dt < 3 * 86400
    node_rate = np.median((((np.diff(a.node.to_numpy()) + 180) % 360) - 180)[close] / dt[close])
    lat_gc = s.lat_gc.to_numpy()
    k_lat = np.sum((s.lat.to_numpy() - lat_gc) * np.sin(2 * np.radians(lat_gc))) / np.sum(np.sin(2 * np.radians(lat_gc)) ** 2)
    gmst0 = np.degrees(np.angle(np.exp(1j * np.radians(s.ra.to_numpy() - s.lon.to_numpy() - SIDEREAL * s.time.to_numpy())).mean()))
    return {"centre": best.x[0] + 1j * best.x[1], "apsidal": np.radians(best.x[2]) / 86400, "node_rate": node_rate, "inc": float(np.radians(s.inc.mean())),
            "c3": float(a.c3.median()), "c4": float(a.c4.median()), "k_lat": float(k_lat), "gmst0": float(gmst0),
            "evec_rms": float(np.sqrt((resid(best.x) ** 2).mean()))}


def position(tq: np.ndarray, a: pd.DataFrame, c: dict):
    """Geodetic latitude, longitude (-180..180) and altitude (km) at the times ``tq`` from the anchors ``a``."""
    ta = a.t.to_numpy()
    j = np.clip(np.searchsorted(ta, tq) - 1, 0, len(ta) - 2)
    tA, tB = ta[j], ta[j + 1]
    h = tB - tA
    x = (tq - tA) / h
    uA, uB, nA, nB = a.u.to_numpy()[j], a.u.to_numpy()[j + 1], a.n.to_numpy()[j], a.n.to_numpy()[j + 1]
    uB = uB + 360 * np.round((uA + 0.5 * (nA + nB) * h - uB) / 360)
    inside = (x >= 0) & (x <= 1)
    xc = np.clip(x, 0, 1)
    h00, h10, h01, h11 = 2 * xc ** 3 - 3 * xc ** 2 + 1, xc ** 3 - 2 * xc ** 2 + xc, -2 * xc ** 3 + 3 * xc ** 2, xc ** 3 - xc ** 2
    u = h00 * uA + h10 * h * nA + h01 * uB + h11 * h * nB
    u = np.where(inside, u, np.where(x < 0, uA + nA * (tq - tA), uB + nB * (tq - tB)))
    gA, gB = a.node.to_numpy()[j], a.node.to_numpy()[j + 1]
    gB = gB + 360 * np.round((gA + c["node_rate"] * h - gB) / 360)
    node = np.where(inside, gA + (gB - gA) * x, np.where(x < 0, gA + c["node_rate"] * (tq - tA), gB + c["node_rate"] * (tq - tB)))
    ur, inc = np.radians(u), c["inc"]
    lat_gc = np.degrees(np.arcsin(np.sin(inc) * np.sin(ur)))
    ra = node + np.degrees(np.arctan2(np.cos(inc) * np.sin(ur), np.cos(ur)))
    lon = (ra - c["gmst0"] - SIDEREAL * tq + 180) % 360 - 180
    lat = lat_gc + c["k_lat"] * np.sin(2 * np.radians(lat_gc))
    # altitude: mean sinking linearly between anchors, eccentricity vector turned from both ends and blended
    zA = (a.c1 + 1j * a.c2).to_numpy()[j]
    zB = (a.c1 + 1j * a.c2).to_numpy()[j + 1]
    f, w = c["centre"], c["apsidal"]
    fromA, fromB = f + (zA - f) * np.exp(1j * w * (tq - tA)), f + (zB - f) * np.exp(1j * w * (tq - tB))
    z = (1 - xc) * fromA + xc * fromB
    c0 = a.c0.to_numpy()[j] + (a.c0.to_numpy()[j + 1] - a.c0.to_numpy()[j]) * x
    alt = c0 + z.real * np.cos(ur) + z.imag * np.sin(ur) + c["c3"] * np.cos(2 * ur) + c["c4"] * np.sin(2 * ur)
    return lat, lon, alt


def load_orbit():
    s = pd.read_parquet(ROOT / "orbit_samples.parquet")
    a = segment_anchors(s)
    return s, a, fit_constants(a, s)


def stage_orbit():
    s, a, c = load_orbit()
    log(f"{len(a)} segments; gaps between them: median {np.median(np.diff(a.t)) / 86400:.1f} d, longest {np.diff(a.t).max() / 86400:.1f} d")
    log(f"constants: inclination {np.degrees(c['inc']):.3f} deg, node {86400 * c['node_rate']:.4f} deg/day, eccentricity vector around ({c['centre'].real:.2f}, {c['centre'].imag:.2f}) km "
        f"at {np.degrees(c['apsidal']) * 86400:.3f} deg/day (next segment predicted to {c['evec_rms']:.2f} km)")
    t = s.time.to_numpy()
    seg = np.concatenate([[0], np.cumsum(np.diff(t) > 600)])
    rows = []
    for k in a.index[1:-1]:
        x = s[seg == k]
        lat, lon, alt = position(x.time.to_numpy(), a.drop(index=k), c)
        dlon = (lon - x.lon.to_numpy() + 180) % 360 - 180
        pos = a.index.get_loc(k)
        rows.append({"gap_d": (a.t.iloc[pos + 1] - a.t.iloc[pos - 1]) / 86400, "lat": np.sqrt(np.mean((lat - x.lat.to_numpy()) ** 2)),
                     "lon": np.sqrt(np.mean(dlon ** 2)), "alt": np.sqrt(np.mean((alt - x.alt.to_numpy() / 1000) ** 2)),
                     "track_s": np.median(dlon) / (SIDEREAL + 0.0)})
    v = pd.DataFrame(rows)
    log("every segment left out and predicted from its two neighbours (the gap is then twice as long as in use):")
    for lo, hi in ((0, 10), (10, 25), (25, 45), (45, 200)):
        m = (v.gap_d >= lo) & (v.gap_d < hi)
        if m.any():
            log(f"   gap {lo:3d}-{hi:3d} d: {int(m.sum()):2d} segments | error rms: latitude {v.lat[m].median():.2f} deg (worst {v.lat[m].max():.2f}), "
                f"longitude {v.lon[m].median():.2f} deg (worst {v.lon[m].max():.2f}), altitude {v.alt[m].median():.2f} km (worst {v.alt[m].max():.2f})")
    return v


# ---------------------------------------------------------------- dose map -------------

class DoseMap:
    """pm(place, altitude, time) = map(lat, lon + drift) * exp(k (alt - 545 km)) * strength(t)."""

    def __init__(self):
        self.nx, self.ny = int(round((BOX[1] - BOX[0]) / CELL[0])), int(round((BOX[3] - BOX[2]) / CELL[1]))
        self.k, self.drift, self.outside, self.t_ref = 0.01, 0.0, 1.0, 0.0
        self.s_t, self.s_v = np.array([0.0, 1.0]), np.array([1.0, 1.0])
        self.logm = np.zeros((self.ny, self.nx))

    def cell(self, lat, lon, t):
        lon = lon + self.drift * (t - self.t_ref) / (365.25 * 86400)
        fx, fy = (lon - BOX[0]) / CELL[0] - 0.5, (lat - BOX[2]) / CELL[1] - 0.5
        inside = (lon >= BOX[0]) & (lon < BOX[1]) & (lat >= BOX[2]) & (lat < BOX[3])
        return fx, fy, inside

    def place(self, lat, lon, t):
        """Map value by bilinear interpolation of the logarithm between cell centres."""
        fx, fy, inside = self.cell(lat, lon, t)
        x0, y0 = np.clip(np.floor(fx).astype(int), 0, self.nx - 2), np.clip(np.floor(fy).astype(int), 0, self.ny - 2)
        wx, wy = np.clip(fx - x0, 0, 1), np.clip(fy - y0, 0, 1)
        v = ((1 - wy) * ((1 - wx) * self.logm[y0, x0] + wx * self.logm[y0, x0 + 1]) + wy * ((1 - wx) * self.logm[y0 + 1, x0] + wx * self.logm[y0 + 1, x0 + 1]))
        return np.where(inside, np.exp(v), self.outside), inside

    def strength(self, t):
        return np.interp(t, self.s_t, self.s_v)

    def predict(self, lat, lon, alt, t):
        m, inside = self.place(lat, lon, t)
        return np.where(inside, m * np.exp(self.k * (alt - ALT0)) * self.strength(t), self.outside)

    def fit(self, d: pd.DataFrame, seg_weight=None, rounds=3):
        """``d``: time, lat, lon (-180..180), alt (km), pm, seg. ``seg_weight``: segments that take part."""
        use = np.ones(len(d), bool) if seg_weight is None else d.seg.isin(seg_weight).to_numpy()
        t, lat, lon, alt, pm = (d[c].to_numpy(float) for c in ("time", "lat", "lon", "alt", "pm"))
        self.t_ref = float(np.median(t))
        _, _, inside = self.cell(lat, lon, t)
        self.outside = float(pm[use & ~inside].mean())
        for _ in range(rounds):
            fx, fy, inside = self.cell(lat, lon, t)
            m = use & inside
            ix, iy = np.clip(np.round(fx[m]).astype(int), 0, self.nx - 1), np.clip(np.round(fy[m]).astype(int), 0, self.ny - 1)
            scale = np.exp(self.k * (alt[m] - ALT0)) * self.strength(t[m])
            num, den = np.zeros((self.ny, self.nx)), np.zeros((self.ny, self.nx))
            np.add.at(num, (iy, ix), pm[m])
            np.add.at(den, (iy, ix), scale)
            num_s, den_s = gaussian_filter(num, 0.6, mode="nearest"), gaussian_filter(den, 0.6, mode="nearest")
            self.logm = np.log(np.maximum(num_s / np.maximum(den_s, 1e-9), 0.3))
            self.logm[den_s < 1e-3] = np.log(max(self.outside, 0.3))
            # altitude: where the dose is, with the map and the strength as they stand
            base, _ = self.place(lat, lon, t)
            hot = m_full = use & inside & (base > 30)
            y = np.log(np.maximum(pm[hot], 0.5) / (base[hot] * self.strength(t[hot])))
            a = alt[hot] - ALT0
            w = base[hot]
            self.k = float(np.sum(w * (a - np.average(a, weights=w)) * y) / np.sum(w * (a - np.average(a, weights=w)) ** 2))
            # strength per segment, then smoothed over 30 d
            pred = base * np.exp(self.k * (alt - ALT0))
            g = pd.DataFrame({"seg": d.seg.to_numpy()[m_full], "pm": pm[m_full], "pred": pred[m_full], "t": t[m_full]}).groupby("seg").agg(pm=("pm", "sum"), pred=("pred", "sum"), t=("t", "mean"))
            g = g[g.pred > 2e4]
            ratio = (g.pm / g.pred).to_numpy()
            grid = np.arange(LAUNCH, t.max() + 20 * 86400, 5 * 86400.0)
            kern = np.exp(-0.5 * ((grid[:, None] - g.t.to_numpy()[None, :]) / (30 * 86400.0)) ** 2) * g.pred.to_numpy()[None, :]
            self.s_t, self.s_v = grid, (kern * ratio[None, :]).sum(1) / np.maximum(kern.sum(1), 1e-30)
            self.seg_ratio = pd.DataFrame({"t": g.t, "ratio": ratio, "smooth": np.interp(g.t, self.s_t, self.s_v), "dose": g.pm})
        return self


def table_for_map():
    df = pd.read_parquet(ROOT / "table.parquet", columns=["time", "pm", "lat", "lon", "alt"])
    df = df[np.isfinite(df.pm) & np.isfinite(df.lat)].copy()
    df["lon"] = (df.lon + 180) % 360 - 180
    df["alt"] = df.alt / 1000
    df["seg"] = np.concatenate([[0], np.cumsum(np.diff(df.time.to_numpy()) > 600)])
    return df


def stage_map():
    d = table_for_map()
    segs = np.unique(d.seg)
    log(f"{len(d)} recorded seconds in {len(segs)} segments; mean rate of the monitor {d.pm.mean():.1f}")
    best = None
    for drift in (0.0, 0.3, 0.6):
        dev = []
        for fold in (0, 1):
            m = DoseMap()
            m.drift = drift
            m.fit(d, seg_weight=segs[segs % 2 == fold])
            test = d[d.seg.isin(segs[segs % 2 != fold])]
            pred = m.predict(test.lat.to_numpy(), test.lon.to_numpy(), test.alt.to_numpy(), test.time.to_numpy())
            # doses of whole passages and of whole segments on the half left out
            hot = test.pm.to_numpy() > 20
            gap = np.concatenate([[0], np.cumsum(np.diff(test.time.to_numpy()[hot]) > 300)])
            p = pd.DataFrame({"g": gap, "pm": test.pm.to_numpy()[hot], "pred": pred[hot]}).groupby("g").sum()
            p = p[p.pm > 5e4]
            sg = pd.DataFrame({"seg": test.seg.to_numpy(), "pm": test.pm.to_numpy(), "pred": pred}).groupby("seg").sum()
            sg = sg[sg.pm > 3e5]
            dev.append((np.log(p.pred / p.pm).std(), np.log(p.pred / p.pm).mean(), len(p), np.log(sg.pred / sg.pm).std(), len(sg), m.k))
        dv = np.array(dev)
        log(f"   drift {drift:.1f} deg/yr west: on the half left out, dose of a passage predicted to {100 * dv[:, 0].mean():.1f}% (rms, {int(dv[:, 2].sum())} passages, "
            f"mean offset {100 * dv[:, 1].mean():+.1f}%), dose of a whole segment to {100 * dv[:, 3].mean():.1f}% ({int(dv[:, 4].sum())} segments); altitude {100 * dv[:, 5].mean():.2f}% per km")
        if best is None or dv[:, 0].mean() < best[0]:
            best = (dv[:, 0].mean(), drift)
    m = DoseMap()
    m.drift = best[1]
    m.fit(d)
    r = m.seg_ratio
    log(f"final map: drift {m.drift} deg/yr, altitude {100 * m.k:.2f}% per km, outside the map {m.outside:.2f}")
    log(f"strength per segment relative to the map: {r.ratio.min():.2f} to {r.ratio.max():.2f}; scatter around its 30 d mean {100 * np.std(np.log(r.ratio / r.smooth)):.1f}% "
        f"(weighted by dose {100 * np.sqrt(np.average(np.log(r.ratio / r.smooth) ** 2, weights=r.dose)):.1f}%)")
    yr = (m.s_t - LAUNCH) / (365.25 * 86400)
    log("strength over time (years since launch: value): " + "  ".join(f"{y:.1f}: {v:.3f}" for y, v in zip(yr[::18], m.s_v[::18])))
    return m, d


# ---------------------------------------------------------------- history --------------

def stage_history():
    s, a, c = load_orbit()
    m, d = stage_map()
    grid = np.arange(LAUNCH, d.time.max() + GRID, GRID)
    lat, lon, alt = position(grid, a, c)
    model = m.predict(lat, lon, alt, grid)
    # recorded dose where there is one: mean of the seconds in the grid step
    idx = np.clip(np.round((d.time.to_numpy() - LAUNCH) / GRID).astype(int), 0, len(grid) - 1)
    num, cnt = np.bincount(idx, d.pm.to_numpy(float), len(grid)), np.bincount(idx, minlength=len(grid))
    rec = cnt >= 5
    dose = np.where(rec, num / np.maximum(cnt, 1), model)
    log(f"\ngrid of {GRID:.0f} s since launch: {len(grid)} steps, recorded {100 * rec.mean():.1f}%; mean dose rate: recorded steps {dose[rec].mean():.1f}, "
        f"model at the same steps {model[rec].mean():.1f}, model elsewhere {model[~rec].mean():.1f}")
    day = ((grid - LAUNCH) // 86400).astype(int)
    daily = np.bincount(day, dose) / np.bincount(day)
    log(f"dose of a day (mean rate): median {np.median(daily):.1f}, 5% {np.quantile(daily, 0.05):.1f}, 95% {np.quantile(daily, 0.95):.1f}")
    out = {"time": d.time.to_numpy()}
    states = {}
    for k, tau in enumerate(TAUS):
        alpha = np.exp(-GRID / tau)
        for name, x in (("full", dose), ("model", model)):
            states[(name, k)] = lfilter([1 - alpha], [1, -alpha], x)
    tq = pd.read_parquet(ROOT / "table.parquet", columns=["time"]).time.to_numpy(float)
    res = pd.DataFrame({"time": tq})
    for (name, k), v in states.items():
        res[f"{'actf' if name == 'full' else 'actm'}_{k:02d}"] = np.interp(tq, grid, v).astype(np.float32)
    res["dose_model"] = np.interp(tq, grid, model).astype(np.float32)
    res.to_parquet(ROOT / "dose_history.parquet", index=False)
    np.savez_compressed(ROOT / "dose_grid.npz", t0=LAUNCH, step=GRID, dose=dose.astype(np.float32), model=model.astype(np.float32), recorded=rec)
    log(f"states with time constants {np.round(TAUS / 3600, 2)} h written to {ROOT / 'dose_history.parquet'}")


if __name__ == "__main__":
    {"orbit": stage_orbit, "map": stage_map, "history": stage_history}[sys.argv[1]]()
