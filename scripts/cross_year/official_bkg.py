"""The official HE background (hebkgmap of HXMTSOFT 2.07) on the held-out observations, next to ours.

    python -I scripts/cross_year/official_bkg.py <hold-out predictions> <table.parquet> <reduced directory>
           <raw-channel spectra> <CALDB>/data/hxmt/bkg/hebkg <output directory>

This is a re-implementation of the spectral branch of ``hebkgmap``, written from its source and
using its reference files, not a run of the official script; the steps and their line numbers in
``hxmt/HXMTBKG/soft/hebkgmap``:

1. the good seconds are cut into runs inside one cell of 5 x 5 degrees in longitude and latitude,
   ascending and descending orbits apart (Read_EHKfile, 1112);
2. for every run the model spectrum of each detector in raw channels is the map of the cell minus
   the long-term component interpolated to the time of the observation (Read_decay_ad 900,
   Calculate_background 1253), times the length of the run;
3. the spectrum of the blind detector in the run, corrected for dead time, divided by its model
   gives a factor per channel; each detector's model is multiplied by the factor of the
   corresponding channel (pha_channel_correspond.txt; 1336-1395);
4. the runs are summed, and each detector is scaled so that its channels 220 to the end agree
   with what it recorded in the same time (1747-1770);
5. raw channels are turned into PI with the matrix of each detector, and the detectors are
   summed weighted by their live time (Bkgspec_pha2pi, 1427).

Two choices here favour the official model: the seconds in cells without a map are left out of
the comparison for both models, and a whole observation (or a piece of 1 ks) is treated as one
exposure, so that the scaling of step 4 uses all its counts.

The statistical error of the official estimate (counts of the blind detector, counts above
channel 220) is found by drawing those counts again.
"""

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits

from neubach.data import dataset as D
from neubach.eval.systematics import intrinsic_dispersion

warnings.simplefilter("ignore", pd.errors.PerformanceWarning)
log = lambda s="": print(s, flush=True)  # noqa: E731
N_DET, N_CH, BLIND = 18, 256, 16
SCI = D.SCIENCE_DET
COR_END = 256 - np.array([8, 0, 9, 0, 1, 0, 0, 5, 8, 0, 3, 3, 4, 6, 11, 4, 0, 5])     # hebkgmap 1603
PERIODS = ((205027132, "20170615-20180630"), (320716732, "20180701-20220228"),          # hebkgmap 1609-1617
           (410313532, "20220301-20241231"), (np.inf, "20250101-20261101"))
DRAWS = 40
kev = D.pi_to_kev(D.SPEC_EDGES)
NB = D.N_SPEC
S = [f"s_{i:02d}" for i in range(NB)]
P = [f"p_{i:02d}" for i in range(NB)]


class Reference:
    """Maps, long-term component and conversion tables of hebkgmap, read once per period."""

    def __init__(self, path: Path):
        self.path = path
        self.corr = np.loadtxt(path / "pha_channel_correspond.txt").astype(int)          # [channel, detector]
        self.matrix = np.stack([np.loadtxt(path / "he_pha_to_pi_matrix" / f"he_pha_to_pi_matrix_{d}.txt") for d in range(N_DET)])
        self.syserr = np.loadtxt(path / "he_pha_to_pi_matrix" / "sys_error_he_r0.txt")       # [PI, (index, keV, a, b)]
        self.cache = {}
        self.cache_err = {}

    def period(self, t: float):
        name = next(n for limit, n in PERIODS if t <= limit)
        if name not in self.cache:
            with fits.open(self.path / f"HE_bkgmap_{name}.FITS") as f:
                maps = np.stack([np.asarray(f[1].data["SPEC"], float), np.asarray(f[2].data["SPEC"], float)])
            with fits.open(self.path / f"HE_decay_{name}.FITS") as f:
                decay = [(np.asarray(f[k].data["TT_TIME"], float), np.asarray(f[k].data["SPEC_DECAY"], float)) for k in (1, 2)]
            self.cache = {name: (maps, decay)}                                              # one period in memory at a time
        return self.cache[name]

    def map_error(self, t_obs: float):
        """Error of the maps [ascending or descending, cell, detector, channel] (column ERR_SPEC)."""
        name = next(n for limit, n in PERIODS if t_obs <= limit)
        if name not in self.cache_err:
            with fits.open(self.path / f"HE_bkgmap_{name}.FITS") as f:
                self.cache_err = {name: np.stack([np.asarray(f[k].data["ERR_SPEC"], np.float32) for k in (1, 2)]).reshape(2, -1, N_DET, N_CH)}
        return self.cache_err[name]

    def model(self, t_obs: float):
        """Model rate [ascending or descending, cell, detector, channel] at the time of the observation."""
        maps, decay = self.period(t_obs)
        out = []
        for k in (0, 1):
            time, spec = decay[k]
            i = np.clip(np.searchsorted(time, t_obs), 1, len(time) - 1)
            w = np.clip((t_obs - time[i - 1]) / (time[i] - time[i - 1]), 0.0, 1.0)         # np.interp, held at the ends
            m = maps[k] - ((1 - w) * spec[i - 1] + w * spec[i])[None, :]
            m = np.where(m > 950, m - 999, m)                                               # 1284-1285
            out.append(m.reshape(-1, N_DET, N_CH))
        return np.stack(out), maps.reshape(2, -1, N_DET, N_CH)[:, :, BLIND].mean(axis=2) > 900   # cells without a map


def cells(lon, lat, descending):
    return (lon / 5.0).astype(int) + ((lat + 45.0) / 5.0).astype(int) * 72, descending.astype(int)


def official(ref: Reference, time, lon, lat, descending, dead16, pha, rng=None, draws=0):
    """Background counts [draw, detector, PI] for the given seconds (time ordered), in the live time
    of each detector. ``pha`` [second, detector, channel]. Draw 0 is the estimate itself; the others
    have the counts of the blind detector and those above channel 220 drawn again."""
    cell, kind = cells(lon, lat, descending)
    flag = cell + 1296 * kind
    start = np.flatnonzero(np.r_[True, np.diff(flag) != 0])
    stop = np.r_[start[1:], len(flag)]
    model, _ = ref.model(float(np.mean(time[start])))
    m = model[kind[start], cell[start]]                                                     # [run, detector, channel]
    expo = (stop - start).astype(float)
    blind = np.add.reduceat(pha[:, BLIND].astype(float), start, axis=0)                     # [run, channel]
    dtc = np.add.reduceat(dead16, start) / expo
    mb = m[:, BLIND] * expo[:, None]
    mb = np.where(np.abs(mb) < 1e-7, 1e-7, mb)
    observed = pha.sum(axis=0).astype(float)                                                # [detector, channel]
    hi = np.array([observed[d, 220:COR_END[d]].sum() for d in range(N_DET)])
    span = time[stop - 1] - time[start] + 1
    out = []
    for k in range(draws + 1):
        b = blind if k == 0 else rng.poisson(blind).astype(float)
        h = hi if k == 0 else rng.poisson(hi).astype(float)
        r = b / (1 - dtc)[:, None] / mb
        ok = (r.sum(axis=1) > 0) & (span > 1)                                               # 1354
        spec = np.zeros((N_DET, N_CH))
        for d in range(N_DET):
            spec[d] = ((m[ok, d] * expo[ok, None]) * r[ok][:, ref.corr[:, d]]).sum(axis=0)
        spec[:, 9:21] = 0.0                                                                 # 1396
        scale = h / np.array([spec[d, 220:COR_END[d]].sum() for d in range(N_DET)])
        out.append(np.einsum("dk,dkj->dj", spec * scale[:, None], ref.matrix))
    return np.array(out)


def gather(obsid, g, reduced, pha_dir, columns):
    """The seconds ``g`` of one observation with what hebkgmap needs: position, direction of the orbit,
    dead fraction of the blind detector and the raw-channel spectra [second, detector, channel]."""
    parts, cubes = [], []
    for exp_id, e in g.groupby("exp_id", sort=False):
        file = pha_dir / f"{exp_id}.npz"
        if not file.exists():
            log(f"{obsid}: no raw-channel spectra of {exp_id}, {len(e)} s left out")
            continue
        z = np.load(file)
        idx = np.searchsorted(z["time"], e.time.to_numpy())
        assert np.array_equal(z["time"][idx], e.time.to_numpy())
        hk = pd.read_parquet(reduced / obsid / f"{exp_id}_hk.parquet",
                             columns=["time", "EHK.SAT_LON", "EHK.SAT_LAT", f"HE_DTime.HE_DeadTime.DeadTime_PHODet_{BLIND}",
                                      "HE_DTime.HE_DeadTime.Length_Time_Cycle_2"])
        lat_all = hk["EHK.SAT_LAT"].to_numpy(float)
        desc = np.r_[np.diff(lat_all) < 0, False]                                       # 1127-1131
        desc[-1] = desc[-2]
        j = np.searchsorted(hk.time.to_numpy(), e.time.to_numpy())
        parts.append(pd.DataFrame({
            "time": e.time.to_numpy(), "lon": hk["EHK.SAT_LON"].to_numpy(float)[j], "lat": lat_all[j], "desc": desc[j],
            "dead": (hk.iloc[:, 3].to_numpy(float) / hk.iloc[:, 4].to_numpy(float))[j], "live": e.live.to_numpy(float),
            "exp": exp_id}).assign(**{c: e[c].to_numpy() for c in columns}))
        cubes.append(z["counts"][idx])
    if not parts:
        return None, None
    return pd.concat(parts, ignore_index=True), np.concatenate(cubes)


def band_matrix(ref: Reference, lo: int, hi: int):
    """[detector, channel]: share of a raw channel that lands in PI ``lo`` to ``hi`` - 1."""
    return ref.matrix[:, :, lo:hi].sum(axis=2)


def gauss_filter(x, y, a):
    w = np.exp(-(x[:, None] - x[None, :]) ** 2 / (2 * a ** 2))                              # GaussFilter, 670
    return (w * y[None, :]).sum(axis=1) / w.sum(axis=1)


def official_lc(ref: Reference, time, lon, lat, dead16, pha, bands, rng=None, draws=0, step=16, centre=True, direction=None):
    """Background light curve of hebkgmap (branch ``lc``, 1840-2107) at the given seconds (time ordered,
    the good time of one exposure): rate of the science detectors together, counts per second of
    elapsed time, [draw, band, second], and which seconds lie in a bin that has a model.
    ``bands``: pairs of PI limits.

    The good time is cut into bins of 16 s (Read_EHKfile_lc, 1161); bins with fewer than 8 good seconds
    are dropped. In every bin the model of the cell is corrected channel by channel with the blind
    detector, as for spectra, with the counts of that bin alone (17 s of events for 16 s of model, which
    the factor 16/17 at the end takes out again, 2094). Each detector is scaled once per observation by
    its counts in channels 220 to the end. The curve is smoothed with Gaussians of 100 s and 200 s
    (2067-2070) and interpolated to the wanted times. hebkgmap gives a bin the time of its start (1273);
    with ``centre`` the middle is used, which changes nothing measurable (scatter 2.34% either way).
    Left out: the weights of the detectors by their dead time (1571), which differ from 1 by less than
    the dead-time differences between detectors."""
    t0 = time.min()
    n = int((time.max() - t0) / step)
    if n < 2:
        return None
    k = np.floor((time - t0) / step).astype(int)
    inside = k < n
    count = np.bincount(k[inside], minlength=n)
    keep = count >= step / 2
    if keep.sum() < 2:
        return None
    mean = lambda v: np.bincount(k[inside], weights=v[inside], minlength=n)[keep] / count[keep]  # noqa: E731
    blon, blat, expo = mean(lon), mean(lat), count[keep].astype(float)
    low = t0 + step * np.flatnonzero(keep)
    # 1231-1234: the direction of the orbit is the sign of the latitude step to the next kept bin, so the last
    # bin before a gap in the good time gets it from the first bin after the gap. With ``direction`` (descending,
    # per second, from consecutive EHK rows) the true one is used instead: not what hebkgmap does.
    desc = np.r_[np.diff(blat) < 0, False]
    desc[-1] = desc[-2]
    if direction is not None:
        desc = mean(direction.astype(float)) > 0.5
    cell, kind = cells(blon, blat, desc)
    model, empty = ref.model(float(np.mean(low)))
    valid = ~empty[kind, cell]                               # bins in cells without a map are left out (hebkgmap keeps them)
    if valid.sum() < 2:
        return None
    low, expo, cell, kind = low[valid], expo[valid], cell[valid], kind[valid]
    m = model[kind, cell]                                                                   # [bin, detector, channel]
    # events and dead time of [low, low + 17) (998, 867)
    a, b = np.searchsorted(time, low), np.searchsorted(time, low + step + 1)
    window = lambda v: (lambda c: c[b] - c[a])(np.concatenate([np.zeros((1,) + v.shape[1:]), np.cumsum(v, axis=0, dtype=float)]))  # noqa: E731
    blind = window(pha[:, BLIND])                                                           # [bin, channel]
    hi = window(np.stack([pha[:, d, 220:COR_END[d]].sum(axis=1) for d in range(N_DET)], axis=1)).sum(axis=0)
    dtc = window(dead16) / np.maximum(b - a, 1)
    mb = m[:, BLIND] * expo[:, None]
    mb = np.where(np.abs(mb) < 1e-7, 1e-7, mb)
    share = np.stack([band_matrix(ref, lo, up) for lo, up in bands])                        # [band, detector, channel]
    out = []
    for i in range(draws + 1):
        bl = blind if i == 0 else rng.poisson(blind).astype(float)
        h = hi if i == 0 else rng.poisson(hi).astype(float)
        r = bl / (1 - dtc)[:, None] / mb
        spec = np.stack([m[:, d] * expo[:, None] * r[:, ref.corr[:, d]] for d in range(N_DET)], axis=1)
        spec[:, :, 9:21] = 0.0
        scale = h / np.array([spec[:, d, 220:COR_END[d]].sum() for d in range(N_DET)])
        rate = np.einsum("tdk,bdk->bt", spec[:, SCI] * scale[None, SCI, None], share[:, SCI]) / expo[None, :]
        curve = []
        for y in rate:
            smooth = gauss_filter(low, y, 100.0)
            smooth = smooth + gauss_filter(low, y - smooth, 200.0)
            curve.append(np.interp(time + 0.5, low + (step / 2 if centre else 0.0), smooth) * (1 - 1 / 17))
        out.append(curve)
    j = np.clip(np.searchsorted(low, time, side="right") - 1, 0, len(low) - 1)
    return np.array(out), (time >= low[j]) & (time < low[j] + step)                         # seconds inside a bin with a model


def official_error(ref: Reference, time, lon, lat, descending, dead16, pha, live_seconds):
    """Error of the background spectrum as hebkgmap writes it in STAT_ERR, counts [PI] for the science
    detectors together, in two parts: statistical and the systematic term of the reference files.

    Statistical (1336-1413, 1756, 1770, 1471, 1486): per run and raw channel the error of the map times the
    blind-detector factor, and the Poisson error of the blind-detector counts times the model, in quadrature;
    runs in quadrature; channels to PI through the matrix (a plain sum, as in the script); detectors in
    quadrature. Channels 9-20 carry an error of 1 count per run, as in the script.
    Systematic (1494-1502): 10^a (T / 1 ks)^b per cent of the background, a and b per PI channel from
    sys_error_he_r0.txt, T the live exposure. STAT_ERR is the two in quadrature."""
    cell, kind = cells(lon, lat, descending)
    flag = cell + 1296 * kind
    start = np.flatnonzero(np.r_[True, np.diff(flag) != 0])
    stop = np.r_[start[1:], len(flag)]
    t_obs = float(np.mean(time[start]))
    model, _ = ref.model(t_obs)
    m = model[kind[start], cell[start]]
    me = ref.map_error(t_obs)[kind[start], cell[start]].astype(float)
    expo = (stop - start).astype(float)
    blind = np.add.reduceat(pha[:, BLIND].astype(float), start, axis=0)
    dtc = np.add.reduceat(dead16, start) / expo
    mb = m[:, BLIND] * expo[:, None]
    mb = np.where(np.abs(mb) < 1e-7, 1e-7, mb)
    b = blind / (1 - dtc)[:, None]
    r, re = b / mb, np.sqrt(b) / mb
    span = time[stop - 1] - time[start] + 1
    ok = (r.sum(axis=1) > 0) & (span > 1)
    observed = pha.sum(axis=0).astype(float)
    spec, err = np.zeros((N_DET, N_CH)), np.zeros((N_DET, N_CH))
    for d in range(N_DET):
        c = ref.corr[:, d]
        md = m[ok, d] * expo[ok, None]
        spec[d] = (md * r[ok][:, c]).sum(axis=0)
        e = np.hypot(r[ok][:, c] * me[ok, d] * expo[ok, None], re[ok][:, c] * md)
        e[:, 9:21] = 1.0
        err[d] = np.sqrt((e ** 2).sum(axis=0))
    spec[:, 9:21] = 0.0
    scale = np.array([observed[d, 220:COR_END[d]].sum() / spec[d, 220:COR_END[d]].sum() for d in range(N_DET)])
    pi = np.einsum("dk,dkj->dj", spec * scale[:, None], ref.matrix)
    stat = np.sqrt((np.einsum("dk,dkj->dj", err * scale[:, None], ref.matrix)[SCI] ** 2).sum(axis=0))
    sys_ = pi[SCI].sum(axis=0) * 10 ** ref.syserr[:, 2] * (live_seconds / 1000.0) ** ref.syserr[:, 3] / 100.0
    return stat, sys_


def rebin_error(err_pi):
    """Errors of PI channels to the 39 bins, in quadrature (as grouping in XSPEC does)."""
    c = np.concatenate([[0.0], np.cumsum(np.asarray(err_pi) ** 2)])
    return np.sqrt(np.diff(c[D.SPEC_EDGES]))


def rebin(pi_counts):
    """[..., detector, PI] -> the 39 bins, summed over the science detectors."""
    c = np.concatenate([np.zeros(pi_counts.shape[:-2] + (1,)), np.cumsum(pi_counts[..., SCI, :].sum(axis=-2), axis=-1)], axis=-1)
    return np.diff(c[..., D.SPEC_EDGES], axis=-1)


def pieces(exposure, texp):
    """Index of the piece of ``texp`` seconds each second falls in; -1 for the incomplete last one."""
    before = np.cumsum(exposure) - exposure
    g = np.floor(before / texp).astype(int)
    total = np.bincount(g, weights=exposure)
    return np.where(total[g] >= 0.999 * texp, g, -1)


def dispersion(obs, prd, extra_var=None):
    """Bias and intrinsic scatter of (obs - prd) / prd, in per cent; the statistical error is the
    counting noise of the observed counts, plus ``extra_var`` (variance of the estimate itself)."""
    var = np.maximum(prd, 1.0) + (0.0 if extra_var is None else extra_var)
    r = intrinsic_dispersion((obs - prd) / prd, np.sqrt(var) / prd)
    return 100 * r.bias, 100 * r.sigma_sys, 100 * r.sigma_sys_lo, 100 * r.sigma_sys_hi


def main():
    pred_file, table, reduced, pha_dir, refdir, out = (Path(a) for a in sys.argv[1:7])
    out.mkdir(parents=True, exist_ok=True)
    pred = pd.read_parquet(pred_file)
    pred = pred[pred.mask_good].sort_values("time").reset_index(drop=True)
    SB = [f"sb_{i:02d}" for i in range(NB)]
    exp = pd.read_parquet(table, columns=["time", "exp_id"] + SB)
    pred = pred.merge(exp, on="time", how="left")
    ref = Reference(refdir)
    rng = np.random.default_rng(5)

    units = {"observation": None, "1 ks": 1000.0, "2 ks": 2000.0, "4 ks": 4000.0}
    rows = {u: [] for u in units}
    blind_check = []
    dropped = 0
    for obsid, g in pred.groupby("obsid", sort=False):
        t, pha = gather(obsid, g, reduced, pha_dir, S + P + SB)
        if t is None:
            continue
        # seconds in cells for which the map of the period holds no model are left out for both
        _, empty = ref.model(float(t.time.mean()))
        cell, kind = cells(t.lon.to_numpy(), t.lat.to_numpy(), t.desc.to_numpy())
        keep = ~empty[kind, cell]
        dropped += int((~keep).sum())
        t, pha = t[keep].reset_index(drop=True), pha[keep]
        if t.live.sum() < 300:
            continue
        for unit, texp in units.items():
            group = np.zeros(len(t), int) if texp is None else pieces(t.live.to_numpy(), texp)
            for k in np.unique(group[group >= 0]):
                m = group == k
                x = t[m]
                full = official(ref, x.time.to_numpy(), x.lon.to_numpy(), x.lat.to_numpy(), x.desc.to_numpy(), x.dead.to_numpy(),
                                pha[m], rng, DRAWS)
                b = rebin(full)
                stat_err = sys_err = np.zeros(NB)
                if texp is None:      # self-consistency: the estimate for the blind detector is its own spectrum
                    c = np.concatenate([[0.0], np.cumsum(full[0, BLIND])])
                    blind_check.append((np.diff(c[D.SPEC_EDGES]), x[SB].to_numpy().sum(0)))
                    stat_err, sys_err = (rebin_error(e) for e in official_error(ref, x.time.to_numpy(), x.lon.to_numpy(), x.lat.to_numpy(), x.desc.to_numpy(),
                                                                                x.dead.to_numpy(), pha[m], float(x.live.sum())))
                rows[unit].append({"obsid": obsid, "piece": int(k), "start": float(x.time.min()), "exposure": float(x.live.sum()),
                                   "seconds": int(m.sum()), "obs": x[S].to_numpy().sum(0), "ours": x[P].to_numpy().sum(0),
                                   "official": b[0], "official_var": b[1:].var(axis=0),
                                   "official_draws": b[1:], "official_stat": stat_err, "official_sys": sys_err})
        log(f"{obsid}: {len(t)} s, 26-100 keV observed / ours / official: "
            + " / ".join(f"{rows['observation'][-1][k][kev[1:] <= 102.5].sum() / t.live.sum():.1f}" for k in ("obs", "ours", "official")))
    log(f"\n{dropped} s in cells without a map left out")
    est, seen = (np.sum([b[k] for b in blind_check], axis=0) for k in (0, 1))
    lo_bins = kev[1:] <= 102.5
    log(f"self-consistency, blind detector, estimate / observed: 26-100 keV {est[lo_bins].sum() / seen[lo_bins].sum():.4f}, "
        f"above {est[~lo_bins].sum() / seen[~lo_bins].sum():.4f}; single bins {np.min(est / seen):.3f} to {np.max(est / seen):.3f}, "
        f"rms of the deviation {100 * np.std(est / seen - 1):.2f}% (counting noise of a bin {100 / np.sqrt(np.median(seen)):.2f}%)")

    bands = {"26-100 keV": kev[1:] <= 102.5, "100-150 keV": (kev[:-1] >= 102.5) & (kev[1:] <= 154), "150-258 keV": kev[:-1] >= 150}
    summary = {}
    for unit, rr in rows.items():
        if len(rr) < 4:
            continue
        obs, ours, off = (np.array([r[k] for r in rr]) for k in ("obs", "ours", "official"))
        draws = np.array([r["official_draws"] for r in rr])                                 # [piece, draw, bin]
        expo = np.array([r["exposure"] for r in rr])
        log(f"\n=== {unit}: {len(rr)} pieces, exposure median {np.median(expo):.0f} s, total {expo.sum() / 1e3:.0f} ks ===")
        log("bias and scatter beyond the counting noise of the observed counts (per cent of the background); for the official model also")
        log("with the statistical error of its own estimate taken out (intrinsic)")
        summary[unit] = {"pieces": len(rr), "exposure_median": float(np.median(expo))}
        for name, b in bands.items():
            o, a, f = obs[:, b].sum(1), ours[:, b].sum(1), off[:, b].sum(1)
            v = draws[:, :, b].sum(2).var(axis=1)
            ra, rf, ri = dispersion(o, a), dispersion(o, f), dispersion(o, f, v)
            log(f"  {name:>12}: ours {ra[0]:+.2f}% / {ra[1]:.2f}% ({ra[2]:.2f}-{ra[3]:.2f});  official {rf[0]:+.2f}% / {rf[1]:.2f}% ({rf[2]:.2f}-{rf[3]:.2f}), "
                f"intrinsic {ri[1]:.2f}% ({ri[2]:.2f}-{ri[3]:.2f}); its statistical error {100 * np.median(np.sqrt(v) / f):.2f}%")
            summary[unit][name] = {"ours": ra, "official": rf, "official_intrinsic": ri, "official_stat": float(100 * np.median(np.sqrt(v) / f))}
            if name != "150-258 keV":
                # ours with the level taken from the top band of the same spectrum, as the official model takes it from
                # the channels above 220: the slope of the residual on that of 150-258 keV, from the other pieces
                top = bands["150-258 keV"]
                rh = (obs[:, top].sum(1) - ours[:, top].sum(1)) / ours[:, top].sum(1)
                rl = (o - a) / a
                others = ~np.eye(len(o), dtype=bool)
                slope = np.array([(rl[m] @ rh[m]) / (rh[m] @ rh[m]) for m in others])
                rv = dispersion(o, a * (1 + slope * rh))
                log(f"  {'':>12}  ours with the level from 150-258 keV: {rv[0]:+.2f}% / {rv[1]:.2f}% ({rv[2]:.2f}-{rv[3]:.2f}), slope {np.median(slope):.2f}")
                summary[unit][name]["ours_level"] = rv
        per = {"ours": [], "official": [], "official_intrinsic": []}
        for i in range(NB):
            per["ours"].append(dispersion(obs[:, i], ours[:, i])[:2])
            per["official"].append(dispersion(obs[:, i], off[:, i])[:2])
            per["official_intrinsic"].append(dispersion(obs[:, i], off[:, i], draws[:, :, i].var(axis=1))[:2])
        per = {k: np.array(v) for k, v in per.items()}
        lo = kev[1:] <= 102.5
        for k, v in per.items():
            log(f"  single bins, {k:>18}: scatter median {np.median(v[lo, 1]):.2f}% below 100 keV, {np.median(v[~lo, 1]):.2f}% above; "
                f"bias rms {np.sqrt((v[lo, 0] ** 2).mean()):.2f}% / {np.sqrt((v[~lo, 0] ** 2).mean()):.2f}%, range {v[:, 0].min():+.1f} to {v[:, 0].max():+.1f}%")
        summary[unit]["bins"] = {k: v.tolist() for k, v in per.items()}
        # chi2 of the whole spectrum with counting noise alone (and, for the official, its own statistical error)
        c_ours = ((obs - ours) ** 2 / np.maximum(ours, 1)).sum(1)
        c_off = ((obs - off) ** 2 / (np.maximum(off, 1) + draws.var(axis=1))).sum(1)
        log(f"  chi2 of the 39 bins with statistical errors only: ours median {np.median(c_ours):.0f}, official {np.median(c_off):.0f}")
        summary[unit]["chi2"] = {"ours": float(np.median(c_ours)), "official": float(np.median(c_off))}
        np.savez(out / f"official_{unit.replace(' ', '')}.npz", obs=obs, ours=ours, official=off, official_var=draws.var(axis=1), exposure=expo,
                 official_stat=np.array([r["official_stat"] for r in rr]), official_sys=np.array([r["official_sys"] for r in rr]),
                 obsid=np.array([r["obsid"] for r in rr]), start=np.array([r["start"] for r in rr]))
    json.dump(summary, open(out / "official_summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
