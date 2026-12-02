"""The HE steps of HXMTDAS (HXMTSOFT v2.07), re-implemented on 1 s bins.

Each function names the task it follows. The source was read, not linked:

* ``hepical``: spike ("glitch") removal and Channel -> PI with the CALDB
  ``CHAN2PI_<det>`` tables (``hxmt_he_e2p_*.fits``);
* ``hegtigen``: EHK expression, high-voltage range and the geographic
  high-background map (``HESatPos``);
* ``hescreen``: pulse width 54-70, Event_Type 0, anticoincidence veto, GTI
  merged with the ``GTI_<det>`` extensions of the event file, intervals
  shorter than 10 s dropped. The Flag column is not used (the cut is commented
  out in hescreen.cxx);
* ``HEDeadTime``: dead fraction = DeadTime_PHODet_<det> / Length_Time_Cycle[det // 6].

Differences from HXMTDAS, all deliberate:

* nothing is cut in time. Every second is kept and the GTI conditions are
  stored as masks, because the background model also learns from seconds the
  standard screening rejects;
* GTI edges are rounded inwards to whole seconds;
* the random numbers of the PI conversion come from numpy, not ``hd_ran2``,
  so individual events can land in the neighbouring PI channel compared with
  hepical. The distribution is the same.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

N_DET = 18
N_CHAN = 256
BLIND_DET = 16
PULSE_WIDTH = (54, 70)

# hepical.par
GLITCH_TIMEDEL = 80e-6
GLITCH_EVTNUM = 5
GLITCH_DETNUM = 3
# hpipeline: hegtigen defaultexpr=NONE expr=...
EHK_EXPR = "ELV>10&&COR>8&&SAA_FLAG==0&&TN_SAA>300&&T_SAA>300&&ANG_DIST<=0.04"
# HE/refdata/herangefile.fits, extension HVExpr (the same for all detectors)
HV_RANGE = (-1200.0, -900.0)
# HESatPos.cxx: reject where the map rate of detector 0 exceeds this
SATPOS_MAX_RATE = 36.0
MIN_GTI_SECONDS = 10


# ----------------------------------------------------------------------------
# hepical
# ----------------------------------------------------------------------------

@dataclass
class Chan2Pi:
    """Probabilistic Channel -> PI table: ``pi[det, chan, k]`` with cumulative weights."""

    pi: np.ndarray       # int16 [det, chan, group], -1 where unused
    cum: np.ndarray      # float64 [det, chan, group], cumulative EFF, inf where unused
    n_grp: np.ndarray    # int16 [det, chan]
    source: str = ""


def load_chan2pi(path: Path) -> Chan2Pi:
    from astropy.io import fits

    with fits.open(path) as hdul:
        tables = [hdul[f"DET{d}"].data for d in range(N_DET)]
        width = max(int(t["N_GRP"].max()) for t in tables)
        pi = np.full((N_DET, N_CHAN, width), -1, np.int16)
        cum = np.full((N_DET, N_CHAN, width), np.inf)
        n_grp = np.zeros((N_DET, N_CHAN), np.int16)
        for d, t in enumerate(tables):
            if len(t) != N_CHAN:
                raise ValueError(f"{path}: DET{d} has {len(t)} rows, expected {N_CHAN}")
            for row in t:
                c, n = int(row["CHAN"]), int(row["N_GRP"])
                n_grp[d, c] = n
                pi[d, c, :n] = row["PI"][:n]
                cum[d, c, :n] = np.cumsum(row["EFF"][:n])
    return Chan2Pi(pi, cum, n_grp, source=Path(path).name)


def chan_to_pi(det: np.ndarray, chan: np.ndarray, table: Chan2Pi, rng: np.random.Generator) -> np.ndarray:
    """PI of each event; -1 where the channel has no PI (as HEPiConvert::piCal)."""
    u = rng.random(len(det))
    k = (u[:, None] > table.cum[det, chan]).sum(axis=1)
    valid = k < table.n_grp[det, chan]
    out = table.pi[det, chan, np.minimum(k, table.pi.shape[2] - 1)].astype(np.int16)
    out[~valid] = -1
    return out


def flag_glitches(time: np.ndarray, det: np.ndarray, eligible: np.ndarray,
                  timedel: float = GLITCH_TIMEDEL, evtnum: int = GLITCH_EVTNUM,
                  detnum: int = GLITCH_DETNUM) -> np.ndarray:
    """Spike events of hepical: True for events to remove. ``time`` must be sorted.

    A spike is a run of at least ``evtnum`` consecutive events of one detector,
    each within ``timedel`` of the previous one. Events with ``eligible`` False
    (Event_Type 1) are skipped. Spikes that are simultaneous in ``detnum`` or
    more detectors are particle showers, not electronics, and are kept.
    """
    flag = np.zeros(len(time), bool)
    for d in range(N_DET):
        idx = np.flatnonzero((det == d) & eligible)
        if len(idx) < evtnum:
            continue
        close = np.diff(time[idx]) <= timedel
        edge = np.diff(np.concatenate(([0], close.view(np.int8), [0])))
        start, stop = np.flatnonzero(edge == 1), np.flatnonzero(edge == -1)  # events start..stop
        long = (stop - start) >= evtnum - 1
        if not long.any():
            continue
        mark = np.zeros(len(idx) + 1, np.int32)
        np.add.at(mark, start[long], 1)
        np.add.at(mark, stop[long] + 1, -1)
        flag[idx[np.cumsum(mark[:-1]) > 0]] = True
    g = np.flatnonzero(flag)
    if len(g):
        cluster = np.concatenate(([0], np.cumsum(np.diff(time[g]) > timedel + 10e-6)))
        pairs = np.unique(cluster * N_DET + det[g])
        n_det = np.bincount(pairs // N_DET, minlength=cluster[-1] + 1)
        flag[g[n_det[cluster] >= detnum]] = False
    return flag


# ----------------------------------------------------------------------------
# hegtigen, hescreen, dead time: all on the 1 s grid
# ----------------------------------------------------------------------------

def both_ends(ok: np.ndarray) -> np.ndarray:
    """Bin [T, T+1) is good when the samples at T and at T+1 both are.

    HXMTDAS puts the GTI edge half-way between a good and a bad sample
    (prefr = postfr = 0.5); rounding inwards to whole bins gives this rule.
    The last bin has no following sample and takes its own.
    """
    ok = np.asarray(ok, bool)
    nxt = np.concatenate((ok[1:], ok[-1:]), axis=0)
    return ok & nxt


def ehk_ok(hk) -> np.ndarray:
    """``EHK_EXPR`` evaluated per sample. NaN compares False, as a missing row should."""
    c = lambda n: hk[f"EHK.{n}"].to_numpy(float)
    return ((c("ELV") > 10) & (c("COR") > 8) & (c("SAA_FLAG") == 0) & (c("TN_SAA") > 300)
            & (c("T_SAA") > 300) & (c("ANG_DIST") <= 0.04))


def hv_ok(hk) -> np.ndarray:
    """[sample, det]: high voltage inside the working range."""
    hv = np.stack([hk[f"HE_HV.HE_HV_PHODet.HV_PHODet_{d}"].to_numpy(float) for d in range(N_DET)], axis=1)
    return (hv >= HV_RANGE[0]) & (hv <= HV_RANGE[1])


def load_satpos_maps(refdata: Path) -> tuple[np.ndarray, np.ndarray]:
    """Ascending and descending rate maps, [18 latitude bins, 72 longitude bins]."""
    read = lambda n: np.loadtxt(Path(refdata) / n).reshape(18, 72)
    return read("HE_D0_C26-255_Ascend_PHA_Map.txt"), read("HE_D0_C26-255_Descend_PHA_Map.txt")


def satpos_ok(lon: np.ndarray, lat: np.ndarray, ascend: np.ndarray, descend: np.ndarray) -> np.ndarray:
    """HESatPos: the 5 x 5 degree map cell under the satellite is not a high-background cell."""
    lon, lat = np.asarray(lon, float), np.asarray(lat, float)
    bad = ~(np.isfinite(lon) & np.isfinite(lat))
    lat0, lon0 = np.where(bad, 0.0, lat), np.where(bad, 0.0, lon)
    # direction from the previous sample; the first sample looks forward
    dlat = np.diff(lat0, prepend=lat0[:1])
    if len(lat0) > 1:
        dlat[0] = lat0[1] - lat0[0]
    i = np.clip(((lat0 + 45) / 5).astype(int), 0, 17)
    j = np.clip((lon0 / 5).astype(int), 0, 71)
    rate = np.where(dlat >= 0, ascend[i, j], descend[i, j])
    return (rate <= SATPOS_MAX_RATE) & ~bad


def live_fraction(hk) -> np.ndarray:
    """[second, det]: 1 - dead fraction. NaN where the dead-time table has no row."""
    out = np.full((len(hk), N_DET), np.nan, np.float32)
    for d in range(N_DET):
        dead = hk[f"HE_DTime.HE_DeadTime.DeadTime_PHODet_{d}"].to_numpy(float)
        cycle = hk[f"HE_DTime.HE_DeadTime.Length_Time_Cycle_{d // 6}"].to_numpy(float)
        ok = cycle > 0
        out[ok, d] = 1.0 - dead[ok] / cycle[ok]
    return out


def interval_coverage(start: np.ndarray, stop: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Fraction of each bin [grid, grid + 1) covered by the intervals."""
    out = np.zeros(len(grid))
    for a, b in zip(np.asarray(start, float), np.asarray(stop, float)):
        lo = np.clip(a - grid, 0.0, 1.0)
        hi = np.clip(b - grid, 0.0, 1.0)
        out += np.clip(hi - lo, 0.0, 1.0)
    return np.clip(out, 0.0, 1.0)


def read_event_gti(evt_path: Path, grid: np.ndarray) -> np.ndarray:
    """[second, det]: coverage by the ``GTI_<det>`` extensions of the event file. 0 if absent."""
    from astropy.io import fits

    out = np.zeros((len(grid), N_DET), np.float32)
    with fits.open(evt_path, memmap=True) as hdul:
        for d in range(N_DET):
            if f"GTI_{d}" in hdul:
                g = hdul[f"GTI_{d}"].data
                out[:, d] = interval_coverage(g.field(0), g.field(1), grid)
    return out


def drop_short_runs(good: np.ndarray, min_len: int = MIN_GTI_SECONDS) -> np.ndarray:
    """Clear runs of True shorter than ``min_len`` along axis 0."""
    good = np.asarray(good, bool).copy()
    cols = good.reshape(len(good), -1)
    for k in range(cols.shape[1]):
        edge = np.diff(np.concatenate(([0], cols[:, k].view(np.int8), [0])))
        for a, b in zip(np.flatnonzero(edge == 1), np.flatnonzero(edge == -1)):
            if b - a < min_len:
                cols[a:b, k] = False
    return cols.reshape(good.shape)


def quality(hk, evt_gti: np.ndarray, satpos_maps=None) -> dict[str, np.ndarray]:
    """GTI masks and live time on the 1 s grid of ``hk`` (one row per second).

    ``good`` is the HXMTDAS-equivalent selection: every condition holds for the
    whole second and the run lasts at least 10 s.
    """
    ehk = both_ends(ehk_ok(hk))
    hv = both_ends(hv_ok(hk))
    if satpos_maps is not None:
        sat = satpos_ok(hk["EHK.SAT_LON"].to_numpy(float), hk["EHK.SAT_LAT"].to_numpy(float), *satpos_maps)
    else:
        sat = np.ones(len(hk), bool)
    live = live_fraction(hk)
    good = ehk[:, None] & sat[:, None] & hv & (evt_gti >= 1.0) & np.isfinite(live)
    return {"ehk": ehk, "satpos": sat, "hv": hv, "evt": evt_gti.astype(np.float32),
            "good": drop_short_runs(good), "live": live}
