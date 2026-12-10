"""Per-second training table for the HE band-wise baseline (M1).

Reads the reduced exposures (``<exp>_he.h5`` and ``<exp>_hk.parquet``) and builds
one row per second with band counts and a binned spectrum summed over the 17
non-blind detectors, the blind-detector counts, live time, selection masks and the
covariates. With a table of CsI gains (``neubach.data.csi_gain``) the CsI counts
are added in bands of the common channel scale. Adjacent exposures overlap by a
few minutes; duplicated seconds are dropped.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from neubach.data import csi_gain as G
from neubach.data import ehk as E
from neubach.data import hxmt_he as H
from neubach.physics.activation import activation_states, log_spaced_taus

# PI = (E - 15 keV) * 256 / 370 (EBOUNDS of the CALDB response). Inclusive PI ranges.
BANDS = {"26-30": (8, 10), "30-50": (11, 24), "50-80": (25, 44), "80-100": (45, 58), "100-150": (59, 93)}
HIGH_PI = (94, 255)  # NaI above 150 keV
SCIENCE_DET = np.array([d for d in range(H.N_DET) if d != H.BLIND_DET])
SMOOTH = (32, 256)  # seconds, centred running windows
# Spectral bins of the NaI counts: PI edges, bin i holds PI SPEC_EDGES[i] .. SPEC_EDGES[i+1]-1
# (26.6 - 258 keV; 2.9 keV wide below 73 keV, 5.8 keV to 154 keV, 11.6 keV above).
SPEC_EDGES = np.concatenate([np.arange(8, 40, 2), np.arange(40, 96, 4), np.arange(96, 169, 8)])
N_SPEC = len(SPEC_EDGES) - 1
WIDE_DET = (2, 9)        # detectors with the 5.7 x 5.7 degree field of view
WIDE_BINS = 21           # spectral bins of 26 - 100 keV
# Bands of the CsI spectra on the common channel scale (all detectors cover 31 - 221).
CSI_EDGES = (32, 45, 60, 80, 100, 125, 150, 175, 200, 220)
N_CSI = len(CSI_EDGES) - 1


def pi_to_kev(pi) -> np.ndarray:
    """Lower energy bound of a PI channel (EBOUNDS of the CALDB response)."""
    return 15.0 + np.asarray(pi, float) * 370.0 / 256.0


# The 18 detectors sit in three boxes of six, each with its own electronics. A box has been seen to deliver no CsI
# events for hours while its NaI events and its live time were as usual (2024-08-29/30, the end of exposures on
# 2022-11-04 and 2023-06-09, always detectors 12-17: docs/experiments/0027-csi-step-coherent.md and docs/backlog.md).
# The CsI monitors are sums over the detectors and then read a third low without the particle environment having
# changed. Such seconds are recognised from the event rates themselves (csi_silent_boxes) and the sums are completed
# from the boxes that work, by the share the silent box has when it works (box_shares, fill_silent).
# Another state: a box whose every event appears twice in the data (CsI and NaI alike, all event classes; four
# exposures between 2024-07-25 and 2024-08-13, up to all three boxes at once). Its ratio of CsI to other events is as
# usual, so it is not taken for a silent box; it is recognised by parity (doubled_boxes) and its counts can be
# restored exactly (halve_doubled), because the live time comes from the housekeeping and is not affected.
BOX = np.repeat(np.arange(3), H.N_DET // 3)      # box of a detector
N_BOX = 3
CSI_SILENT = 0.5                                  # of the usual ratio of CsI events to the other events of a box
CSI_SILENT_RATIO = 0.5                            # and that ratio itself: over 16 s a box that works has 1.35 or more, a silent one 0.20 or less
SHARES_FROM = 5                                   # exposures before one with a silent box that give the shares of the boxes
SHARES_SECONDS = 1000                             # an exposure gives shares if it has that many seconds with all boxes alike


def csi_silent_boxes(csi: np.ndarray, other: np.ndarray, on: np.ndarray, width: int = 16) -> np.ndarray:
    """Seconds in which a box delivers its NaI events but hardly any CsI events: [second, box], bool.

    ``csi``: CsI events [second, detector]; ``other``: all other events of the detector; ``on``: [second, detector],
    the detector has its high voltage and delivers events. A box counts as silent where all its science detectors
    are on (the blind detector may be off: the CsI sums of the model do not hold it) and its ratio of CsI to other
    events, both summed over ``width`` seconds around the second, is below CSI_SILENT of the median ratio of the
    three boxes, or below CSI_SILENT_RATIO whatever the others do (two or three silent boxes at once leave no
    median to compare with). (A box without any events is not on and is left to the event good time, or is found
    by box_dead; a source in the field raises the other events of every box alike.)"""
    def sums(a):
        box = np.stack([np.asarray(a, float)[:, BOX == b].sum(axis=1) for b in range(N_BOX)], axis=1)
        return pd.DataFrame(box).rolling(width, center=True, min_periods=1).sum().to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)             # seconds without any event: no median, nothing silent
        ratio, box_on = sums(csi) / sums(other), _box_on(on)
        # only boxes that are on are compared: one that is switching on has a handful of events and any ratio
        ratio = np.where(box_on & np.isfinite(ratio), ratio, np.nan)
        return box_on & ((ratio < CSI_SILENT * np.nanmedian(ratio, axis=1, keepdims=True)) | (ratio < CSI_SILENT_RATIO))


def _box_on(on: np.ndarray) -> np.ndarray:
    """[second, box]: every science detector of the box is on."""
    science = np.arange(H.N_DET) != H.BLIND_DET
    return np.stack([np.asarray(on, bool)[:, (BOX == b) & science].all(axis=1) for b in range(N_BOX)], axis=1)


def box_dead(events: np.ndarray, on: np.ndarray) -> np.ndarray:
    """Seconds in which a box whose science detectors count as on delivers no event at all: [second], bool.
    ``events``: all events [second, detector]. The counts of such a second miss a third; nothing can be completed
    (901 s in 35 of 983 exposures, mostly next to a switch-off). They are to be left out of fits and products."""
    box = np.stack([np.asarray(events)[:, BOX == b].sum(axis=1) for b in range(N_BOX)], axis=1)
    return (_box_on(on) & (box == 0)).any(axis=1)


def box_odd(events: np.ndarray, on: np.ndarray, width: int = 16, factor: float = 1.25) -> np.ndarray:
    """Seconds in which the boxes do not deliver alike: [second], bool. ``events``: all events [second, detector].
    True where every detector is on and the events of some box, summed over ``width`` seconds, differ from the
    median of the three by more than ``factor`` (a box that delivers every event twice, as on 2024-07-25; in
    ordinary data the boxes agree within a few percent). Such seconds are kept out of the shares of the boxes."""
    box = np.stack([np.asarray(events, float)[:, BOX == b].sum(axis=1) for b in range(N_BOX)], axis=1)
    box = pd.DataFrame(box).rolling(width, center=True, min_periods=1).sum().to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        rel = box / np.median(box, axis=1, keepdims=True)
        return np.asarray(on, bool).all(axis=1) & ((rel > factor) | (rel < 1 / factor)).any(axis=1)


def doubled_boxes(counters, on: np.ndarray, width: int = 3, least: int = 3, events: int = 60) -> np.ndarray:
    """Seconds in which a box delivers every event twice: [second, box], bool.

    ``counters``: arrays [second, detector] of event counts of different kinds (all events, CsI events, ...), the
    first of them all events; ``on``: [second, detector]. A box is even in a second when its six detectors are on,
    it has more than ``events`` events and every count of every counter is even (by chance: 2^-6 per counter).
    Doubled: an even second inside ``width`` consecutive seconds of which at least ``least`` are even (three in a
    row: the state switches at second boundaries and the shortest stretch seen lasts 5 s; over 983 exposures 3, 5
    and 9 s find the same seconds but for those 5, and 138 single even seconds occur by chance). Nothing is compared
    between boxes, so three doubled boxes at once are found as well."""
    counters = [np.asarray(c) for c in counters]
    out = np.zeros((len(counters[0]), N_BOX), bool)
    if len(out) < width:
        return out
    for b in range(N_BOX):
        mine = BOX == b
        even = np.asarray(on, bool)[:, mine].all(axis=1) & (counters[0][:, mine].sum(axis=1) > events)
        for c in counters:
            even &= (c[:, mine] % 2 == 0).all(axis=1)
        runs = np.convolve(even.astype(int), np.ones(width, int), mode="valid") >= least       # by first second of the run
        out[:, b] = even & (np.convolve(runs.astype(int), np.ones(width, int), mode="full") > 0)
    return out


def halve_doubled(counts: np.ndarray, doubled: np.ndarray) -> np.ndarray:
    """Counts [second, detector] or [second, detector, channel] with the second copy of every event of the doubled
    boxes removed; the other entries are returned as they are (a copy).

    Without channels the counts of a doubled box are even and are halved. With channels one copy of every pair is
    kept: the two copies of an event lie in the same channel or, where the conversion to PI added its random number
    to each of them, in neighbouring ones, and neither is the truer one. In channel order the events pair up, so
    the cumulative count C over the channels becomes C / 2 where it is even; where it is odd (between the two
    copies of a pair) the lower and the upper copy are kept in turn, pair after pair, starting with the one or the
    other by second and detector. (Always the lower copy, ceil(C / 2), moves the spectrum down by half the mean
    distance of the copies: single bins of the spectrum by up to 5 percent, experiment 0030.) Sums stay whole
    numbers, a detector with 2n events keeps n, and the expectation of every channel is half of what was counted."""
    out = np.array(counts)
    for b in range(N_BOX):
        rows, dets = np.flatnonzero(np.asarray(doubled, bool)[:, b]), np.flatnonzero(BOX == b)
        if not len(rows):
            continue
        part = out[np.ix_(rows, dets)].astype(np.int64)
        if part.ndim == 2:
            part = (part + 1) // 2
        else:
            cum = np.cumsum(part, axis=2)
            odd = (cum & 1).astype(bool)
            first = odd & ~np.concatenate([np.zeros_like(odd[:, :, :1]), odd[:, :, :-1]], axis=2)
            pair = np.cumsum(first, axis=2) + rows[:, None, None] + dets[None, :, None]
            part = np.diff(cum // 2 + (odd & (pair % 2 == 1)), axis=2, prepend=0)
        out[np.ix_(rows, dets)] = part
    return out


def by_box(counts: np.ndarray) -> np.ndarray:
    """[second, detector, ...] summed over the science detectors of each box: [second, box, ...]."""
    counts = np.asarray(counts)
    return np.stack([counts[:, [d for d in SCIENCE_DET if BOX[d] == b]].sum(axis=1) for b in range(N_BOX)], axis=1)


def box_shares(box_counts: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Share of each box in the sum over the science detectors, on the seconds ``rows``: [box, ...]."""
    total = np.asarray(box_counts, float)[rows].sum(axis=0)
    return total / total.sum(axis=0, keepdims=True)


def fill_silent(box_counts: np.ndarray, silent: np.ndarray, shares: np.ndarray) -> np.ndarray:
    """Sum over the science detectors with the silent boxes completed from the others: [second, ...].

    ``box_counts``: [second, box, ...] (by_box); ``silent``: [second, box]; ``shares``: [box, ...], what each box
    contributes when all work (box_shares on seconds near in time). The boxes that work are summed and divided by
    their share. A second with no working box gets NaN."""
    box_counts, shares = np.asarray(box_counts, float), np.asarray(shares, float)
    alive = ~np.asarray(silent, bool)
    alive = alive.reshape(alive.shape + (1,) * (box_counts.ndim - 2))
    covered = (shares[None] * alive).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(covered > 0, (box_counts * alive).sum(axis=1) / covered, np.nan)


def _gain_per_second(h5_path: Path, hk: pd.DataFrame, gain: pd.DataFrame, on: np.ndarray) -> np.ndarray | None:
    rows = gain[gain.exp_id == Path(h5_path).name.split("_he.h5")[0]].sort_values("det")
    if len(rows) != H.N_DET:
        return None
    hv = hk[[G.HV_COLUMN.format(d) for d in range(H.N_DET)]].to_numpy(float)
    hv_ref = rows.hv.to_numpy(float)
    hv = np.where(on & np.isfinite(hv), hv, hv_ref[None, :])
    coefficient = float(rows.hv_coefficient.iloc[0]) if "hv_coefficient" in rows else G.HV_COEFFICIENT
    return G.gain_per_second(rows.gain.to_numpy(float), hv, hv_ref, coefficient)


def csi_box_counts(h5_path: Path, hk: pd.DataFrame, gain: pd.DataFrame, on: np.ndarray, rows: np.ndarray | None = None,
                   doubled: np.ndarray | None = None) -> dict[str, np.ndarray] | None:
    """As _csi_bands, per box: {"csi": [second, box, band], "csia": ...}; with ``rows`` (bool per second) only for
    those seconds, in their order."""
    g = _gain_per_second(h5_path, hk, gain, on)
    if g is None:
        return None
    at = np.arange(len(g)) if rows is None else np.flatnonzero(rows)
    weight = _single(doubled, len(g))
    out = {}
    with h5py.File(h5_path) as f:
        for name, key in (("csi", "counts/csi"), ("csia", "counts/csi_acd")):
            if key not in f:
                return None
            cube = f[key]
            parts = [by_box(G.band_counts(cube[a:a + 2048][at[(at >= a) & (at < a + 2048)] - a], g[at[(at >= a) & (at < a + 2048)]], CSI_EDGES)
                            * weight[at[(at >= a) & (at < a + 2048)]][:, :, None])
                     for a in range(0, cube.shape[0], 2048) if ((at >= a) & (at < a + 2048)).any()]
            out[name] = np.concatenate(parts) if parts else np.zeros((0, N_BOX, N_CSI))
    return out


def exposure_box_sums(h5_path: Path, gain: pd.DataFrame, limit: int = 3000) -> dict[str, np.ndarray] | None:
    """What box_shares needs from an exposure in which every box works: the CsI counts of each box summed over (at
    most ``limit``, evenly spread) seconds with all detectors on and the boxes alike (box_odd): {"self_csi": [box], "csi": [box, band], "csia":
    [box, band], "seconds": n, "silent": seconds with a silent box, "doubled": seconds with a box that delivers
    every event twice, "start": first second}. Sums of several exposures add up; the shares are
    ``sums / sums.sum(axis=0)``. None without gains or CsI spectra."""
    hk = pd.read_parquet(str(h5_path).replace("_he.h5", "_hk.parquet"))
    with h5py.File(h5_path) as f:
        on = f["gti/hv"][:].astype(bool) & (f["gti/evt"][:] >= 1)
        rate = f["rates/csi_all" if "csi_all" in f["rates"] else "rates/csi"][:]
        events = f["rates/all"][:]
        other = events.astype(float) - rate
        kinds = [f[f"rates/{k}"][:] for k in ("event_type1",) if k in f["rates"]]
        start = float(f["time"][0])
    doubled = doubled_boxes([events, rate] + kinds, on).any(axis=1)
    silent = csi_silent_boxes(rate, other, on).any(axis=1)
    at = np.flatnonzero(on.all(axis=1) & ~silent & ~box_odd(rate + other, on))
    if len(at) > limit:
        at = at[np.linspace(0, len(at) - 1, limit).astype(int)]
    rows = np.zeros(len(on), bool)
    rows[at] = True
    box = csi_box_counts(h5_path, hk, gain, on, rows)
    if box is None:
        return None
    out = {name: counts.sum(axis=0) for name, counts in box.items()}
    out["self_csi"] = by_box(rate[rows]).sum(axis=0).astype(float)
    out["seconds"], out["silent"] = int(rows.sum()), int((silent & on.all(axis=1)).sum())
    out["doubled"], out["start"] = int(doubled.sum()), start
    return out


def box_sums_row(h5_path: Path, gain: pd.DataFrame) -> tuple[dict | None, str]:
    """The row an exposure adds to the table of box sums (shares_before), or None and the reason why it gives no
    shares: no gains, a silent box, a box that delivers every event twice, or fewer than SHARES_SECONDS seconds
    with all boxes alike."""
    sums = exposure_box_sums(Path(h5_path), gain)
    if sums is None:
        return None, "no gains or CsI spectra"
    if sums["silent"]:
        return None, f"a silent box in {sums['silent']} s"
    if sums["doubled"]:
        return None, f"events delivered twice in {sums['doubled']} s"
    if sums["seconds"] < SHARES_SECONDS:
        return None, f"few seconds with all boxes alike: {sums['seconds']} s"
    row = {"exp_id": Path(h5_path).name.split("_he.h5")[0], "start": sums["start"], "seconds": sums["seconds"]}
    row |= {f"self_csi_{b}": float(sums["self_csi"][b]) for b in range(N_BOX)}
    row |= {f"{name}_{b}_{k}": float(sums[name][b, k]) for name in ("csi", "csia") for b in range(N_BOX) for k in range(N_CSI)}
    return row, ""


def shares_before(sums: pd.DataFrame, start: float, previous: int = SHARES_FROM) -> dict[str, np.ndarray] | None:
    """Shares of the boxes in the CsI sums for an exposure that starts at ``start``, from the ``previous`` exposures
    before it in the table of box sums (rows of box_sums_row; causal, so a new observation is treated as the old
    ones): {"self_csi": [box], "csi": [box, band], "csia": [box, band]}. None if no exposure lies before it."""
    rows = sums[sums.start < start].sort_values("start").tail(previous)
    if not len(rows):
        return None
    total = {"self_csi": np.array([rows[f"self_csi_{b}"].sum() for b in range(N_BOX)])}
    total |= {name: np.array([[rows[f"{name}_{b}_{k}"].sum() for k in range(N_CSI)] for b in range(N_BOX)]) for name in ("csi", "csia")}
    return {k: v / v.sum(axis=0, keepdims=True) for k, v in total.items()}


def _single(doubled: np.ndarray | None, seconds: int) -> np.ndarray:
    """[second, detector]: 0.5 where the box of the detector delivers every event twice, else 1 (the CsI spectra of
    a doubled box are even channel by channel, so half of them is exact)."""
    if doubled is None:
        return np.ones((seconds, H.N_DET))
    return np.where(np.asarray(doubled, bool)[:, BOX], 0.5, 1.0)


def _csi_bands(h5_path: Path, hk: pd.DataFrame, gain: pd.DataFrame, on: np.ndarray, doubled: np.ndarray | None = None) -> dict[str, np.ndarray] | None:
    """Counts of the clean and the veto-tagged CsI events in the bands of the common
    scale, summed over the science detectors: {"csi": [second, band], "csia": ...}."""
    g = _gain_per_second(h5_path, hk, gain, on)
    if g is None:
        return None
    weight = _single(doubled, len(g))
    out = {}
    with h5py.File(h5_path) as f:
        for name, key in (("csi", "counts/csi"), ("csia", "counts/csi_acd")):
            if key not in f:
                return None
            cube = f[key]
            parts = [(G.band_counts(cube[a:a + 2048], g[a:a + 2048], CSI_EDGES) * weight[a:a + 2048, :, None])[:, SCIENCE_DET].sum(axis=1)
                     for a in range(0, cube.shape[0], 2048)]
            out[name] = np.concatenate(parts)
    return out

_HK = {
    "cor": "EHK.COR", "lat": "EHK.SAT_LAT", "lon": "EHK.SAT_LON", "alt": "EHK.SAT_ALT",
    "elv": "EHK.ELV", "dye_elv": "EHK.DYE_ELV", "t_saa": "EHK.T_SAA", "tn_saa": "EHK.TN_SAA",
    "sun_ang": "EHK.SUN_ANG", "sunshine": "EHK.SUNSHINE", "ang_dist": "EHK.ANG_DIST",
    "saa_flag": "EHK.SAA_FLAG",
}


def _mean_cols(hk: pd.DataFrame, fmt: str, idx) -> np.ndarray:
    return hk[[fmt.format(i) for i in idx]].to_numpy(float).mean(axis=1)


def _running_mean(x: np.ndarray, weight: np.ndarray, width: int) -> np.ndarray:
    """Centred weighted running mean; NaN where the window holds no weight."""
    num = pd.Series(x * weight).rolling(width, center=True, min_periods=1).sum().to_numpy()
    den = pd.Series(weight.astype(float)).rolling(width, center=True, min_periods=1).sum().to_numpy()
    return np.where(den > 0, num / np.maximum(den, 1e-12), np.nan)


def load_exposure(h5_path: Path, gain: pd.DataFrame | None = None, shares: dict[str, np.ndarray] | pd.DataFrame | None = None, single: bool = False) -> pd.DataFrame:
    """One row per second of an exposure. ``gain``: table of CsI gains; without it
    (or without a row for this exposure) the CsI band columns are left out.
    ``shares``: {"self_csi": [box], "csi": [box, band], "csia": [box, band]}, what each box contributes to the CsI
    sums when all work (box_shares), or the table of box sums by exposure from which the shares of the exposures
    before this one are taken (shares_before). With it the seconds in which a box delivers no CsI events (column
    csi_silent) get CsI sums completed from the other boxes (fill_silent; column csi_filled); every other second is
    as without it. Column box_dead: a box that counts as on delivers no events at all (nothing is completed).
    Column box_fault: the counts or the monitors of the second are wrong and were not repaired (box_dead; a silent
    box without shares or with no box that works; events delivered twice without ``single``; boxes that do not
    deliver alike for another reason, box_odd): such seconds are to be left out of fits and products.
    ``single``: where a box delivers every event twice (column box_doubled: how many boxes do), the second copies
    are removed from everything that is counted from events (halve_doubled); every other second is as without it."""
    hk = pd.read_parquet(str(h5_path).replace("_he.h5", "_hk.parquet"))
    with h5py.File(h5_path) as f:
        time = f["time"][:]
        nai, acd = f["counts/nai"][:], f["counts/nai_acd"][:]
        good = f["gti/good"][:].astype(bool)
        on = f["gti/hv"][:].astype(bool) & (f["gti/evt"][:] >= 1)
        live = f["live"][:].astype(float)
        # the CsI total was called "csi" before the CsI cubes were added
        csi_name = "csi_all" if "csi_all" in f["rates"] else "csi"
        rates = {"csi": f[f"rates/{csi_name}"][:], "short_pw": f["rates/short_pw"][:], "all": f["rates/all"][:]}
        kinds = [f[f"rates/{k}"][:] for k in ("event_type1",) if k in f["rates"]]
        exp_id = f.attrs["exp_id"]
    doubled = doubled_boxes([rates["all"], rates["csi"]] + kinds, on)
    if single and doubled.any():
        nai, acd = halve_doubled(nai, doubled), halve_doubled(acd, doubled)
        rates = {k: halve_doubled(v, doubled) for k, v in rates.items()}
    twice = doubled if single else None
    if not np.array_equal(hk["time"].to_numpy(), time):
        raise ValueError(f"time axes differ in {h5_path}")
    sci, blind = SCIENCE_DET, H.BLIND_DET
    df = pd.DataFrame({"time": time})
    df["exp_id"], df["obsid"] = exp_id, exp_id[:11]
    for name, col in _HK.items():
        df[name] = hk[col].to_numpy(float)
    df["ascending"] = (np.gradient(df["lat"].to_numpy()) > 0).astype(float)
    # exposure of the summed science detectors, in units of one detector-second
    df["live"] = np.nanmean(live[:, sci], axis=1)
    df["live_blind"] = live[:, blind]
    blind_on = on[:, blind] & np.isfinite(live[:, blind])
    df["blind_on"] = blind_on
    all_on = on[:, sci].all(axis=1) & np.isfinite(live[:, sci]).all(axis=1)
    df["all_on"] = all_on
    df["mask_good"] = good[:, sci].all(axis=1) & all_on
    # everything the detectors recorded while pointed and above the Earth limb:
    # the official cuts on COR, SAA timers and the geographic map are not applied
    df["mask_wide"] = all_on & (df["ang_dist"] <= 0.04) & (df["elv"] > 10)
    for band, (lo, hi) in BANDS.items():
        per_det = nai[:, :, lo:hi + 1].sum(axis=2, dtype=np.int64)
        df[f"y_{band}"] = per_det[:, sci].sum(axis=1)
        df[f"blind_{band}"] = per_det[:, blind]
        df[f"acd_{band}"] = acd[:, sci, lo:hi + 1].sum(axis=(1, 2), dtype=np.int64)
        for w in SMOOTH:
            df[f"blind_{band}_s{w}"] = _running_mean(
                per_det[:, blind] / np.where(blind_on, live[:, blind], 1.0), blind_on, w)
    # Channels of the science detectors themselves that a celestial source does not
    # reach (CsI, veto-tagged NaI, short pulse width) or reaches only if its spectrum
    # is hard (NaI above 150 keV). Counts summed over the science detectors.
    silent = csi_silent_boxes(rates["csi"], rates["all"].astype(float) - rates["csi"], on)
    df["csi_silent"] = silent.any(axis=1)
    df["box_odd"] = box_odd(rates["all"], on)
    df["box_doubled"] = doubled.sum(axis=1)
    df["box_dead"] = box_dead(rates["all"], on)
    if isinstance(shares, pd.DataFrame):
        shares = shares_before(shares, float(time[0])) if silent.any() else None
    # completed: seconds with a silent box and at least one that works
    fill = silent.any(axis=1) & ~silent.all(axis=1) if shares is not None else np.zeros(len(df), bool)
    df["csi_filled"] = fill
    # counts or monitors that are wrong and not repaired here: to be left out of fits and products
    df["box_fault"] = (df["box_dead"] | (df["csi_silent"] & ~fill) | ((df["box_doubled"] > 0) & (not single))
                       | (df["box_odd"] & ~df["csi_silent"] & (df["box_doubled"] == 0))).to_numpy()
    # the state of many short pulses (a setting of the instrument): read from the blind detector, left out of fits and products
    from neubach.products.exposure import short_pulse_state

    df["short_state"] = short_pulse_state(time, rates["short_pw"][:, H.BLIND_DET])
    self_csi = rates["csi"][:, sci].sum(axis=1)
    if fill.any():
        self_csi = self_csi.astype(float)
        self_csi[fill] = fill_silent(by_box(rates["csi"][fill]), silent[fill], shares["self_csi"])
    own = {
        "self_csi": self_csi,
        "self_short": rates["short_pw"][:, sci].sum(axis=1),
        "self_acd": acd[:, sci].sum(axis=(1, 2), dtype=np.int64),
        "self_hi": nai[:, sci, HIGH_PI[0]:HIGH_PI[1] + 1].sum(axis=(1, 2), dtype=np.int64),
    }
    for name, counts in own.items():
        df[name] = counts
        for w in SMOOTH:
            df[f"{name}_s{w}"] = _running_mean(counts / np.where(all_on, df["live"].to_numpy(), 1.0), all_on, w)
    # binned spectrum of the science detectors and of the blind detector
    cum = np.concatenate([np.zeros((len(time), H.N_DET, 1), np.int64), np.cumsum(nai, axis=2, dtype=np.int64)], axis=2)
    binned = np.diff(cum[:, :, SPEC_EDGES], axis=2)
    spec = {f"s_{i:02d}": binned[:, sci, i].sum(axis=1) for i in range(N_SPEC)}
    spec |= {f"sb_{i:02d}": binned[:, blind, i] for i in range(N_SPEC)}
    # the two wide-field detectors at 26 - 100 keV (neubach.products.aperture)
    spec["wide_lo"] = binned[:, list(WIDE_DET), :WIDE_BINS].sum(axis=(1, 2))
    csi = _csi_bands(h5_path, hk, gain, on, twice) if gain is not None else None
    if csi is not None and fill.any():
        box = csi_box_counts(h5_path, hk, gain, on, fill, twice)
        for name in csi:
            csi[name][fill] = fill_silent(box[name], silent[fill], shares[name])
    if csi is not None:
        live_all = np.where(all_on, df["live"].to_numpy(), 1.0)
        for name, counts in csi.items():
            for k in range(N_CSI):
                spec[f"{name}_b{k}"] = counts[:, k]
                for w in SMOOTH:
                    spec[f"{name}_b{k}_s{w}"] = _running_mean(counts[:, k] / live_all, all_on, w)
    df = pd.concat([df, pd.DataFrame(spec)], axis=1)
    df["pm"] = _mean_cols(hk, "HE_PM.HE_Cnt_PM.Cnt_PM_{}", range(3))
    # a flag of the SAA that missed a passage (ehk.repair_saa): the timers counted again, and the good time of the
    # official selection (SAA_FLAG == 0, T_SAA > 300, TN_SAA > 300) taken with them
    flag, since, until, repaired = E.repair_saa(time, df["lon"], df["lat"], df["pm"], df["saa_flag"], df["t_saa"], df["tn_saa"])
    if repaired:
        df["saa_flag"], df["t_saa"], df["tn_saa"] = flag, since, until
        df["mask_good"] &= (flag == 0) & (since > 300) & (until > 300)
    df["veto"] = _mean_cols(hk, "HE_Cnts.HE_Cnt_VetoDet.Cnt_VetoDet_{}", range(18))
    df["large_evt"] = _mean_cols(hk, "HE_Cnts.HE_Cnt_LarEvt.Cnt_LarEvt_{}", sci)
    ones = np.ones(len(df))
    for name in ("pm", "veto", "large_evt"):
        df[f"{name}_s32"] = _running_mean(np.nan_to_num(df[name].to_numpy()), ones, 32)
    df["temp_det"] = _mean_cols(hk, "HE_TH.TH_HE_PHODet.TH_HE_PHODet_{}P", sci)
    df["temp_veto"] = _mean_cols(hk, "HE_TH.TH_HE_VetoDet.TH_HE_VetoDet_{}", range(18))
    df["hv_det"] = _mean_cols(hk, "HE_HV.HE_HV_PHODet.HV_PHODet_{}", sci)
    return df


def add_activation(df: pd.DataFrame, taus: np.ndarray | None = None) -> pd.DataFrame:
    """Activation states driven by the particle-monitor rate along the whole timeline.

    Between observations nothing is recorded: the states decay freely over a gap and
    the dose received there is missing, so states with time constants longer than the
    typical observation are lower limits.
    """
    taus = log_spaced_taus() if taus is None else taus
    dose = np.nan_to_num(df["pm"].to_numpy(float))
    a = activation_states(df["time"].to_numpy(float), dose, taus, max_dt=2.0)
    for k, tau in enumerate(taus):
        df[f"act_{k:02d}"] = a[:, k] / tau
    df.attrs["taus"] = [float(t) for t in taus]
    return df


def _load(args) -> pd.DataFrame:
    return load_exposure(*args)


def build_table(reduced: Path, gain: pd.DataFrame | None = None, processes: int = 1, shares: pd.DataFrame | None = None,
                single: bool = False) -> pd.DataFrame:
    """The table of every exposure under ``reduced``. ``shares`` (table of box sums) and ``single``: as load_exposure."""
    files = sorted(Path(reduced).glob("*/*_he.h5"))
    if not files:
        raise FileNotFoundError(f"no *_he.h5 under {reduced}")
    jobs = [(p, gain, shares, single) for p in files]
    if processes > 1:
        from multiprocessing import Pool

        with Pool(processes) as pool:
            parts = pool.map(_load, jobs, chunksize=1)
    else:
        parts = [_load(j) for j in jobs]
    with_csi = [("csi_b0" in part) for part in parts]
    if gain is not None and not all(with_csi):
        missing = [str(p) for p, ok in zip(files, with_csi) if not ok]
        raise ValueError(f"no CsI gain or CsI spectra for {len(missing)} exposures, first: {missing[0]}")
    df = pd.concat(parts, ignore_index=True)
    df = df.sort_values("time", kind="stable").drop_duplicates("time", keep="first").reset_index(drop=True)
    return add_activation(df)


def split_obsids(df: pd.DataFrame, mode: str = "forward", frac=(0.7, 0.1, 0.2), seed: int = 0) -> pd.Series:
    """Assign every ObsID to train / valid / test.

    ``forward``: chronological, the latest ObsIDs are the test set. ``random``: shuffled.
    """
    obs = df.groupby("obsid")["time"].min().sort_values().index.to_numpy()
    if mode == "random":
        obs = np.random.default_rng(seed).permutation(obs)
    elif mode != "forward":
        raise ValueError(mode)
    n_train, n_valid = int(round(frac[0] * len(obs))), int(round(frac[1] * len(obs)))
    label = {o: "train" for o in obs[:n_train]}
    label |= {o: "valid" for o in obs[n_train:n_train + n_valid]}
    label |= {o: "test" for o in obs[n_train + n_valid:]}
    return df["obsid"].map(label)
