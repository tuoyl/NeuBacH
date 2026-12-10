"""Relative gain of the CsI channel spectra from features of the spectra themselves.

HXMTDAS and the public CALDB have no Channel -> energy conversion for the CsI
events of the HE phoswich detectors. Their raw channel spectra show the same
three broad peaks in every detector, at positions that differ by a few per cent
between detectors and drift by a few per cent over years, with constant ratios
between the peaks (about 1 : 2.4 : 3.3). This module measures the peak positions
per detector and exposure, builds a table of gains from them and rebins spectra
to a channel scale common to all detectors and times.

It is not an energy calibration: the origin of the peaks has not been
established here.

The positions follow the high voltage of the photomultiplier, which changes by
1-2 V along the orbit (lower at high count rate): about -0.5 % per volt for the
CsI peaks and for the 191 keV line of NaI alike, while the 59.5 keV calibration
line stays where the gain control holds it. The table of gains is therefore built
from spectra taken in one interval of cutoff rigidity (``COR_RANGE``), together
with the mean voltage of those seconds; ``gain_per_second`` carries the gain to
any other second with the voltage reading.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from neubach.data import hxmt_he as H

# Channels below the lower threshold hold a flat pedestal of unknown origin and the
# threshold itself shows as a spike; neither is used.
FIRST_CHANNEL = 28
# Approximate position of the peaks relative to the second one, and the fit window
# around each as a fraction of its position.
PEAKS = {"p1": (1 / 2.42, (0.62, 1.45)), "p2": (1.0, (0.80, 1.22)), "p3": (3.34 / 2.42, (0.87, 1.17))}
P2_SEARCH = (100, 190)

# Rigidity interval the gain table refers to: every first-year exposure spends
# more than 1000 s in it. The seconds below and above it give the dependence of
# the gain on the high voltage.
COR_RANGE = (6.0, 10.0)
HV_COLUMN = "HE_HV.HE_HV_PHODet.HV_PHODet_{}"
# Position on the common channel scale of the two peaks that are fitted well: the
# third peak of the clean spectrum and the second peak of the veto-tagged one.
# Their measured ratio is 0.7328, the same in all detectors to 0.2 %.
REFERENCE = {"csi_p3": 200.0, "csi_acd_p2": 146.56}
# Change of ln(gain) per volt of the high-voltage reading (first-year value). The
# reading is negative, so a positive step is a lower voltage.
HV_COEFFICIENT = -0.0052


@dataclass(frozen=True)
class PeakFit:
    mu: float
    mu_err: float
    sigma: float
    amplitude: float
    chi2_dof: float
    ok: bool


BAD = PeakFit(np.nan, np.nan, np.nan, np.nan, np.nan, False)


def _model(x, amp, mu, sigma, c0, c1, c2):
    z = (x - mu) / sigma
    xm = x - x.mean()
    return amp * np.exp(-0.5 * z * z) + c0 + c1 * xm + c2 * xm * xm


def fit_peak(spec: np.ndarray, lo: int, hi: int, mu0: float) -> PeakFit:
    """Gaussian on a quadratic continuum, fitted to channels ``lo..hi`` (inclusive)."""
    from scipy.optimize import curve_fit

    lo, hi = max(int(lo), FIRST_CHANNEL), min(int(hi), H.N_CHAN - 2)
    x = np.arange(lo, hi + 1, dtype=float)
    y = np.asarray(spec[lo:hi + 1], dtype=float)
    if len(x) < 12 or y.min() < 25:
        return BAD
    err = np.sqrt(y)
    base = np.interp(x, [x[0], x[-1]], [y[:3].mean(), y[-3:].mean()])
    amp0 = max(float((y - base).max()), float(err.mean()))
    p0 = [amp0, mu0, 0.07 * mu0, float(y.mean()), 0.0, 0.0]
    bounds = ([0, x[0], 0.02 * mu0, -np.inf, -np.inf, -np.inf], [np.inf, x[-1], 0.25 * mu0, np.inf, np.inf, np.inf])
    try:
        p, cov = curve_fit(_model, x, y, p0=p0, sigma=err, absolute_sigma=True, bounds=bounds, maxfev=4000)
    except (RuntimeError, ValueError):
        return BAD
    chi2 = float((((y - _model(x, *p)) / err) ** 2).sum() / (len(x) - len(p)))
    mu_err = float(np.sqrt(cov[1, 1])) if np.isfinite(cov[1, 1]) else np.nan
    # a peak pinned to the window edge or without amplitude is not a measurement
    inside = x[0] + 2 < p[1] < x[-1] - 2
    ok = bool(inside and np.isfinite(mu_err) and p[0] > 3 * err.mean() / np.sqrt(len(x)))
    return PeakFit(float(p[1]), mu_err, float(p[2]), float(p[0]), chi2, ok)


def locate_p2(spec: np.ndarray) -> float:
    """Rough position of the second peak: the strongest local maximum above a straight
    line drawn under the search range of the smoothed spectrum."""
    lo, hi = P2_SEARCH
    sm = np.convolve(np.asarray(spec, dtype=float), np.ones(7) / 7, mode="same")
    x = np.arange(lo, hi)
    excess = sm[lo:hi] - np.interp(x, [lo, hi - 1], [sm[lo], sm[hi - 1]])
    return float(x[int(np.argmax(excess))])


def fit_spectrum(spec: np.ndarray) -> dict[str, PeakFit]:
    """Positions of the three peaks in one channel spectrum."""
    out = {}
    mu2_0 = locate_p2(spec)
    ratio, (a, b) = PEAKS["p2"]
    out["p2"] = fit_peak(spec, a * mu2_0, b * mu2_0, mu2_0)
    mu2 = out["p2"].mu if out["p2"].ok else mu2_0
    for name in ("p1", "p3"):
        ratio, (a, b) = PEAKS[name]
        out[name] = fit_peak(spec, a * ratio * mu2, b * ratio * mu2, ratio * mu2)
    return out


# ---- spectra and peak positions of an exposure -----------------------------------

def _hk(h5_path: Path, columns):
    import pandas as pd

    return pd.read_parquet(str(h5_path).replace("_he.h5", "_hk.parquet"), columns=columns)


def cor_selections(h5_path: Path, cor_range=COR_RANGE) -> dict[str, np.ndarray]:
    """Seconds outside the SAA with the cutoff rigidity inside ``cor_range`` ("ref"),
    below it ("lo") and above it ("hi")."""
    hk = _hk(h5_path, ["EHK.COR", "EHK.SAA_FLAG"])
    cor = hk["EHK.COR"].to_numpy(float)
    out_saa = hk["EHK.SAA_FLAG"].to_numpy() == 0
    return {"ref": out_saa & (cor >= cor_range[0]) & (cor <= cor_range[1]),
            "lo": out_saa & (cor < cor_range[0]), "hi": out_saa & (cor > cor_range[1])}


def cor_selection(h5_path: Path, cor_range=COR_RANGE) -> np.ndarray:
    """Seconds of an exposure outside the SAA with the cutoff rigidity inside ``cor_range``."""
    return cor_selections(h5_path, cor_range)["ref"]


def selected_spectra(h5_path: Path, selections: dict) -> dict[str, dict]:
    """CsI channel spectra [detector, channel] for several selections of seconds, in
    one pass over the file. A selection is a boolean array over seconds or None (all
    seconds); each detector contributes the seconds it was switched on.

    Per selection: ``csi``, ``csi_acd``, ``seconds`` [detector], ``use`` [second,
    detector] and the start ``time``.
    """
    import h5py

    out = {}
    with h5py.File(h5_path) as f:
        on = f["gti/hv"][:].astype(bool) & (f["gti/evt"][:] >= 1)
        for name, sel in selections.items():
            use = on if sel is None else on & np.asarray(sel, bool)[:, None]
            out[name] = {"seconds": use.sum(axis=0), "time": float(f["time"][0]), "use": use,
                         "csi": np.zeros((H.N_DET, H.N_CHAN), np.int64),
                         "csi_acd": np.zeros((H.N_DET, H.N_CHAN), np.int64)}
        for kind in ("csi", "csi_acd"):
            cube = f[f"counts/{kind}"]
            for start in range(0, cube.shape[0], 2048):
                block = cube[start:start + 2048]
                for spectra in out.values():
                    spectra[kind] += (block * spectra["use"][start:start + 2048, :, None]).sum(axis=0, dtype=np.int64)
    return out


def exposure_spectra(h5_path: Path, select=None) -> dict:
    """CsI channel spectra [detector, channel] summed over the seconds each detector
    was on; ``select`` (boolean array over seconds) restricts the sum further."""
    return selected_spectra(h5_path, {"x": select})["x"]


def _rows(h5_path: Path, spectra: dict, extra: dict | None = None) -> list[dict]:
    rows = []
    for det in range(H.N_DET):
        row = {"exp_id": Path(h5_path).name.split("_he.h5")[0], "time": spectra["time"], "det": det,
               "seconds": int(spectra["seconds"][det])}
        row.update({k: v[det] for k, v in (extra or {}).items()})
        for kind in ("csi", "csi_acd"):
            for name, fit in fit_spectrum(spectra[kind][det]).items():
                key = f"{kind}_{name}"
                row[key] = fit.mu if fit.ok else np.nan
                row[key + "_err"] = fit.mu_err if fit.ok else np.nan
                row[key + "_sigma"] = fit.sigma if fit.ok else np.nan
                row[key + "_chi2"] = fit.chi2_dof
        rows.append(row)
    return rows


def measure(h5_path: Path, select=None) -> list[dict]:
    """One row per detector: fitted peak positions of the clean and the veto-tagged spectrum."""
    return _rows(h5_path, exposure_spectra(h5_path, select))


def measure_exposure(h5_path: Path, cor_range=COR_RANGE) -> list[dict]:
    """Peak positions and mean high-voltage reading of every detector inside the
    rigidity interval (``sel`` = "ref"), below it ("lo") and above it ("hi")."""
    hv = _hk(h5_path, [HV_COLUMN.format(d) for d in range(H.N_DET)]).to_numpy(float)
    rows = []
    for name, spectra in selected_spectra(h5_path, cor_selections(h5_path, cor_range)).items():
        use, n = spectra["use"], spectra["seconds"]
        mean_hv = np.where(n > 0, np.where(use, hv, 0.0).sum(axis=0) / np.maximum(n, 1), np.nan)
        rows += _rows(h5_path, spectra, {"sel": [name] * H.N_DET, "hv": mean_hv})
    return rows


# ---- table of gains ---------------------------------------------------------------

def hv_coefficient(peaks, min_seconds: int = 600) -> float:
    """d ln(gain) / d(high-voltage reading): a line through the origin fitted to the
    difference between the positions below and above the rigidity interval of the
    same exposure and detector."""
    idx = ["exp_id", "det"]
    lo = peaks[(peaks.sel == "lo") & (peaks.seconds >= min_seconds)].set_index(idx)
    hi = peaks[(peaks.sel == "hi") & (peaks.seconds >= min_seconds)].set_index(idx)
    hi = hi.reindex(lo.index)
    dv = (lo.hv - hi.hv).to_numpy(float)
    num = den = 0.0
    for key in REFERENCE:
        dg = np.log(lo[key].to_numpy(float) / hi[key].to_numpy(float))
        ok = np.isfinite(dv) & np.isfinite(dg)
        num += float((dv[ok] * dg[ok]).sum())
        den += float((dv[ok] ** 2).sum())
    return num / den if den > 0 else np.nan


def _local_trend(t: np.ndarray, y: np.ndarray, w: np.ndarray, width: float) -> np.ndarray:
    """Local linear fit of y(t) with a Gaussian kernel of ``width``, evaluated at every
    point without that point. NaN where fewer than three other points carry weight."""
    out = np.full(len(t), np.nan)
    good = np.isfinite(y)
    yy = np.where(good, y, 0.0)
    for i in range(len(t)):
        x = t - t[i]
        k = np.where(good, w * np.exp(-0.5 * (x / width) ** 2), 0.0)
        k[i] = 0.0
        if k.max() <= 0 or (k > 1e-6 * k.max()).sum() < 3:
            continue
        s0, s1, s2 = k.sum(), (k * x).sum(), (k * x * x).sum()
        b0, b1 = (k * yy).sum(), (k * x * yy).sum()
        det = s0 * s2 - s1 * s1
        out[i] = (s2 * b0 - s1 * b1) / det if det > 1e-9 * s0 * s2 else b0 / s0
    return out


def sparse_exposures(listed, other=None, window_days: float = 30.0, need: int = 3) -> list[str]:
    """Exposures of a list whose gain ``gain_table`` would take from a line through a few far points.

    ``listed``, ``other``: rows with ``exp_id`` and ``time`` (s), any number per exposure; ``other`` is the history
    that gives the trend besides the list (the peaks of a model root). An exposure of the list is sparse when fewer
    than ``need`` other exposures (of the list or of the history) lie within ``window_days`` of it while the list holds
    an exposure further away than that. The trend of such an exposure is a line through the few far exposures of
    the list, which the local fit prefers to the history because they are nearer: four observations months apart
    after the end of the history got a gain 6.8 % off and a background 2 to 8 % off (docs/decisions.md, 2026-12-10).
    An observation on its own after the history is not sparse: its trend is the history's, extrapolated, and its
    background was measured to agree with a dense batch to 0.06 % rms up to 195 days (0055-reference-alone).
    """
    t = listed.groupby("exp_id").time.median()
    every = t.to_numpy(float)
    if other is not None and len(other):
        o = other[~other.exp_id.isin(t.index)].groupby("exp_id").time.median().to_numpy(float)
        every = np.concatenate([every, o])
    width = window_days * 86400.0
    out = []
    for name, ti in t.items():
        near = int((np.abs(every - ti) <= width).sum()) - 1
        far = bool((np.abs(t.to_numpy(float) - ti) > width).any())
        if near < need and far:
            out.append(name)
    return out


def gain_table(peaks, window_days: float = 30.0, n_sigma: float = 5.0):
    """Gain of every detector in every exposure relative to the common channel scale:
    a feature at common channel c sits at raw channel ``gain * c``.

    ``peaks``: rows of ``measure_exposure`` (only ``sel == "ref"`` is used) or of
    ``measure``.

    Each exposure gives a measurement, the two reference peaks weighted by their
    errors. The trend of a detector is a local linear fit in time through its other
    exposures. The adopted gain weights the measurement against the trend with the
    measurement error and with the scatter that real changes from one exposure to
    the next add (``attrs["jitter"]``, estimated from the data). A measurement further
    than ``n_sigma`` from the trend, or missing, is replaced by the trend.
    """
    import pandas as pd

    df = peaks[peaks.sel == "ref"] if "sel" in peaks else peaks
    df = df.sort_values(["det", "time"]).reset_index(drop=True)
    num, den, cols = np.zeros(len(df)), np.zeros(len(df)), {}
    for key, ref in REFERENCE.items():
        pos = df[key].to_numpy(float)
        ln = np.log(pos / ref)
        # the fit errors are too small where the peak model is not exact
        err = df[key + "_err"].to_numpy(float) / pos * np.sqrt(np.maximum(df[key + "_chi2"].to_numpy(float), 1.0))
        ok = np.isfinite(ln) & np.isfinite(err) & (err > 0)
        num[ok] += ln[ok] / err[ok] ** 2
        den[ok] += 1 / err[ok] ** 2
        cols["gain_" + key.removeprefix("csi_")] = pos / ref
    measured = den > 0
    meas = np.where(measured, num / np.where(measured, den, 1.0), np.nan)
    err = np.where(measured, 1 / np.sqrt(np.where(measured, den, 1.0)), np.nan)

    day = df.time.to_numpy(float) / 86400.0
    trend = np.full(len(df), np.nan)
    for g in df.groupby("det").indices.values():
        # no measurement weighs more than one with an error of 0.1 %
        w = np.where(measured[g], 1 / (np.nan_to_num(err[g]) ** 2 + 1e-6), 0.0)
        trend[g] = _local_trend(day[g], meas[g], w, window_days)
        gone = ~np.isfinite(trend[g])
        if gone.any() and measured[g].any():   # too few neighbours in time: the detector's mean
            trend[g[gone]] = np.nanmean(meas[g])
    dev = meas - trend
    ok = np.isfinite(dev)
    jitter = 0.0
    if ok.any():
        mad = 1.4826 * np.median(np.abs(dev[ok] - np.median(dev[ok])))
        jitter = float(np.sqrt(max(mad ** 2 - np.median(err[ok] ** 2), 0.0)))
    outlier = ok & (np.abs(dev) > n_sigma * np.sqrt(np.nan_to_num(err) ** 2 + jitter ** 2 + 1e-12))
    use = ok & ~outlier
    w_m = np.where(use, 1 / np.where(use, err, 1.0) ** 2, 0.0)
    w_t = 1 / max(jitter, 1e-4) ** 2
    adopted = np.where(use, (w_m * np.where(use, meas, 0.0) + w_t * np.nan_to_num(trend)) / (w_m + w_t), trend)

    out = pd.DataFrame({"exp_id": df.exp_id, "time": df.time, "det": df.det, "seconds": df.seconds, **cols,
                        "gain_meas": np.exp(meas), "gain_meas_err": err, "gain_trend": np.exp(trend),
                        "gain": np.exp(adopted), "outlier": outlier})
    if "hv" in df:
        out["hv"] = df.hv.to_numpy(float)
    out.attrs["jitter"] = jitter
    return out


def gain_per_second(gain, hv, hv_ref, coefficient: float = HV_COEFFICIENT, smooth: int = 64) -> np.ndarray:
    """Gain [second, detector] of one exposure from the table's ``gain`` and ``hv`` of
    each detector and the high-voltage readings [second, detector]. The readings come
    in steps of 0.4 V and are averaged over ``smooth`` seconds first."""
    import pandas as pd

    hv = pd.DataFrame(np.asarray(hv, float)).rolling(smooth, center=True, min_periods=1).mean().to_numpy()
    dv = np.nan_to_num(hv - np.asarray(hv_ref, float)[None, :])
    return np.asarray(gain, float)[None, :] * np.exp(coefficient * dv)


# ---- common channel scale ---------------------------------------------------------

def band_counts(counts: np.ndarray, gain, edges) -> np.ndarray:
    """Counts between ``edges`` given on the common channel scale.

    ``counts``: [..., raw channel]; ``gain``: scalar, or an array for the leading axes
    of ``counts``. Common channel c corresponds to raw channel ``gain * c``. The counts
    of a raw channel are taken as spread evenly over it, so the result is not integer.
    Edges beyond the raw range collect nothing there: see ``common_range``.
    """
    counts = np.asarray(counts)
    edges = np.asarray(edges, float)
    n = counts.shape[-1]
    x = np.clip(np.asarray(gain, float)[..., None] * edges, 0.0, float(n))
    x = np.broadcast_to(x, counts.shape[:-1] + edges.shape)
    i = np.minimum(x.astype(np.int64), n - 1)
    cum = np.cumsum(counts, axis=-1, dtype=np.float64)
    below = np.where(i > 0, np.take_along_axis(cum, np.maximum(i - 1, 0), axis=-1), 0.0)
    at_edge = below + (x - i) * np.take_along_axis(counts, i, axis=-1)
    return np.diff(at_edge, axis=-1)


def to_common(counts: np.ndarray, gain) -> np.ndarray:
    """Spectra [..., raw channel] rebinned to unit-width channels of the common scale."""
    return band_counts(counts, gain, np.arange(np.asarray(counts).shape[-1] + 1))


def common_range(gains) -> tuple[float, float]:
    """Common channels that every detector with these gains covers with raw channels
    above the threshold artefacts and below the overflow channel."""
    g = np.asarray(gains, float)
    return float(FIRST_CHANNEL / np.nanmin(g)), float((H.N_CHAN - 1) / np.nanmax(g))


# ---- command line ------------------------------------------------------------------

def _measure_exposure_safe(path):
    try:
        return measure_exposure(path)
    except Exception as exc:  # noqa: BLE001 - one unreadable file must not stop the survey
        print(f"FAILED {path}: {exc!r}", flush=True)
        return []


def main(argv=None) -> None:
    import argparse
    from multiprocessing import Pool

    import pandas as pd

    ap = argparse.ArgumentParser(description="Fit the CsI peak positions of every reduced exposure "
                                             "and build the table of gains.")
    ap.add_argument("reduced", type=Path)
    ap.add_argument("out", type=Path, help="directory for csi_peaks.parquet and csi_gain.parquet")
    ap.add_argument("--processes", type=int, default=4)
    ap.add_argument("--reuse-peaks", action="store_true", help="build the table from an existing csi_peaks.parquet")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    peaks_path = args.out / "csi_peaks.parquet"
    if args.reuse_peaks and peaks_path.exists():
        peaks = pd.read_parquet(peaks_path)
    else:
        files = sorted(args.reduced.glob("*/*_he.h5"))
        rows = []
        with Pool(args.processes) as pool:
            for i, r in enumerate(pool.imap_unordered(_measure_exposure_safe, files)):
                rows += r
                print(f"{i + 1}/{len(files)}", flush=True)
        peaks = pd.DataFrame(rows)
        peaks.to_parquet(peaks_path, index=False)
    table = gain_table(peaks)
    jitter = table.attrs["jitter"]
    table["hv_coefficient"] = hv_coefficient(peaks)
    table.to_parquet(args.out / "csi_gain.parquet", index=False)
    print(f"exposures {table.exp_id.nunique()}  jitter {100 * jitter:.3f} %  "
          f"hv coefficient {100 * table.hv_coefficient.iloc[0]:.3f} %/V  outliers {int(table.outlier.sum())}")


if __name__ == "__main__":
    main()
