"""The background of an observation set right by its own Earth occultations.

In every orbit the Earth hides the target for a while. In those seconds the science detectors count
background alone, with the activation they carry on that day: the same detectors, the same lines, a few
thousand seconds per observation, and no source reaches them whatever the target is. The trees predict
those seconds like any others, so

    f_occ(bin) = observed / predicted - 1      over the occulted seconds of the observation

is a direct measurement of what the model gets wrong for this observation, bin by bin: the level of the
day, the strength of the I-125 line at 67 keV, the slow change of the spectrum after the training period.
On blank sky the residual of the same observation with the field in view follows it,

    f_view(bin) = offset(bin) + slope(bin) * f_occ(bin)

with slopes of 0.5 - 1. The offset is physical and small: with the Earth in front the cosmic X-ray
background that enters through the collimators is missing (0.5% of the background below 55 keV) and the
albedo of the atmosphere is added (0.5 - 1% above 100 keV). Offset and slope come from blank-sky
observations the models have not seen (``fit``; scripts/cross_year/occult_fit.py). For an observation

    predicted(bin)  ->  predicted(bin) * (1 + w * (offset + slope * f_occ)),   w = V / (V + slope^2 e^2)

where e is the counting error of f_occ and V the spread of the correction on blank sky: with few occulted
seconds the correction goes to zero and the prediction stays as the trees give it.

Outside the training. The slopes are measured where the trees are right to a percent or two and most of the
scatter of f_occ is not shared with the field in view. When the observation lies outside the states the
trees were trained on (the solar cycle, the orbit 40 km lower, activation half as strong: docs/plan.md 8.28)
the error is one large shift of the whole background, and it is shared in full. Which of the two holds is
decided by the occulted residual of 26 - 100 keV itself: against its spread on blank sky (state "inside")
and against a wide spread FAR_SIGMA (state "outside", prior probability FAR_PRIOR). With r the probability
of "outside",

    change = (1 - r) * w * (offset + slope * f_occ)  +  r * (offset_full + f_occ)

where offset_full is the mean difference of the field in view and the occulted field on blank sky (the sky
background through the collimators against the albedo of the atmosphere). Inside the training r stays near 0
(3 sigma gives 0.1) and nothing changes; the Crab of 2024 and 2025, whose occulted background is 7% and 18%
below the trees, gets r = 0.90 and 1. Since experiment 0004 the decision is taken on all 39 bins when the calibration holds
their covariance (``outside_by_shape``; ``fit`` with ``wide``). Outside the training the high-band tie keeps only how the background
moves within the observation, and the total of every bin stays the one set here (``background.products``):
its slopes were measured inside the training, and on the Crab of 2025 it raised the background of
100 - 150 keV by 4%, while without it the light curve of 2025 had 90 bins of 128 s beyond 3% instead of 14
(docs/plan.md 8.29).

Low-gain mode. In part of the observations the high voltage is lowered while the Earth hides the target
(-832 V instead of -985 V; the detectors then watch for gamma-ray bursts) and the spectrum in these
channels is another one. Those seconds are found from the spectrum itself (``normal``): in pieces of 64 s
the level and the contrast of the 67 keV line against the prediction; a piece that is off, and the pieces
within about eight minutes of it, are left out. On blank sky this picks the pieces at the lowered voltage.

docs/plan.md 8.20: on blank sky after the training the error of 64 - 73 keV per observation falls from
1.7% to 0.5%, and the net spectra of the Crab of different months agree with each other twice as well.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from neubach.data import dataset as D

PIECE = 64                    # s
GUARD = 8                     # pieces on either side of one in the low-gain mode
LEVEL = (0.70, 1.2)           # observed / predicted over all bins of a piece in the normal mode. The low-gain mode
                              # is 1.1 - 3.5 with a contrast of 0.7; a normal mode 15% under the trees (2025) is
                              # 0.78 - 0.95 and was lost to the earlier bound 0.85; pieces with half the detectors
                              # counting (0.46 - 0.5, P0101293169) stay out.
CONTRAST = (0.85, 1.15)       # the same for 64 - 73 keV relative to the other bins
LINE = slice(13, 16)
MIN_PIECE_S = 30
MIN_SECONDS = 600             # fewer occulted seconds in the normal mode: no correction
SMOOTH = 5                    # bins over which the slope is averaged
MAX_SLOPE = 1.0
STATE = slice(0, 21)          # 26 - 100 keV: the band whose occulted residual decides inside / outside the training
FAR_SIGMA = 0.2               # spread of the shift of the background outside the training (40% over the solar cycle)
FAR_PRIOR = 0.02              # prior probability that an observation lies outside the training


def outside(occ_o: np.ndarray, occ_p: np.ndarray, cal: dict) -> float:
    """Probability that the occulted residual of 26 - 100 keV comes from a shift far beyond the spread of blank
    sky inside the training; 0 for a calibration without the spread."""
    if "shape_cov" in cal:
        return outside_by_shape(occ_o, occ_p, cal)
    if "state_var" not in cal:
        return 0.0
    o, p = occ_o[STATE].sum(), occ_p[STATE].sum()
    f, e2 = o / p - 1, 1 / max(o, 1.0)
    v_in = cal["state_var"] + e2
    v_out = FAR_SIGMA ** 2 + v_in
    log_in = np.log(1 - FAR_PRIOR) - 0.5 * np.log(v_in) - 0.5 * (f - cal["state_mean"]) ** 2 / v_in
    log_out = np.log(FAR_PRIOR) - 0.5 * np.log(v_out) - 0.5 * f ** 2 / v_out
    return float(1 / (1 + np.exp(np.clip(log_in - log_out, -700, 700))))


def outside_by_shape(occ_o: np.ndarray, occ_p: np.ndarray, cal: dict) -> float:
    """The same probability from all bins (docs/experiments/0004-outside-by-shapes.md): the occulted residual per bin
    against its mean and covariance on blank sky inside the training (``shape_mean``, ``shape_cov``, the counting
    noise of this observation added), or against the same widened in the shapes the background moves in
    (``shape_wide``, see ``wide_shapes``). The activation lines change before the total of 26 - 100 keV does; the
    band total alone misses that."""
    f, e2 = occ_o / occ_p - 1, 1 / np.maximum(occ_o, 1.0)
    v_in = np.asarray(cal["shape_cov"], float) + np.diag(e2)
    v_out = v_in + np.asarray(cal["shape_wide"], float)
    d = f - np.asarray(cal["shape_mean"], float)
    log_in = np.log(1 - FAR_PRIOR) - 0.5 * np.linalg.slogdet(v_in)[1] - 0.5 * d @ np.linalg.solve(v_in, d)
    log_out = np.log(FAR_PRIOR) - 0.5 * np.linalg.slogdet(v_out)[1] - 0.5 * f @ np.linalg.solve(v_out, f)
    return float(1 / (1 + np.exp(np.clip(log_in - log_out, -700, 700))))


def wide_shapes(A: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Covariance [bin, bin] of a shift outside the training: the shapes ``A`` [bin, shape] of the error model of
    the products (the first is the level) with the covariance ``C`` of their amplitudes on blank sky, widened by
    the factor that brings the level to FAR_SIGMA. Ten directions, not one per bin: with a free direction in every
    bin no real shift pays for them (the withdrawn experiment 0003)."""
    return FAR_SIGMA ** 2 / C[0, 0] * (A @ C @ A.T)


def shape_state(occ_o: np.ndarray, occ_p: np.ndarray, wide: np.ndarray) -> dict:
    """Mean and covariance [bin, bin] of the occulted residual over blank-sky observations, the counting noise taken
    out of the diagonal and the result kept positive definite; with the wide covariance of ``wide_shapes``."""
    fo = occ_o / occ_p - 1
    cov = np.cov(fo, rowvar=False) - np.diag((1 / np.maximum(occ_o, 1.0)).mean(0))
    w, u = np.linalg.eigh(cov)
    cov = (u * np.maximum(w, 1e-8)) @ u.T
    return {"shape_mean": fo.mean(0).tolist(), "shape_cov": cov.tolist(), "shape_wide": np.asarray(wide, float).tolist()}


def normal(time: np.ndarray, observed: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    """Which of the occulted seconds given are in the normal mode and away from the low-gain mode.
    ``observed``, ``predicted`` [second, bin]."""
    time = np.asarray(time, float)
    if len(time) == 0:
        return np.zeros(0, bool)
    piece = (time // PIECE).astype(np.int64)
    uniq, inv = np.unique(piece, return_inverse=True)
    n = np.bincount(inv)
    o_all, p_all = np.bincount(inv, weights=observed.sum(1)), np.bincount(inv, weights=predicted.sum(1))
    o_line, p_line = np.bincount(inv, weights=observed[:, LINE].sum(1)), np.bincount(inv, weights=predicted[:, LINE].sum(1))
    with np.errstate(divide="ignore", invalid="ignore"):
        level = o_all / p_all
        contrast = (o_line / p_line) / ((o_all - o_line) / (p_all - p_line))
    full = n >= MIN_PIECE_S
    off = full & ~((level > LEVEL[0]) & (level < LEVEL[1]) & (contrast > CONTRAST[0]) & (contrast < CONTRAST[1]))
    keep = full & ~off
    if off.any():
        bad = uniq[off]
        k = np.clip(np.searchsorted(bad, uniq), 0, len(bad) - 1)
        nearest = np.minimum(np.abs(bad[k] - uniq), np.abs(bad[np.clip(k - 1, 0, len(bad) - 1)] - uniq))
        keep &= nearest > GUARD
    return keep[inv]


def spectrum(time: np.ndarray, observed: np.ndarray, predicted: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """Counts and prediction [bin] of the occulted seconds in the normal mode, and how many seconds went where."""
    ok = normal(time, observed, predicted)
    info = {"occulted_seconds": int(len(ok)), "normal_mode_seconds": int(ok.sum())}
    return observed[ok].sum(0).astype(float), predicted[ok].sum(0).astype(float), info


def _smooth(x: np.ndarray, width: int) -> np.ndarray:
    if width <= 1:
        return x
    pad = width // 2
    y = np.pad(x, pad, mode="edge")
    return np.convolve(y, np.ones(width) / width, mode="valid")


def fit(view_o: np.ndarray, view_p: np.ndarray, occ_o: np.ndarray, occ_p: np.ndarray, smooth: int = SMOOTH, wide: np.ndarray | None = None) -> dict:
    """Offset and slope per bin from blank-sky observations: counts and predictions [observation, bin] with the
    field in view and with the Earth in front of it. The counting noise of the occulted spectrum is taken out of
    the slope, and the slope is averaged over ``smooth`` neighbouring bins."""
    fv, fo = view_o / view_p - 1, occ_o / occ_p - 1
    eo2 = 1 / np.maximum(occ_o, 1.0)
    ev2 = 1 / np.maximum(view_o, 1.0)
    var = np.maximum(fo.var(0) - eo2.mean(0), 1e-8)
    cov = ((fv - fv.mean(0)) * (fo - fo.mean(0))).mean(0)
    slope = np.clip(_smooth(cov, smooth) / _smooth(var, smooth), 0.0, MAX_SLOPE)
    offset = fv.mean(0) - slope * fo.mean(0)
    h = offset + slope * fo
    spread = np.maximum((h ** 2).mean(0) - slope ** 2 * eo2.mean(0), 1e-8)
    w = spread / (spread + slope ** 2 * eo2)
    left = np.maximum(((fv - w * h) ** 2).mean(0) - ev2.mean(0), 0.0)
    so, sp = occ_o[:, STATE].sum(1), occ_p[:, STATE].sum(1)
    fs = so / sp - 1
    state_var = max(float(fs.var() - np.mean(1 / np.maximum(so, 1.0))), 1e-6)
    offset_full = _smooth(fv.mean(0) - fo.mean(0), smooth)          # sky against Earth when the shift is taken in full
    return {"offset": offset.tolist(), "slope": slope.tolist(), "spread": spread.tolist(), "left": left.tolist(),
            "offset_full": offset_full.tolist(), "state_mean": float(fs.mean()), "state_var": state_var, **({} if wide is None else shape_state(occ_o, occ_p, wide)),
            "observations": int(len(fv)), "smooth": int(smooth)}


def correction(occ_o: np.ndarray | None, occ_p: np.ndarray | None, cal: dict, seconds: int | None = None) -> tuple[np.ndarray, np.ndarray, dict]:
    """Factor on the prediction of every bin, the variance of the counting noise it carries into every bin, and
    what was read. Without enough occulted seconds the factor is 1."""
    nb = D.N_SPEC
    if occ_o is None or (seconds is not None and seconds < MIN_SECONDS) or occ_o.sum() <= 0:
        return np.ones(nb), np.zeros(nb), {"applied": False}
    offset, slope, spread = (np.asarray(cal[k], float) for k in ("offset", "slope", "spread"))
    fo, eo2 = occ_o / occ_p - 1, 1 / np.maximum(occ_o, 1.0)
    w = spread / (spread + slope ** 2 * eo2)
    r = outside(occ_o, occ_p, cal)
    full = np.asarray(cal.get("offset_full", offset), float)
    change = (1 - r) * w * (offset + slope * fo) + r * (full + fo)
    carried = (1 - r) * w * slope + r
    kev = D.pi_to_kev(D.SPEC_EDGES)
    band = lambda a, b: np.flatnonzero((kev[:-1] >= a) & (kev[1:] <= b))  # noqa: E731
    info = {"applied": True, "weight_median": float(np.median(w)), "outside_training": r,
            "occulted_residual": {n: float(occ_o[band(a, b)].sum() / occ_p[band(a, b)].sum() - 1) for n, (a, b) in
                                  (("26-100 keV", (26, 102.5)), ("64-73 keV", (64, 73.5)), ("154-258 keV", (148, 260)))},
            "change_of_the_background": {n: float(np.mean(change[band(a, b)])) for n, (a, b) in
                                         (("26-100 keV", (26, 102.5)), ("64-73 keV", (64, 73.5)), ("154-258 keV", (148, 260)))}}
    return 1 + change, carried ** 2 * eo2, info


def save(path: Path, cal: dict, **notes) -> None:
    json.dump(cal | notes, open(path, "w"), indent=1)


def load(path: Path) -> dict:
    return json.load(open(path))
