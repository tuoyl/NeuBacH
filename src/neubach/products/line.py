"""Strength of the activation lines of an observation, from the dose history and from the blind detector.

After the tie (``neubach.products.tie``) the largest error of the background of an observation has the
shape of a line: a hump at 56 - 78 keV with its maximum at 67 keV, the decay of I-125 in the crystal
(35.5 keV and the K shell of tellurium), one percent of the rate there from observation to observation and
more between epochs. It is not shared with the counts above 150 keV, so the tie does not see it, and the
trees carry no dose history: before the lines have grown, and when the dose in the South Atlantic Anomaly
rises with the solar cycle, they are off by a few percent of these bins. Two things know the strength of
the line and a source reaches neither:

  state      the dose of the passages through the anomaly folded with the mean life of I-125 (85.7 days),
             from the dose map along the orbit since launch (scripts/cross_year/dose_history.py),
             relative to its mean over the training. It gives the slow part: how strong the line is at
             this date.
  contrast   the blind detector has the same crystal and the same lines. Its counts in the band of the
             line over its counts in the other bins below 154 keV, relative to the same ratio of the
             prediction, measure the line of this observation, with the counting noise of one detector
             out of 18. What it shows beyond the contrast expected at this date is added, weighted with
             that noise against how much the contrast varies.

The bins of the line are changed in proportion to the amplitude so found with one shape: the residual of
the science detectors per unit contrast on blank sky. No other bin is touched.

Status (docs/plan.md 8.19, 8.20): an experiment, off by default, superseded by ``neubach.products.occultation``, which
measures the same line with the science detectors themselves while the Earth hides the target. The Crab check
quoted below rested on the response at 64 - 73 keV, which is itself 1.3% off there (8.20 item 9). Calibrated on blank-sky observations the models
have not seen (scripts/cross_year/line_fit.py) it brings 64 - 73 keV per observation from 1.5% to 0.8% and
50 - 73 keV from 1.0% to 0.65%. On the Crab it fails: the six observations of the months after the training
show no excess at 64 - 73 keV in their net spectra (-0.1% to -0.2% of the background against the Crab of
2018) where blank sky of the same months is 1.4% above the prediction, so the correction takes too much
there (chi2/dof of the power-law fits 1.25 -> 1.45). Until blank sky and Crab are understood together this
must not be used for products. The correction is one factor per bin for the whole observation; the science
detectors do not enter it.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

LINE = (10, 17)          # bins of 56 - 78 keV: the band of the contrast
SHAPE = (10, 16)         # bins that are corrected, 56 - 73 keV (the bin above gains nothing on blank sky)
BINS = 30                # bins below the monitor band of the tie
MEAN_LIFE = 85.7 * 86400.0   # I-125, seconds
MIN_COUNTS = 2000        # of the blind detector in the band of the line; fewer: the state alone


def state_series(dose: np.ndarray, step: float, mean_life: float = MEAN_LIFE) -> np.ndarray:
    """Activation state on the grid of a dose-rate series that starts at launch: the dose folded with exp(-t / mean life)."""
    from scipy.signal import lfilter

    a = np.exp(-step / mean_life)
    return lfilter([1 - a], [1, -a], np.asarray(dose, float))


def state_at(time, cal: dict) -> float | None:
    """State at ``time`` relative to its mean over the training period, minus one; None outside the table."""
    s = cal.get("state")
    if s is None:
        return None
    x = (float(np.mean(time)) - s["t0"]) / s["step"]
    if not 0 <= x <= len(s["values"]) - 1:
        return None
    return float(np.interp(x, np.arange(len(s["values"])), s["values"]))


def contrast(blind: np.ndarray, expected: np.ndarray, line=LINE, bins: int = BINS):
    """Counts of the blind detector in the band of the line over those in the other bins, relative to the same
    ratio of what is expected; and its counting error. ``blind``, ``expected``: [..., bin]."""
    blind, expected = np.asarray(blind, float), np.asarray(expected, float)
    inside = np.zeros(blind.shape[-1], bool)
    inside[line[0]:line[1]] = True
    rest = ~inside
    rest[bins:] = False
    b1, b0 = blind[..., inside].sum(-1), blind[..., rest].sum(-1)
    m = (b1 / expected[..., inside].sum(-1)) / (b0 / expected[..., rest].sum(-1)) - 1
    return m, np.sqrt(1 / np.maximum(b1, 1) + 1 / np.maximum(b0, 1))


def amplitude(residual: np.ndarray, error: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Amplitude of the shape ``q`` in residual spectra [observation, bin] with the given errors."""
    w = q[:residual.shape[-1]] / error ** 2
    return (residual * w).sum(-1) / (q[:residual.shape[-1]] * w).sum(-1)


def fit(observed: np.ndarray, predicted: np.ndarray, blind: np.ndarray, state: np.ndarray | None = None,
        predicted_blind: np.ndarray | None = None) -> dict:
    """Calibration from blank-sky observations: counts [observation, bin] of the science detectors, their
    prediction (tied), the counts of the blind detector, and the state of every observation.
    ``predicted_blind``: the prediction summed over the seconds in which the blind detector was on, when
    those are not all seconds of the spectrum.

    ``ratio``: blind over prediction per bin. ``q``: residual of a bin per unit contrast, the shape of the
    line, from what the state leaves of both. ``kappa``: amplitude of ``q`` in the science residual per unit
    state; ``kappa_blind``: contrast per unit state. ``variance``: of the contrast around ``kappa_blind``
    times the state, beyond its counting noise."""
    s, p, b = (np.asarray(v, float) for v in (observed, predicted, blind))
    pb = p if predicted_blind is None else np.asarray(predicted_blind, float)
    r, err = (s / p - 1)[:, :BINS], (np.sqrt(np.maximum(s, 1)) / p)[:, :BINS]
    ratio = b.sum(0) / pb.sum(0)
    m, em = contrast(b, ratio * pb)
    noise = float(np.mean(em ** 2))
    kappa = kappa_blind = 0.0
    r0, m0 = r, m
    if state is not None:
        a = np.asarray(state, float)
        kappa_blind = float((a * m).sum() / (a ** 2).sum())
        m0 = m - kappa_blind * a
        r0 = r - a[:, None] * ((a[:, None] * r).sum(0) / (a ** 2).sum())
    var = max(float(np.mean(m0 ** 2)) - noise, 1e-8)
    q = np.zeros(s.shape[1])
    q[SHAPE[0]:SHAPE[1]] = (((m0 - m0.mean())[:, None] * (r0 - r0.mean(0))).mean(0) / var)[SHAPE[0]:SHAPE[1]]   # the line is nowhere else
    if state is not None:
        amp = amplitude(r, err, q)
        kappa = float((a * amp).sum() / (a ** 2).sum())
    return {"ratio": ratio, "q": q, "kappa": kappa, "kappa_blind": kappa_blind, "variance": var, "line": list(LINE), "bins": BINS}


def correction(blind: np.ndarray | None, predicted: np.ndarray, cal: dict, state: float | None = None):
    """Factor per bin on the predicted background of an observation, the variance of the amplitude of ``q``
    that is left (for the error model), and what was measured.

    ``blind``: counts of the blind detector per bin over the seconds of the spectrum (None: not available);
    ``predicted``: the background of the science detectors in the same seconds. The amplitude is what the
    state gives, plus what the blind detector shows beyond the contrast the state lets expect, weighted
    with the counting error of the contrast against how much it varies."""
    p = np.asarray(predicted, float)
    q, var = np.asarray(cal["q"], float), float(cal["variance"])
    a = 0.0 if state is None else state
    used = float(cal.get("kappa", 0.0)) * a
    info = {"state": state, "contrast": None, "contrast_error": None, "weight": 0.0, "amplitude": used}
    line = tuple(cal.get("line", LINE))
    if blind is None or np.asarray(blind, float)[line[0]:line[1]].sum() < MIN_COUNTS:
        return 1 + q * used, var, info
    m, em = contrast(blind, np.asarray(cal["ratio"], float) * p, line, int(cal.get("bins", BINS)))
    w = var / (var + em ** 2)
    used += w * (m - float(cal.get("kappa_blind", 0.0)) * a)
    info |= {"contrast": float(m), "contrast_error": float(em), "weight": float(w), "amplitude": float(used)}
    return 1 + q * used, var * (1 - w), info


def save(path: Path, cal: dict, **notes) -> None:
    out = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in cal.items()}
    Path(path).write_text(json.dumps(out | notes, indent=1))


def load(path: Path) -> dict:
    return json.loads(Path(path).read_text())
