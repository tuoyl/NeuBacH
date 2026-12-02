"""The background of a stretch of time tied to what the same detectors count at 154 - 258 keV.

The model predicts the background from quantities no source reaches. What it gets wrong, from
one observation to the next and from one orbit to the next inside an observation, it gets
wrong at all energies together: the residual of every bin follows the residual of the top of
the spectrum with a slope of about one half (docs/plan.md 8.18). Where the source is weak or
steady at 154 - 258 keV, those bins measure the error while it happens:

    e = (observed - predicted - source) / predicted      in 154 - 258 keV, over the stretch
    background of bin i  ->  predicted_i * (1 + slope_i * e)

The slopes come from blank sky (``fit``), one per bin, the same for all lengths of time.
``source`` is what the target itself adds to the monitor band; for a steady source it is its
net rate there over the whole observation (``steady_source``), so that the tie corrects the
changes inside the observation and leaves its mean level alone. For blank sky or a source
without flux above 150 keV it is zero and the level is corrected as well.

Not for a source that varies above 150 keV: its changes would be read as background. The
bins of the monitor themselves are not tied.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from neubach.data import dataset as D

KEV = D.pi_to_kev(D.SPEC_EDGES)
MONITOR = np.flatnonzero(KEV[:-1] >= 150.0)          # bins of 154 - 258 keV
WINDOW = 512                                         # s over which the monitor is read for a light curve
MIN_SECONDS = 64                                     # fewer seconds in reach of a window: not tied


def groups(time: np.ndarray, step: int) -> np.ndarray:
    """Index of the bin of ``step`` consecutive seconds each second belongs to; -1 for the remainders."""
    out = np.full(len(time), -1)
    run = np.cumsum(np.r_[0, np.diff(time) > 1])
    start = np.flatnonzero(np.r_[True, np.diff(run) > 0])
    stop = np.r_[start[1:], len(time)]
    k = 0
    for a, b in zip(start, stop):
        n = (b - a) // step
        out[a:a + n * step] = k + np.repeat(np.arange(n), step)
        k += n
    return out


def fit(observed: np.ndarray, predicted: np.ndarray, group: np.ndarray) -> np.ndarray:
    """Slope of the residual of every bin on that of the monitor, from blank sky.
    ``observed``, ``predicted`` [second, bin]; ``group`` the stretch of every second (-1: not used).
    The counting noise of the monitor is taken out of the regression."""
    ok = group >= 0
    n = group[ok].max() + 1
    add = lambda v: np.stack([np.bincount(group[ok], weights=v[ok, i], minlength=n) for i in range(v.shape[1])], axis=1)  # noqa: E731
    s, p = add(observed.astype(float)), add(predicted.astype(float))
    keep = p[:, MONITOR].sum(1) > 0                   # stretch numbers need not be consecutive
    s, p = s[keep], p[keep]
    sm, pm = s[:, MONITOR].sum(1), p[:, MONITOR].sum(1)
    x, noise = sm / pm - 1, sm / pm ** 2
    r = s / p - 1
    slope = (r * x[:, None]).sum(0) / ((x ** 2).sum() - noise.sum())
    slope[MONITOR] = 0.0
    return slope


def error(observed_monitor, predicted_monitor, source_monitor=0.0):
    """Fractional error of the background seen in the monitor band, and its counting noise."""
    p = np.asarray(predicted_monitor, float)
    return (np.asarray(observed_monitor, float) - p - source_monitor) / p, np.sqrt(np.maximum(observed_monitor, 1.0)) / p


def steady_source(observed: np.ndarray, predicted: np.ndarray, exposure: np.ndarray) -> float:
    """Net rate of the target in the monitor band per second of exposure, over the seconds given."""
    return float((observed[:, MONITOR].sum() - predicted[:, MONITOR].sum()) / exposure.sum())


def tied(observed: np.ndarray, predicted: np.ndarray, group: np.ndarray, slopes: np.ndarray, source_rate: float = 0.0,
         exposure: np.ndarray | None = None):
    """Background [stretch, bin] of the stretches of ``group`` with the tie applied, and the variance the
    counting noise of the monitor adds to it. ``source_rate``: counts of the target in the monitor band per
    second of ``exposure`` (default: the live time is not needed for blank sky)."""
    ok = group >= 0
    n = group[ok].max() + 1
    add = lambda v: np.stack([np.bincount(group[ok], weights=v[ok, i], minlength=n) for i in range(v.shape[1])], axis=1)  # noqa: E731
    s, p = add(observed.astype(float)), add(predicted.astype(float))
    src = 0.0 if exposure is None else source_rate * np.bincount(group[ok], weights=exposure[ok], minlength=n)
    e, noise = error(s[:, MONITOR].sum(1), p[:, MONITOR].sum(1), src)
    return p * (1 + slopes[None, :] * e[:, None]), (p * slopes[None, :] * noise[:, None]) ** 2


def window_sum(time, v, window: int = WINDOW) -> tuple[np.ndarray, np.ndarray]:
    """Sum of ``v`` over the seconds up to ``window // 2`` before and after each second, and how many
    seconds that is. ``time`` in seconds, increasing; a window does not reach across a gap in it."""
    v, h = np.asarray(v, float), window // 2
    out, n = np.zeros(len(v)), np.zeros(len(v), int)
    brk = np.flatnonzero(np.diff(np.asarray(time)) > 1) + 1
    for a, b in zip(np.r_[0, brk], np.r_[brk, len(v)]):
        c = np.r_[0.0, np.cumsum(v[a:b])]
        i = np.arange(b - a)
        lo, hi = np.maximum(i - h, 0), np.minimum(i + h + 1, b - a)
        out[a:b], n[a:b] = c[hi] - c[lo], hi - lo
    return out, n


def running_error(time, observed_monitor, predicted_monitor, source_monitor=None, window: int = WINDOW) -> np.ndarray:
    """Per second, the fractional error of the background read from the monitor band in a window of
    ``window`` seconds centred on it (``window_sum``); zero where fewer than ``MIN_SECONDS`` are in reach.
    On blank sky the error of bins of 128 s is smallest with 512 s: shorter windows carry the counting
    noise of the monitor (0.7% in 128 s), longer ones miss the changes from one orbit to the next."""
    pm = np.asarray(predicted_monitor, float)
    net = np.asarray(observed_monitor, float) - pm - (0.0 if source_monitor is None else np.asarray(source_monitor, float))
    (top, n), (bottom, _) = window_sum(time, net, window), window_sum(time, pm, window)
    return np.where((n >= MIN_SECONDS) & (bottom > 0), top / np.where(bottom > 0, bottom, 1.0), 0.0)


def apply(time, observed: np.ndarray, predicted: np.ndarray, slopes: np.ndarray, reference: np.ndarray | None = None,
          exposure: np.ndarray | None = None, window: int = WINDOW):
    """The tie second by second. ``observed``, ``predicted`` [second, bin] of consecutive seconds of one
    observation (gaps allowed). Returns the tied prediction [second, bin] and the error read per second.

    ``reference`` None: the target adds nothing at 154 - 258 keV, and the level of the background is
    corrected with its changes. Otherwise the seconds (a mask) that set the level: the target is taken
    as steady, at its net rate in the monitor band over these seconds per unit of ``exposure`` (default:
    per second), and the prediction keeps its mean there."""
    observed, predicted = np.asarray(observed, float), np.asarray(predicted, float)
    sm, pm = observed[:, MONITOR].sum(1), predicted[:, MONITOR].sum(1)
    source = None
    if reference is not None:
        x = np.ones(len(sm)) if exposure is None else np.asarray(exposure, float)
        source = (sm[reference].sum() - pm[reference].sum()) / x[reference].sum() * x
    e = running_error(time, sm, pm, source, window)
    return predicted * (1 + np.asarray(slopes)[None, :] * e[:, None]), e


def noise(time, observed: np.ndarray, predicted: np.ndarray, slopes: np.ndarray, rows: np.ndarray | None = None,
          reference: np.ndarray | None = None, exposure: np.ndarray | None = None, window: int = WINDOW) -> float:
    """Variance the counting noise of the monitor leaves in the tied background summed over ``rows`` (a mask;
    default all), as a fraction f: the covariance of the fractional error of bins i and j grows by
    slope_i slope_j f. The arguments are those of ``apply``."""
    observed, predicted = np.asarray(observed, float), np.asarray(predicted, float)
    sm, pm = observed[:, MONITOR].sum(1), predicted[:, MONITOR].sum(1)
    u = predicted @ np.asarray(slopes) * (1.0 if rows is None else np.asarray(rows, float))
    if u.sum() <= 0:
        return 0.0
    u = u / u.sum()
    bottom, n = window_sum(time, pm, window)
    ok = (n >= MIN_SECONDS) & (bottom > 0)
    w = window_sum(time, np.where(ok, u / np.where(bottom > 0, bottom, 1.0), 0.0), window)[0]     # weight of the monitor counts of every second
    if reference is not None:
        x = np.ones(len(sm)) if exposure is None else np.asarray(exposure, float)
        w = w - np.where(reference, (w * x).sum() / x[reference].sum(), 0.0)
    return float((w ** 2 * sm).sum())


def save(path: Path, slopes: np.ndarray, **notes) -> None:
    json.dump({"monitor_bins": MONITOR.tolist(), "slope": np.asarray(slopes, float).tolist()} | notes, open(path, "w"), indent=1)


def load(path: Path) -> np.ndarray:
    return np.asarray(json.load(open(path))["slope"], float)
