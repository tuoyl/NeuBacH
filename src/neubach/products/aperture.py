"""Seconds in which something comes down the collimators that is neither the target nor predicted.

Detectors 2 and 9 look at 5.7 x 5.7 degrees of sky, the other 15 science detectors at 5.7 x 1.1.
A point source on the axis gives every detector the same rate. Electrons of the drift loss cone
(seen at L of about 2, mostly over the North Pacific on the way to the SAA, for some hundred
seconds at a time) come from all directions and give the wide detectors about five times as much;
they add up to 10% to the background below 100 keV and nothing above 150 keV, so the high-band
tie (``neubach.products.tie``) does not see them. The difference

    D = wide - 2/15 narrow        (counts of 26 - 100 keV, two wide and fifteen narrow detectors)

is free of the target but for a small share of its net counts (the effective areas of the detectors
differ a little, and so does the transmission of the two collimators when the pointing is off by
hundredths of a degree). What D is without such electrons is calibrated on blank sky,

    D = c0 live + cb predicted background + share (observed - predicted),

and ``monitor`` gives the excess over it in a running window with its significance. Seconds around
a significant excess are left out of the usable time (``flagged``); nothing is subtracted, the
monitor is too noisy for that (0.2% of the rate of the Crab in 128 s, three times that in the
sum of the detectors).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from neubach.products import tie as T

WIDE_DET = (2, 9)
RATIO = 2.0 / 15.0
BINS = (0, 21)          # spectral bins of 26 - 100 keV, first and last + 1
WINDOW = 128            # s
PAD = 64                # s left out on either side of a significant excess


def difference(wide, total) -> np.ndarray:
    """D per second from the counts of the two wide detectors and of all 17 (26 - 100 keV)."""
    wide, total = np.asarray(wide, float), np.asarray(total, float)
    return wide - RATIO * (total - wide)


def fit(wide, total, predicted, live) -> tuple[float, float]:
    """c0 and cb from blank-sky seconds (no source, no electrons to speak of): least squares of D on
    the live time and the predicted background."""
    a = np.column_stack([np.asarray(live, float), np.asarray(predicted, float)])
    c, *_ = np.linalg.lstsq(a, difference(wide, total), rcond=None)
    return float(c[0]), float(c[1])


def source_share(wide, total, predicted, live, cal: dict, rows=None) -> float:
    """Share of the net counts of the target that turns up in D, from the seconds given (the good
    time of the observation); the calibrated value where the target is too weak to tell."""
    rows = slice(None) if rows is None else rows
    wide, total, predicted, live = (np.asarray(v, float)[rows] for v in (wide, total, predicted, live))
    net = total.sum() - predicted.sum()
    if net < 30 * np.sqrt(max(total.sum(), 1.0)):
        return float(cal["source"])
    return float((difference(wide, total).sum() - cal["c0"] * live.sum() - cal["cb"] * predicted.sum()) / net)


def monitor(time, wide, total, predicted, live, cal: dict, share: float | None = None, window: int = WINDOW):
    """Excess of D over its expectation in a window of ``window`` seconds around every second (counts
    per second), and its significance; zero where the window holds less than half its seconds."""
    wide, total, predicted, live = (np.asarray(v, float) for v in (wide, total, predicted, live))
    share = cal["source"] if share is None else share
    expect = cal["c0"] * live + cal["cb"] * predicted + share * (total - predicted)
    top, n = T.window_sum(time, difference(wide, total) - expect, window)
    var = T.window_sum(time, wide + RATIO ** 2 * (total - wide), window)[0]
    ok = n >= window // 2
    return np.where(ok, top / np.maximum(n, 1), 0.0), np.where(ok, top / np.sqrt(np.maximum(var, 1.0)), 0.0)


def flagged(time, z, z_max: float, pad: int = PAD) -> np.ndarray:
    """Seconds within ``pad`` seconds of a second whose excess is above ``z_max`` sigma (not across gaps)."""
    return T.window_sum(time, np.asarray(z) > z_max, 2 * pad)[0] > 0


def save(path: Path, c0: float, cb: float, source: float, z_max: float, **notes) -> None:
    json.dump({"c0": c0, "cb": cb, "source": source, "z_max": z_max, "window": WINDOW, "pad": PAD, "bins": list(BINS)} | notes, open(path, "w"), indent=1)


def load(path: Path) -> dict:
    return json.load(open(path))
