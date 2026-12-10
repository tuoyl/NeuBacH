"""Usable time beyond the official good time, and the exposure a source really gets in it.

Two things the background model makes possible and the official selection does not need
(docs/plan.md 8.16 - 8.18):

*Time.* The official good time asks for COR > 8, 300 s away from the SAA and a position
outside a geographic map. The model predicts the background from what the detectors
measure in the same second, so it holds in most of the time those cuts drop. What it does
not predict are short soft excesses where electrons of the outer belt reach the satellite:
at the lowest rigidities and around the SAA. ``usable`` keeps the pointed time above the
Earth limb outside those places.

*Exposure.* Source photons are lost in proportion to the rate ``v`` of the anticoincidence
shield: vetoed by chance (measured directly on the Crab, 3.15e-5 v) and by a second term
that grows as v squared; below 35 keV more is lost. The dead time of the detectors does not
contain this. The loss is 1-2% in the official good time, where the effective area was
calibrated, and up to 10% outside. ``effective_exposure`` gives the exposure of every
spectral bin relative to the conditions of the calibration; the response of an observation
is scaled with it (the background is predicted as observed and needs no correction).

The curves, ``loss = k1 e-5 v + k2 e-9 v^2`` per group of bins, are fitted on the Crab by
``scripts/cross_year/crab_probe.py`` and kept with the models as ``exposure_loss.json``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from neubach.data import dataset as D

V_REF = 400.0          # mean shield rate of the official good time of the Crab observations (counts/s per shield)
V_MAX = 2500.0         # the curves were fitted up to this rate; above it the time is not used
COR_MIN = 3.5          # GV; below it soft excesses of up to 10% of the background occur on blank sky
T_SAA_MIN = 1000.0     # s since the SAA; 600 s until 2026-11-24: the worst light-curve bins of the Crab lie at 600-1000 s (docs/plan.md 8.21, 8.22)
TN_SAA_MIN = 150.0     # s to the SAA
AFTER_SAA = 1500.0     # s since the SAA: before this the background of the added time is twice as uncertain (docs/plan.md 8.21)


def load(path: Path) -> dict:
    """Curves of ``exposure_loss.json``: {"bins": {band: [first, last + 1]}, "group": {band: group}, "k": {group: [k1, k2]}}."""
    return json.load(open(path))


def loss(v, k) -> np.ndarray:
    """Fraction of the source photons lost at the shield rate ``v``."""
    v = np.asarray(v, float)
    return 1e-5 * k[0] * v + 1e-9 * k[1] * v ** 2


def factor(veto, curves: dict, v_ref: float = V_REF) -> np.ndarray:
    """Share [second, spectral bin] of the live time a source has at the shield rate of every second,
    relative to the share at ``v_ref``, where the effective area was calibrated."""
    veto = np.asarray(veto, float)
    out = np.ones((len(veto), D.N_SPEC))
    for band, (a, b) in curves["bins"].items():
        k = curves["k"][curves["group"][band]]
        out[:, a:b] = ((1 - loss(veto, k)) / (1 - loss(v_ref, k)))[:, None]
    return out


def effective_exposure(live, veto, curves: dict, v_ref: float = V_REF) -> np.ndarray:
    """Exposure [spectral bin] of the seconds given: the live time less the loss at the shield rate."""
    return np.asarray(live, float) @ factor(veto, curves, v_ref)


FROZEN_MIN = 5         # s: the mean of 18 counters repeats for 2-3 s by chance, never for 5
FROZEN_AFTER = 32      # s: the models also read the shield rate averaged over 32 s


def frozen(time, veto, min_run: int = FROZEN_MIN, after: int = FROZEN_AFTER) -> np.ndarray:
    """Seconds in which the shield rate of the housekeeping does not change (docs/plan.md 8.23).

    The telemetry now and then repeats one value of the shield counters for many minutes while the other
    counters go on. The value is an input of the models and sets the exposure correction, so both are wrong
    there: in the one case found (Crab, P0111605063, 2600 s) the net rate was 2-3% low. True where a value
    other than zero stays the same for ``min_run`` consecutive seconds, and for ``after`` seconds behind it.
    ``time`` need not be sorted; seconds more than 1 s apart are not consecutive."""
    time, veto = np.asarray(time, float), np.asarray(veto, float)
    order = np.argsort(time, kind="stable")
    t, v = time[order], veto[order]
    new = np.r_[True, (np.diff(v) != 0) | (np.diff(t) > 1)]
    start = np.flatnonzero(new)
    length = np.diff(np.r_[start, len(v)])
    held = (np.repeat(length, length) >= min_run) & (v != 0) & np.isfinite(v)
    if after and held.any():
        ends = t[np.flatnonzero(held & np.r_[~held[1:], True])]
        k = np.searchsorted(ends, t, side="left") - 1                      # the last end of a run before this second
        held |= (k >= 0) & (t - ends[np.maximum(k, 0)] <= after)
    out = np.zeros(len(t), bool)
    out[order] = held
    return out


SHORT_WINDOW = 301     # s: the running median that reads the state through the counting noise of a rate of about 1 / s
SHORT_LEVEL = 8.0      # counts / s of the blind detector: normal is 1 (99.9% of the running medians below 7), the state is 27 - 55


def short_pulse_state(time, short_blind, window: int = SHORT_WINDOW, level: float = SHORT_LEVEL) -> np.ndarray:
    """Seconds in which the instrument is in the state of many short pulses (docs/backlog.md, item 6, 2026-12-07).

    On 2018-03-18/19 and on 2019-12-06 all 18 detectors counted 15 - 20 times their normal number of short-pulse
    events, a quarter to a half more events in all, a fifth more in CsI and a tenth fewer NaI counts below 35 keV:
    a setting of the instrument, not the particle environment. The monitors read it as a stronger environment and
    the model over-predicts by 3 - 6% at 27 - 50 keV. Read from the blind detector, which does not see the source
    (no second of 359 Crab exposures and 7 of MAXI J1820+070 is flagged). True where the running median of its
    short-pulse rate over ``window`` seconds is at or above ``level``. ``time`` need not be sorted; the median runs
    over the samples in order of time, so across gaps of an exposure as well: give one exposure at a time."""
    time, rate = np.asarray(time, float), np.asarray(short_blind, float)
    order = np.argsort(time, kind="stable")
    med = pd.Series(rate[order]).rolling(window, center=True, min_periods=min(window // 3, max(len(rate), 1))).median().to_numpy()
    out = np.zeros(len(rate), bool)
    out[order] = np.nan_to_num(med, nan=0.0) >= level
    return out


def usable(pred: pd.DataFrame) -> np.ndarray:
    """Seconds in which the background is predicted reliably and the exposure can be corrected:
    the official good time, and outside it the pointed time above the Earth limb with COR above
    ``COR_MIN``, away from the SAA and with a shield rate up to ``V_MAX``; in both, only seconds whose
    shield rate is not a repeated value of the telemetry (``frozen``)."""
    good = pred.mask_good.to_numpy()
    wide = pred.mask_wide.to_numpy() & (pred.veto <= V_MAX).to_numpy()
    quiet = ((pred.cor > COR_MIN) & (pred.t_saa > T_SAA_MIN) & (pred.tn_saa > TN_SAA_MIN)).to_numpy()
    steady = ~frozen(pred.time.to_numpy(float), pred.veto.to_numpy(float))
    normal = ~pred.short_state.to_numpy().astype(bool) if "short_state" in pred else True      # short_pulse_state
    return ((good & (pred.veto <= V_MAX).to_numpy()) | (wide & quiet)) & steady & normal
