"""Slow component of the background, taken from the blind detector.

The background of a year rises by 10-20 % while the particle environment at a given
place of the orbit rises by about 3 %: long-lived activation builds up. Trees fitted
to the count rate cannot follow a level they have not seen in training. The blind
detector sees the same rise (docs/plan.md 8.5), so the rise is taken from it:

1. *Reference.* The count rate of the blind detector in every spectral bin as a
   function of the place in the orbit and the particle monitors only, ``f(x)``.
2. *Slow level.* What the blind detector counts above that reference, averaged over
   the observations of the days around, per live second: ``L(T)``. The rise is the
   same number of counts per second at every rigidity, hence a level that is added
   and not a factor.
3. *Expected blind rate.* ``f(x) + L(T)``: the blind detector without its Poisson
   noise. It is the offset of the model of the science detectors, whose trees are
   left to learn the ratio of the science detectors to the blind one. That ratio
   changes by about 1 % over a year in which the level changes by 10-20 %, so
   little is left to extrapolate. (Not nothing: the slow rise of the blind
   detector is somewhat larger than that of the science detectors, which shows as
   a prediction 1-2 % too high above 100 keV a few months after the training.)

No count of the science detectors enters ``f`` or ``L``; both can be had for any
observation, of a source or of blank sky.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from neubach.data import dataset as D
from neubach.models import baseline as B

# Place in the orbit and particle monitors. The angle to the Sun is left out: for a
# given field it is the date in disguise.
REFERENCE_FEATURES = [c for c in B.ORBIT if c != "sun_ang"] + B.PARTICLE
REFERENCE_PARAMS = dict(learning_rate=0.1, num_leaves=31, min_data_in_leaf=500)
# Width of the Gaussian in time over which the level is averaged. Chosen on the
# validation observations of the first year (docs/plan.md 8.5): a narrower window
# lets the blind detector's own fluctuations into the prediction, a wider one loses
# the changes from day to day that the science detectors share.
SIGMA_DAYS = 10.0
LINEAR = False
BLIND_BINS = [f"sb_{i:02d}" for i in range(D.N_SPEC)]


def reference(df: pd.DataFrame, split: pd.Series, targets=BLIND_BINS, live: str = "live_blind", on: str = "blind_on",
              rounds: int = 1000, log=None) -> np.ndarray:
    """Counts per live second of every target column expected from the place in the
    orbit alone, for every row: array [row, target]."""
    exposure = np.where(df[on], df[live], 0.0).astype(float)
    out = np.empty((len(df), len(targets)))
    for k, target in enumerate(targets):
        booster, pred = B.fit_band(df, split, None, REFERENCE_FEATURES, rounds=rounds, target=target,
                                   expected=exposure, rows=df[on].to_numpy(), params=REFERENCE_PARAMS)
        out[:, k] = booster_rate(booster, df)
        if log is not None:
            log(f"reference {target}: trees {booster.best_iteration}")
    return out


def booster_rate(booster, df: pd.DataFrame) -> np.ndarray:
    return np.exp(booster.predict(df[REFERENCE_FEATURES], raw_score=True, num_iteration=booster.best_iteration))


def observation_sums(df: pd.DataFrame, counts: np.ndarray, rate: np.ndarray, live: np.ndarray, rows: np.ndarray):
    """Per observation: mean time, live time, counted and expected counts [observation, column]."""
    obsid = df["obsid"].to_numpy()[rows]
    ids, inv = np.unique(obsid, return_inverse=True)
    lv = live[rows]
    n = len(ids)
    add = lambda v: np.stack([np.bincount(inv, v[:, k], n) for k in range(v.shape[1])], axis=1)  # noqa: E731
    exposure = np.bincount(inv, lv, n)
    time = np.bincount(inv, df["time"].to_numpy(float)[rows] * lv, n) / exposure
    return ids, time, exposure, add(counts[rows].astype(float)), add(rate[rows] * lv[:, None])


def slow_level(time: np.ndarray, exposure: np.ndarray, counted: np.ndarray, expected: np.ndarray,
               at: np.ndarray | None = None, sigma_days: float = SIGMA_DAYS, linear: bool = LINEAR,
               leave_out: bool = False):
    """Excess of the counted over the expected counts per live second around the times
    ``at`` (default: the observations themselves), observations weighted with a
    Gaussian in time. With ``linear`` a straight line in time is fitted under those
    weights and read off at ``at``, so that a steady rise is followed up to the last
    observation; without, the weighted mean is taken, which lags behind there.
    Returns (level, its Poisson error), each [time, column]. ``leave_out`` drops the
    observation itself, for testing the choice of the width."""
    at = time if at is None else np.asarray(at, float)
    dt = (time[None, :] - at[:, None]) / 86400.0
    w = np.exp(-0.5 * (dt / sigma_days) ** 2) if sigma_days > 0 else (dt == 0).astype(float)
    if leave_out:
        w = np.where(dt == 0, 0.0, w)
    we = w * exposure
    s0 = we.sum(axis=1, keepdims=True)
    coef = w / s0                               # weight of each observation's excess counts
    if linear and sigma_days > 0:
        s1, s2 = (we * dt).sum(axis=1, keepdims=True), (we * dt ** 2).sum(axis=1, keepdims=True)
        det = s0 * s2 - s1 ** 2
        ok = det > 1e-9 * s0 * s2               # observations at more than one time
        coef = np.where(ok, w * (s2 - s1 * dt) / np.where(ok, det, 1.0), coef)
    return coef @ (counted - expected), np.sqrt((coef ** 2) @ counted)


def expected_blind(df: pd.DataFrame, rate: np.ndarray, sigma_days: float = SIGMA_DAYS, linear: bool = LINEAR,
                   rows: np.ndarray | None = None, targets=BLIND_BINS, live: str = "live_blind", on: str = "blind_on"):
    """Expected count rate of the blind detector for every row, ``f(x) + L(T)``
    [row, column], and the table of the levels per observation."""
    use = (df["mask_wide"] & df[on]).to_numpy() if rows is None else rows
    ids, time, exposure, counted, expect = observation_sums(df, df[list(targets)].to_numpy(), rate,
                                                            df[live].to_numpy(float), use)
    # every observation of the table gets a level, also one without usable blind data
    g = df.groupby("obsid", sort=True)["time"].mean()
    level, err = slow_level(time, exposure, counted, expect, at=g.to_numpy(float), sigma_days=sigma_days, linear=linear)
    row_level = level[np.searchsorted(g.index.to_numpy(), df["obsid"].to_numpy())]
    total = np.maximum(rate + row_level, 0.05 * rate)
    levels = pd.DataFrame(level, index=g.index, columns=[f"level_{c}" for c in targets])
    levels[[f"err_{c}" for c in targets]] = err
    levels.insert(0, "time", g.to_numpy(float))
    return total, levels
