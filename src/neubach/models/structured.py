"""Structured background model (plan 4.1, 8.33): prompt part, activation from the measured dose, constant.

Counts of spectral bin i in a second with live time L:

    L * [ exp( f_i(x) + sum_m g_im * log M_m ) + sum_k w_ik * a_k + c_i ]

- prompt part: f is a small network of where the satellite is and how it points (``GEO``: rigidity, latitude,
  longitude, ascending or not, elevation of the pointing above the Earth's limb, Sun angle, time since and until
  the SAA): inputs that do not leave their range when the orbit decays. M are measured rates (the monitors), entering
  as a power law, so that outside their range the prediction follows them.
- activation: a_k are the states of the measured dose (scripts/physics_study/dose_states.py), w >= 0.
- c >= 0: what follows neither (long-lived and intrinsic radioactivity).

Fitted by scripts/m2/fit.py (Poisson likelihood, all bins together); ``Saved`` applies a fitted model to the arrays
of a cache (scripts/m2/cache.py).
"""
from pathlib import Path

import numpy as np
import torch

from neubach.data import dataset as D

N = D.N_SPEC
GEO = ["cor", "lat", "lon", "ascending", "elv", "dye_elv", "sun_ang", "sunshine", "t_saa", "tn_saa"]
ELV_EDGE = 10.0          # degrees: the fit sees the field at least this far above the limb (mask_wide)


def geometry(x: np.ndarray, names: list[str]) -> np.ndarray:
    """Inputs of the prompt network from the columns ``names`` of ``x``: bounded, periodic where they are angles."""
    c = {n: x[:, names.index(n)].astype(np.float64) for n in GEO}
    # a position that is not on the Earth is a fill value of the orbit file (-14317 in 347 s of P0501293039): the second
    # has no geometry, so it is neither fitted nor predicted (it gave a rate of 1e34 where no fit had seen it)
    off = (np.abs(c["lat"]) > 90.0) | (np.abs(c["lon"]) > 1000.0)
    c["lat"], c["lon"] = np.where(off, np.nan, c["lat"]), np.where(off, np.nan, c["lon"])
    lon = np.deg2rad(c["lon"])
    cols = [np.log(np.clip(c["cor"], 0.5, None)), c["lat"] / 43.0, np.sin(lon), np.cos(lon), np.sin(2 * lon), np.cos(2 * lon), c["ascending"],
            np.clip(c["elv"], -90, 180) / 90.0, np.clip(c["dye_elv"], -90, 180) / 90.0, c["sun_ang"] / 180.0, c["sunshine"],
            np.log1p(np.clip(c["t_saa"], 0, 2e4) / 300.0), np.log1p(np.clip(c["tn_saa"], 0, 2e4) / 300.0)]
    return np.column_stack(cols).astype(np.float32)


def monitors(x: np.ndarray, names: list[str], which: list[str]) -> np.ndarray:
    """Logarithms of the monitors ``which`` (columns ``names`` of ``x``); a rate that is not positive counts as 0.001.
    A monitor written "a/b" is the ratio of two columns (a colour): it does not change when all detectors of a group
    lose the same share of their rate, as the CsI crystals did in the campaign of 2024-08-29 (their rates 31% lower in
    every band while shield, blind detector and science rate stayed; a power law of the absolute CsI rates then
    under-predicted the background by 15%)."""
    if not which:
        return np.zeros((len(x), 0), np.float32)
    col = lambda n: np.log(np.clip(np.asarray(x[:, names.index(n)], dtype=np.float64), 1e-3, None))  # noqa: E731
    return np.column_stack([col(m.split("/")[0]) - col(m.split("/")[1]) if "/" in m else col(m) for m in which]).astype(np.float32)


CSI_TOTAL = "self_csi_s256"
CSI_OTHER = ("veto_s32", "pm_s32", "blind_30-50_s256", "blind_50-80_s256", "blind_100-150_s256")


def csi_design(x: np.ndarray, names: list[str]) -> np.ndarray:
    """Regressors of the expected logarithm of the total CsI rate: a constant, position and pointing (``geometry``) and
    the logarithms of rates of other hardware (shield, particle monitor, three bands of the blind detector)."""
    g = geometry(np.asarray(x[:, [names.index(n) for n in GEO]]), GEO).astype(np.float64)
    o = np.log(np.clip(np.asarray(x[:, [names.index(n) for n in CSI_OTHER]], dtype=np.float64), 1e-3, None))
    return np.column_stack([np.ones(len(g)), g, o])


def csi_fit(x: np.ndarray, names: list[str], rows: np.ndarray) -> np.ndarray:
    """Coefficients of ``csi_design`` by least squares on the seconds ``rows`` (the usable time of the training)."""
    A = csi_design(x, names)
    y = np.log(np.clip(np.asarray(x[:, names.index(CSI_TOTAL)], dtype=np.float64), 1e-3, None))
    ok = np.asarray(rows, bool) & np.isfinite(A).all(1) & np.isfinite(y)
    return np.linalg.lstsq(A[ok], y[ok], rcond=None)[0]


def csi_log_scale(x: np.ndarray, names: list[str], obsid: np.ndarray, coef: np.ndarray, rows: np.ndarray, threshold: float = 0.0) -> np.ndarray:
    """Logarithm of the CsI scale of the observation every second belongs to (experiment 0022): the median, over the
    seconds ``rows`` of the observation, of observed minus expected log CsI rate. The CsI crystals track the fast
    variation of the particle background better than anything else on board, and their rate can change for an
    instrumental reason by one factor for days (31% lower in every band in the campaign of 2024-08-29, with every
    other detector unchanged). Dividing the CsI monitors of an observation by its scale takes that out and keeps the
    variation in time. Observations without usable seconds get 0.
    ``threshold``: scales within exp(+-threshold) count as 1 (experiment 0023). The expectation itself drifts by a few
    per cent after the training (the relation of CsI and shield changes with the orbit), which is not instrumental and
    must stay in the monitors; an instrumental change is a step far outside the spread (2.6% inside the training)."""
    import pandas as pd

    A = csi_design(x, names)
    y = np.log(np.clip(np.asarray(x[:, names.index(CSI_TOTAL)], dtype=np.float64), 1e-3, None))
    res = np.where(np.asarray(rows, bool) & np.isfinite(A).all(1) & np.isfinite(y), y - A @ np.asarray(coef, float), np.nan)
    s = pd.Series(res).groupby(np.asarray(obsid)).transform("median").fillna(0.0).to_numpy()
    return np.where(np.abs(s) > threshold, s, 0.0)


def csi_scaled(x: np.ndarray, names: list[str], log_scale: np.ndarray) -> np.ndarray:
    """A copy of ``x`` with every CsI column (names that begin with csi or self_csi) divided by the scale."""
    out = np.array(x, dtype=np.float64)
    for j, n in enumerate(names):
        if n.startswith(("csi", "self_csi")):
            out[:, j] /= np.exp(log_scale)
    return out


CSI_BANDS = tuple(f"csi_b{i}_s256" for i in range(9))


def _csi_step_residual(x: np.ndarray, names: list[str], coef: np.ndarray | None, rows: np.ndarray, step: int = 1 << 20):
    """Design matrix and log rates (total, nine bands) of the seconds ``rows`` that have every input, read in pieces
    (the cache is a memory map), and the positions of those seconds."""
    A, Y, at = [], [], []
    rows = np.asarray(rows, bool)
    for a in range(0, len(x), step):
        part = np.asarray(x[a:a + step])
        d = csi_design(part, names)
        y = np.log(np.clip(np.column_stack([np.asarray(part[:, names.index(n)], dtype=np.float64) for n in (CSI_TOTAL, *CSI_BANDS)]), 1e-3, None))
        ok = rows[a:a + step] & np.isfinite(d).all(1) & np.isfinite(y).all(1)
        at.append(a + np.flatnonzero(ok))
        if coef is None:
            A.append(d[ok])
            Y.append(y[ok])
        else:
            Y.append((y[ok] - d[ok] @ np.asarray(coef, float)).astype(np.float32))
    return (np.concatenate(A) if coef is None else None), np.concatenate(Y), np.concatenate(at)


def csi_step_fit(x: np.ndarray, names: list[str], rows: np.ndarray) -> np.ndarray:
    """Coefficients [regressor, 10] of ``csi_design`` for the logarithm of the total CsI rate (column 0) and of its nine
    bands ``CSI_BANDS``, by least squares on the seconds ``rows`` (usable time of the training)."""
    A, Y, _ = _csi_step_residual(x, names, None, rows)
    return np.linalg.lstsq(A, Y, rcond=None)[0]


def csi_step_scale(x: np.ndarray, names: list[str], obsid: np.ndarray, coef: np.ndarray, rows: np.ndarray, threshold: float = 0.1,
                   table: bool = False):
    """Logarithm of the CsI scale of the observation every second belongs to, zero unless the CsI is in another
    instrumental state, and the observations it is not zero for {observation: log scale} (experiment 0027).

    The CsI rates can change for an instrumental reason for a whole campaign (2024-08-29/30: every band 21 to 41% low,
    with shield, particle monitor and blind detector unchanged), and a model that reads them as a monitor is then off
    by 15%. The state is recognised by the nine bands together: the median, over the seconds ``rows`` of an
    observation, of observed minus expected logarithm (``csi_step_fit``) has the same sign in all nine bands and is
    beyond ``threshold`` in all nine. The scale is then that median of the total rate, one factor for every CsI column
    (``csi_scaled``): the ratios between the bands carry what this observation's background is and are kept (scaling
    every band to its own expectation over-corrects: the level 6% low instead of 1%).
    Asking for all nine bands keeps out what the total alone let in (0025): the state with 17 times the usual rate of
    short events (2018-03, 2019-12), where only the total CsI rate is high and the background itself is different, and
    the slow drift of the expectation after the training, which moves the bands by different amounts.
    It is applied at prediction only, to fits that saw the rates as they are: no observation of the training is in
    that state, and a fit that sees scaled inputs for one that is not (P0202041079 in 0025) changes everywhere.
    ``table``: also the medians per observation (columns total and ``CSI_BANDS``) as a third result."""
    import pandas as pd

    key = pd.Series(np.asarray(obsid)).astype(str).to_numpy()
    _, res, at = _csi_step_residual(x, names, coef, rows)
    per = pd.DataFrame(res, columns=["total", *CSI_BANDS]).groupby(key[at]).median().astype(np.float64)
    b = per[list(CSI_BANDS)]
    fired = (b > threshold).all(axis=1) | (b < -threshold).all(axis=1)
    scale = per.total.where(fired, 0.0)
    out = scale.reindex(key).fillna(0.0).to_numpy(), {o: float(scale[o]) for o in per.index[fired]}
    return (*out, per) if table else out


class Model(torch.nn.Module):
    def __init__(self, n_geo: int, n_mon: int, n_state: int, mean_rate: torch.Tensor, width: int = 128, const: bool = True, follow: float = 0.0,
                 act_mon: tuple = ()):
        """``const=False``: no constant term (experiment 0033). What follows neither the orbit nor the short dose
        states is then carried by the states of long time constants, and falls with the dose when the orbit decays;
        with the constant, a fit on years of nearly steady dose cannot tell the two apart."""
        super().__init__()
        self.const = bool(const)
        # ``follow`` (phi): the share of the constant that goes with the last dose state (the longest time constant;
        # the states arrive divided by their mean of the training, so the factor is 1 there on average). Fixed, not
        # fitted: over the years of the training that state moves by a few per cent and the fit cannot tell.
        self.follow = float(follow)
        self.net = torch.nn.Sequential(torch.nn.Linear(n_geo, width), torch.nn.SiLU(), torch.nn.Linear(width, width), torch.nn.SiLU(),
                                       torch.nn.Linear(width, width), torch.nn.SiLU(), torch.nn.Linear(width, N))
        with torch.no_grad():
            self.net[-1].bias.copy_(torch.log(0.6 * mean_rate))
            self.net[-1].weight.mul_(0.1)
        self.gamma = torch.nn.Parameter(torch.zeros(n_mon, N))
        inv = lambda v: torch.log(torch.expm1(v))                       # noqa: E731, inverse of softplus
        self.w = torch.nn.Parameter(inv(0.3 * mean_rate / max(n_state, 1)).repeat(max(n_state, 1), 1))
        self.c = torch.nn.Parameter(inv(0.1 * mean_rate))
        self.n_state = n_state
        # ``act_mon``: the monitors (their columns) that are rates of a detector with activation of its own (CsI bands,
        # blind detector). Each is taken as prompt + activation, the activation a non-negative sum of the dose states,
        # and only its prompt part enters the prompt term: ln(rate - states @ v), with rate and v in units of the mean
        # rate of the monitor. Without it a monitor that carries activation serves the fit as a proxy of the activation
        # of the science detectors, which holds only while the two are in a fixed proportion (not during the build-up
        # of the first year).
        self.register_buffer("act_mon", torch.as_tensor(list(act_mon), dtype=torch.long), persistent=False)   # not in the state: fits made before it load as they are
        self.v = torch.nn.Parameter(inv(torch.full((max(n_state, 1), len(act_mon)), 0.05 / max(n_state, 1)))) if len(act_mon) else None

    def parts(self, geo, mon, states):
        if self.v is not None and self.n_state:
            m = mon[:, self.act_mon]
            left = torch.clamp(1.0 - (states @ torch.nn.functional.softplus(self.v)) * torch.exp(-m), min=0.05)
            mon = mon.index_copy(1, self.act_mon, m + torch.log(left))
        prompt = torch.exp(self.net(geo) + mon @ self.gamma)
        act = states @ torch.nn.functional.softplus(self.w) if self.n_state else torch.zeros_like(prompt)
        const = torch.nn.functional.softplus(self.c).expand_as(prompt) if self.const else torch.zeros_like(prompt)
        if self.follow and self.n_state:
            const = const * (1.0 - self.follow + self.follow * states[:, -1:])
        return prompt, act, const

    def forward(self, geo, mon, states):
        return sum(self.parts(geo, mon, states))


def hybrid(trees: np.ndarray, shape: np.ndarray) -> np.ndarray:
    """Predicted counts [second, bin] with the total of ``trees`` and the distribution over the bins of ``shape``
    (experiment 0014): shape * sum(trees) / sum(shape), second by second. Level and time variation are then those
    of the trees, which have every measured input; the spectral shape is that of the structured model, whose
    activation components each follow their own history. A second without a finite ``shape`` keeps the trees."""
    trees, shape = np.asarray(trees, float), np.asarray(shape, float)
    total = shape.sum(1)
    ok = np.isfinite(total) & (total > 0) & np.isfinite(trees).all(1)
    out = trees.copy()
    out[ok] = shape[ok] * (trees[ok].sum(1) / total[ok])[:, None]
    return out


def narrow(trees: np.ndarray, shape: np.ndarray, degree: int = 2, use: np.ndarray | None = None) -> np.ndarray:
    """The trees with only the narrow spectral structure of ``shape`` (experiment 0015): trees * exp(r - q), with
    r = ln(shape / trees) and q the polynomial of ``degree`` in ln E fitted to r over the bins of every second.
    The broad shape and the level stay those of the trees; what changes is what a smooth curve cannot follow: the
    lines. ``use``: the seconds to change (default all); the others, and seconds where either prediction is not
    finite and positive, keep the trees."""
    trees, shape = np.asarray(trees, float), np.asarray(shape, float)
    ok = np.isfinite(trees).all(1) & np.isfinite(shape).all(1) & (trees > 0).all(1) & (shape > 0).all(1)
    if use is not None:
        ok &= np.asarray(use, bool)
    out = trees.copy()
    if ok.any():
        kev = D.pi_to_kev(D.SPEC_EDGES)
        A = np.vander(np.log(np.sqrt(kev[:-1] * kev[1:]) / 60.0), degree + 1)
        r = np.log(shape[ok] / trees[ok])
        smooth = (A @ np.linalg.lstsq(A, r.T, rcond=None)[0]).T
        out[ok] = trees[ok] * np.exp(r - smooth)
    return out


def line_window(trees: np.ndarray, shape: np.ndarray, first: int, last: int, side: int = 2, use: np.ndarray | None = None) -> np.ndarray:
    """The trees with the bins ``first`` to ``last`` taken from ``shape`` relative to their neighbours (experiment
    0016): in those bins trees * exp(r - b), r = ln(shape / trees), b the straight line in ln E through the mean of r
    over the ``side`` bins below and over the ``side`` bins above the window. Every other bin is the trees. With the
    window on 64 - 73 keV this is the strength of the 67 keV activation line as the structured model has it.
    ``use``: the seconds to change; the others, and seconds where a prediction is missing, keep the trees."""
    trees, shape = np.asarray(trees, float), np.asarray(shape, float)
    lo, hi = first, last + 1
    cols = slice(lo - side, hi + side)
    ok = np.isfinite(trees[:, cols]).all(1) & np.isfinite(shape[:, cols]).all(1) & (trees[:, cols] > 0).all(1) & (shape[:, cols] > 0).all(1)
    if use is not None:
        ok &= np.asarray(use, bool)
    out = trees.copy()
    if ok.any():
        kev = D.pi_to_kev(D.SPEC_EDGES)
        x = np.log(np.sqrt(kev[:-1] * kev[1:]) / 60.0)
        r = np.log(shape[ok] / trees[ok])
        a, b = r[:, lo - side:lo].mean(1), r[:, hi:hi + side].mean(1)
        xa, xb = x[lo - side:lo].mean(), x[hi:hi + side].mean()
        base = a[:, None] + (b - a)[:, None] * ((x[lo:hi] - xa) / (xb - xa))[None, :]
        out[np.ix_(np.flatnonzero(ok), np.arange(lo, hi))] = trees[ok, lo:hi] * np.exp(r[:, lo:hi] - base)
    return out


def neighbour_factors(start: np.ndarray, counts: np.ndarray, pred: np.ndarray, usable: np.ndarray, targets: np.ndarray,
                      days: float = 30.0, wide: float = 120.0, least: int = 3, before: bool = False,
                      nearest: float = 0.5, shape_only: bool = False, robust: bool = False) -> np.ndarray:
    """What blank-sky observations near in time say the model gets wrong, bin by bin (experiment 0013).

    ``start`` [observation], ``counts`` and ``pred`` [observation, bin]: the good time of blank-sky observations summed,
    predicted by the same fit as the targets; ``usable``: which of them may be used (not the ones the fit of a
    cross-prediction left out together with the target). ``targets``: start times. For every target the factor
    observed / predicted of the usable observations between half a day and ``days`` away, weighted with
    exp(-distance / (days / 3)); with fewer than ``least`` of them the window is ``wide``; with still fewer the
    factor is 1. ``before``: only observations that start before the target (what is known when it is taken).
    ``nearest``: the smallest distance in days (0.5 keeps the target itself out; 5 stands for the days it takes until an
    observation is reduced and at hand). ``shape_only``: the factor is normalised so that the predicted total of the
    neighbours is unchanged: it corrects the distribution over the bins and leaves the level to the model and to the
    product layer. ``robust``: per bin the median over the neighbours of their own factors instead of the factor of
    their sum, so that one campaign the model gets wrong does not set the correction (experiment 0019).
    The structured model has one set of coefficients for eight years; what it misses changes slowly (gain, solar
    cycle, a line whose history is not exactly a sum of the states), and the neighbours measure it."""
    out = np.ones((len(targets), counts.shape[1]))
    for i, t in enumerate(targets):
        dt = (start - t) / 86400.0
        for window in (days, wide):
            near = usable & (np.abs(dt) > nearest) & ((dt < 0) if before else True) & (np.abs(dt) < window)
            if near.sum() >= least:
                c, p = counts[near], pred[near]
                if shape_only:
                    p = p * (c.sum(1) / np.clip(p.sum(1), 1e-9, None))[:, None]          # every neighbour at its own level
                if robust:
                    out[i] = np.median(c / np.clip(p, 1e-9, None), axis=0)
                else:
                    w = np.exp(-np.abs(dt[near]) / (window / 3.0))
                    out[i] = (w[:, None] * c).sum(0) / np.clip((w[:, None] * p).sum(0), 1e-9, None)
                break
    return out


STATE_STEP = (0.0, 2.5e-5, 1e-4, 4e-4)                          # variance of the step at the cut (0, 0.5%, 1%, 2%)
STATE_Q = (1e-8, 1e-7, 3e-7, 1e-6, 3e-6, 1e-5, 3e-5, 1e-4)      # variance of the log ratio gained per day
STATE_S = (1.0, 2.0, 4.0, 8.0)                                  # factor on the scatter per campaign of the training period


def _campaigns(days: np.ndarray, z: np.ndarray, v: np.ndarray, apart: float):
    """Observations less than ``apart`` days after the one before are one measurement: the mean weighted with 1 / v, at
    the time of the last of them."""
    k = np.concatenate([[0], np.cumsum(np.diff(days) > apart)])
    n = int(k.max()) + 1
    w = 1.0 / v
    zc, wc, tc = np.zeros((n, z.shape[1])), np.zeros((n, z.shape[1])), np.zeros(n)
    np.add.at(zc, k, z * w)
    np.add.at(wc, k, w)
    np.maximum.at(tc, k, days)
    return tc, zc / wc, 1.0 / wc


def state_factors(start: np.ndarray, counts: np.ndarray, pred: np.ndarray, cut: float, targets: np.ndarray, delay: float = 5.0,
                  apart: float = 2.0, level: bool = True, clip: float = 3.0, least: int = 3, variance: bool = False):
    """The residual of a fit as a slowly varying state, measured by the blank sky taken after the fit (experiment 0026).

    ``start`` [observation, mission seconds], ``counts`` and ``pred`` [observation, bin]: the good time of blank-sky
    observations summed, predicted by one fit that used the observations before ``cut`` and none after. ``targets``:
    start times. Returns the factor [target, bin] on the prediction of every target; 1 for targets before ``cut``.

    The state is the logarithm of observed / predicted: one component per bin for the distribution over the bins (every
    observation at its own level) and one for the level. Inside the training period it is zero: the fit has absorbed
    it, and a correction from neighbours only adds their noise there. At ``cut`` a bin may take a step (what the fit
    does not carry over is there with the first campaign, about 1%, and does not grow from zero); after it the state is
    a random walk with a variance per day. A measurement is a campaign (observations less than ``apart`` days apart,
    whose residuals move together) with its counting variance plus a scatter per campaign: the one seen inside the
    training period times a factor. Step, variance per day and factor are not chosen: every combination of STATE_STEP,
    STATE_Q and STATE_S runs as its own filter, and the state is their mean weighted with the likelihood of their
    one-step predictions of the campaigns so far, per component, from the first campaign on. Where the drift is small
    against the scatter of a campaign the factor therefore stays near 1: the gain the rolling correction of 0019
    lacked (0020).
    The level takes no step and stays 0 until ``least`` campaigns are in (one campaign off in level is common, and
    the level of the first weeks after a fit is right). ``clip``: a campaign further than this many sigma from its
    prediction counts as one at that distance, so that an instrumental state of one campaign is not carried on.
    A target uses the campaigns that ended at least ``delay`` days before it starts (the days until an observation is
    reduced and at hand): the factor is what is known when the target is taken.
    ``level`` False: the level component is not applied, and the factor leaves the predicted total unchanged (for the
    mean predicted spectrum after the cut). ``variance``: also the variance [target, bin + 1] of the state (last
    column: the level), from the spread of the filters and their own variances."""
    start, counts, pred, targets = (np.asarray(a, float) for a in (start, counts, pred, targets))
    n_bin = counts.shape[1]
    order = np.argsort(start)
    start, counts, pred = start[order], counts[order], pred[order]
    out, var = np.ones((len(targets), n_bin)), np.zeros((len(targets), n_bin + 1))
    inside = start < cut
    if inside.sum() < 2 or (~inside).sum() < 1:
        return (out, var) if variance else out
    days = start / 86400.0
    lev = counts.sum(1) / pred.sum(1)
    z = np.concatenate([np.log(np.clip(counts, 1, None) / (pred * lev[:, None])), np.log(lev)[:, None]], 1)
    v = np.concatenate([1.0 / np.clip(counts, 1, None), 1.0 / counts.sum(1, keepdims=True)], 1)
    _, zi, vi = _campaigns(days[inside], z[inside], v[inside], apart)
    s = np.clip((zi ** 2).mean(0) - vi.mean(0), 1e-7, None)                     # scatter per campaign beyond counting
    t, zf, vf = _campaigns(days[~inside], z[~inside], v[~inside], apart)
    share = pred[~inside].sum(0) / pred[~inside].sum()
    grid = np.array([(a, b, c) for a in STATE_STEP for b in STATE_Q for c in STATE_S])
    step, q, fs = grid[:, 0:1], grid[:, 1:2], grid[:, 2:3]
    r = s[None, :] * fs
    m, p, ll = np.zeros((len(grid), n_bin + 1)), np.repeat(step, n_bin + 1, 1), np.zeros((len(grid), n_bin + 1))
    no_step = step == 0
    start_level = no_step & (q == q.min()) & (fs == 1.0)                         # the level before ``least`` campaigns
    after, last = [], cut / 86400.0
    for k in range(len(t)):                                                     # all filters at once
        p = p + q * (t[k] - last)
        last = t[k]
        f = p + vf[k] + r
        e = zf[k] - m
        if clip:
            f = np.where(e * e > clip * clip * f, e * e / (clip * clip), f)
        ll = ll - 0.5 * (np.log(f) + e * e / f)
        gain = p / f
        m, p = m + gain * e, (1 - gain) * p
        after.append((m, p, ll))
    for i, target in enumerate(targets / 86400.0):
        k = int(np.searchsorted(t, target - delay, side="right")) if target >= cut / 86400.0 else 0
        if k == 0:
            continue
        mk, pk, lk = after[k - 1]
        w = np.exp(lk - lk.max(0))
        w[:, n_bin:] = w[:, n_bin:] * no_step if k >= least else start_level
        w = w / w.sum(0)
        est = (w * mk).sum(0)
        var[i] = (w * (pk + q * (target - t[k - 1]) + mk * mk)).sum(0) - est * est
        fac = np.exp(est[:n_bin])
        out[i] = fac / (share * fac).sum() * (np.exp(est[n_bin]) if level else 1.0)
    return (out, var) if variance else out


LINE_BINS = (13, 14, 15)                                        # 64 - 73 keV (neubach.eval.source.LINE)
LINE_SIDE = (3, 4, 5, 6, 7, 17, 18, 19, 20)                     # its neighbours (neubach.eval.source.SIDE)


def line_deficit(counts: np.ndarray, pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Observed minus predicted counts of the line bins [observation, 3] with the level of every observation fixed by
    the neighbours of the line, and the counting variance of that difference."""
    counts, pred = np.asarray(counts, float), np.asarray(pred, float)
    line, side = list(LINE_BINS), list(LINE_SIDE)
    level = counts[:, side].sum(1) / pred[:, side].sum(1)
    d = counts[:, line] - pred[:, line] * level[:, None]
    v = np.clip(counts[:, line], 1, None) + (pred[:, line] / pred[:, side].sum(1)[:, None]) ** 2 * counts[:, side].sum(1)[:, None]
    return d, v


def line_state(start: np.ndarray, counts: np.ndarray, pred: np.ndarray, live: np.ndarray, cut: float, targets: np.ndarray,
               delay: float = 5.0, apart: float = 2.0, clip: float = 3.0) -> np.ndarray:
    """What a fit does not carry of the 64 - 73 keV lines after its last observation, in counts per second of live time:
    the term to add to the prediction of the line bins [target, 3]; 0 for targets before ``cut`` (experiment 0051).

    ``start`` [observation, mission seconds], ``counts`` and ``pred`` [observation, bin], ``live`` [observation]: the
    usable seconds of blank-sky observations summed, predicted by one fit that used the observations before ``cut``.
    The lines come from activation inside the detector, so what is missing of them is a number of counts per second
    that does not depend on where the telescope looks: the same in the good time, in the time the products add and
    with the Earth in front (measured before the card: -1.08, -1.10 and -0.95 counts/s from 2023-10 on, while in per
    cent of the prediction the three differ). The term is therefore added in every second of an observation, the
    occulted ones included, and the occultation monitor of the products finds nothing left of it to correct a second
    time (the residual state of 0026 and 0028 was a factor on the seconds above the horizon only).
    The measurement is ``line_deficit`` per campaign in units of the predicted line rate of the training period; the
    filter is the one of ``state_factors`` with the same constants (STATE_STEP, STATE_Q, STATE_S, campaigns, clip,
    delay), per line bin, and a target uses the campaigns that ended at least ``delay`` days before it starts."""
    start, counts, pred, live, targets = (np.asarray(a, float) for a in (start, counts, pred, live, targets))
    out = np.zeros((len(targets), len(LINE_BINS)))
    order = np.argsort(start)
    start, counts, pred, live = start[order], counts[order], pred[order], live[order]
    inside = start < cut
    if inside.sum() < 2 or (~inside).sum() < 1:
        return out
    unit = pred[inside][:, list(LINE_BINS)].sum(0) / live[inside].sum()
    d, v = line_deficit(counts, pred)
    z, v = d / (unit * live[:, None]), v / (unit * live[:, None]) ** 2
    days = start / 86400.0
    _, zi, vi = _campaigns(days[inside], z[inside], v[inside], apart)
    s = np.clip((zi ** 2).mean(0) - vi.mean(0), 1e-7, None)                     # scatter per campaign beyond counting
    t, zf, vf = _campaigns(days[~inside], z[~inside], v[~inside], apart)
    grid = np.array([(a, b, c) for a in STATE_STEP for b in STATE_Q for c in STATE_S])
    step, q, fs = grid[:, 0:1], grid[:, 1:2], grid[:, 2:3]
    r = s[None, :] * fs
    m, p, ll = np.zeros((len(grid), z.shape[1])), np.repeat(step, z.shape[1], 1), np.zeros((len(grid), z.shape[1]))
    after, last = [], cut / 86400.0
    for k in range(len(t)):                                                     # all filters at once
        p = p + q * (t[k] - last)
        last = t[k]
        f = p + vf[k] + r
        e = zf[k] - m
        if clip:
            f = np.where(e * e > clip * clip * f, e * e / (clip * clip), f)
        ll = ll - 0.5 * (np.log(f) + e * e / f)
        gain = p / f
        m, p = m + gain * e, (1 - gain) * p
        after.append((m, ll))
    for i, target in enumerate(targets / 86400.0):
        k = int(np.searchsorted(t, target - delay, side="right")) if target >= cut / 86400.0 else 0
        if k:
            mk, lk = after[k - 1]
            w = np.exp(lk - lk.max(0))
            out[i] = (w / w.sum(0) * mk).sum(0) * unit
    return out


class Saved:
    """A fitted model with the scales of its inputs (``model.pt`` of scripts/m2/fit.py)."""

    def __init__(self, path: Path, device: str | None = None):
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        s = torch.load(path, map_location=self.dev, weights_only=False)
        self.monitors, self.use_states = list(s["monitors"]), len(s["state_mu"]) > 0
        self.csi_coef = None if s.get("csi_coef") is None else np.asarray(s["csi_coef"], float)
        self.csi_threshold = float(s.get("csi_threshold") or 0.0)
        self.geo_mu, self.geo_sd, self.mon_mu, self.state_mu = (np.asarray(s[k], np.float32) for k in ("geo_mu", "geo_sd", "mon_mu", "state_mu"))
        self.model = Model(len(self.geo_mu), len(self.mon_mu), len(self.state_mu), torch.ones(N), width=int(s.get("args", {}).get("width", 128)),
                           const=not s.get("args", {}).get("no_const", False),
                           follow=float(s.get("args", {}).get("const_follow", 0.0)), act_mon=tuple(s.get("act_mon") or ())).to(self.dev)
        self.model.load_state_dict({k: v for k, v in s["state"].items() if k != "act_mon"})
        self.model.eval()

    def rate(self, x: np.ndarray, names: list[str], states: np.ndarray, step: int = 262144, edge: bool = False,
             log_scale: np.ndarray | None = None) -> np.ndarray:
        """Predicted counts per second of live time [row, bin]; NaN where an input or a state is missing.
        ``edge``: seconds below the elevations of the fit (the Earth in or near the field: ``ELV_EDGE``) are predicted
        with the two elevations at that edge, as trees do outside their range, instead of letting the network
        extrapolate; the occultation monitor then calibrates what the Earth in the field changes (experiment 0011).
        ``log_scale``: the CsI scale of every second: that of ``csi_log_scale``, needed when the fit used it, or that of
        ``csi_step_scale`` for a fit that did not (seconds with scale 0 are then predicted exactly as without it)."""
        if self.csi_coef is not None and log_scale is None:
            raise ValueError("this fit divides the CsI rates by the scale of the observation: give log_scale")
        out = np.empty((len(x), N), np.float32)
        T = lambda v: torch.as_tensor(v, dtype=torch.float32, device=self.dev)   # noqa: E731
        with torch.no_grad():
            for a in range(0, len(x), step):
                part = np.asarray(x[a:a + step])
                if edge:
                    part = part.copy()
                    for n in ("elv", "dye_elv"):
                        j = names.index(n)
                        part[:, j] = np.fmax(part[:, j], ELV_EDGE) + 0 * part[:, j]      # a missing elevation stays missing
                g = (geometry(part[:, [names.index(n) for n in GEO]], GEO) - self.geo_mu) / self.geo_sd
                if self.csi_coef is not None:
                    part = csi_scaled(part, names, np.asarray(log_scale[a:a + step], float))
                elif log_scale is not None:                       # a step found at prediction (csi_step_scale): only its rows change
                    ls = np.asarray(log_scale[a:a + step], float)
                    if (ls != 0).any():
                        part = part.copy()
                        part[ls != 0] = csi_scaled(part[ls != 0], names, ls[ls != 0])
                m = monitors(part, names, self.monitors) - self.mon_mu
                st = np.asarray(states[a:a + step], np.float32) / self.state_mu if self.use_states else np.zeros((len(part), 0), np.float32)
                out[a:a + step] = self.model(T(g), T(m), T(st)).cpu().numpy()
        return out
