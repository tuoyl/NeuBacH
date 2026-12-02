"""Calibration of the line monitor on blank sky, and what it gains there.

    python -I scripts/cross_year/line_fit.py <root (D:/NeuBacH/y123)> <models directory (writes line.json)>

On the blank-sky observations the 39-bin models have not seen (held-out blocks and forward year), usable
time, tied in level (neubach.products.tie): per observation the residual of every bin against the state of
I-125 (the dose model of dose_grid.npz folded with 85.7 days, relative to its mean over the good time of
the training period) and the line contrast of the blind detector (neubach.products.line).

Reported with everything that is applied to an observation fitted on the other half of the observations:
the error of bands per observation beyond counting noise and chi2 against the error model of tied
spectra, for the tie alone, with the state, with the contrast, and with both; and the same for the forward
year with the state fitted inside the training period only. line.json holds the calibration from all
observations and the table of the state, one value a day since launch.
"""

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from neubach.data import dataset as D
from neubach.eval.systematics import intrinsic_dispersion
from neubach.models import nuisance as N
from neubach.products import exposure as X
from neubach.products import line as L
from neubach.products import tie as T

warnings.simplefilter("ignore")
log = lambda s="": print(s, flush=True)  # noqa: E731
NB = D.N_SPEC
BANDS = {"26-100": slice(0, 21), "35-50": slice(3, 8), "50-73": slice(8, 16), "64-73": slice(13, 16), "73-102": slice(16, 21), "102-154": slice(21, 30)}
MIN_S = 1000
DAY = 86400.0


def sc(x, e):
    return 100 * intrinsic_dispersion(np.asarray(x), np.asarray(e)).sigma_sys


def load(root: Path) -> pd.DataFrame:
    sb = [f"sb_{i:02d}" for i in range(NB)]
    tab = pd.read_parquet(root / "table.parquet", columns=["time", "obsid", "cor", "t_saa", "tn_saa", "veto", "blind_on"] + sb)
    parts = [pd.read_parquet(root / f / "test_predictions.parquet") for f in ("holdout_live", "cross_live")]
    p = pd.concat(parts).drop_duplicates(["time", "obsid"]).merge(tab, on=["time", "obsid"], how="left").sort_values("time")
    return p[X.usable(p)].reset_index(drop=True)


def state_table(root: Path, train_until: float) -> dict:
    """The state of I-125 once a day since launch, relative to its mean over the good time of the training period, minus one."""
    g = np.load(root / "dose_grid.npz")
    t0, step = float(g["t0"]), float(g["step"])
    s = L.state_series(g["model"], step)
    grid = t0 + step * np.arange(len(s))
    t = pd.read_parquet(root / "table.parquet", columns=["time", "mask_good"])
    ref = np.interp(t.time[(t.time <= train_until) & t.mask_good].to_numpy(float), grid, s).mean()
    days = np.arange(t0, grid[-1] + DAY, DAY)                  # the last value is held to the end of its day
    return {"t0": t0, "step": DAY, "values": (np.interp(days, grid, s) / ref - 1).tolist(), "mean_life_days": L.MEAN_LIFE / DAY, "reference": float(ref)}


def main():
    root, models = Path(sys.argv[1]), Path(sys.argv[2])
    until = json.load(open(models / "features.json"))["train_until"]
    slopes = T.load(models / "tie.json")
    table = state_table(root, until)
    p = load(root)
    cols = lambda k: [f"{k}_{i:02d}" for i in range(NB)]  # noqa: E731
    rows = []
    for obsid, d in p.groupby("obsid", sort=False):
        t = d.time.to_numpy(float)
        tied = T.apply(t, d[cols("s")].to_numpy(float), d[cols("p")].to_numpy(float), slopes)[0]
        on = d.blind_on.to_numpy()
        if len(d) < MIN_S or on.sum() < MIN_S:
            continue
        rows.append((d[cols("s")].to_numpy(float).sum(0), tied.sum(0), d[cols("sb")].to_numpy(float)[on].sum(0), tied[on].sum(0), d.live.sum(), t.mean()))
    s, b, blind, b_on, expo, when = (np.array([r[k] for r in rows]) for k in range(6))
    a = np.array([L.state_at(w, {"state": table}) for w in when])
    fwd = when > until
    n = len(s)
    half = np.arange(n) % 2
    log(f"{n} observations ({fwd.sum()} after the training period), {expo.sum() / 1e3:.0f} ks; state of I-125: {a[~fwd].min():+.3f} to {a[~fwd].max():+.3f} inside, "
        f"{a[fwd].min():+.3f} to {a[fwd].max():+.3f} after")

    def corrected(use_state: bool, use_blind: bool, split) -> np.ndarray:
        out = b.copy()
        for tr, te in split:
            cal = L.fit(s[tr], b[tr], blind[tr], a[tr] if use_state else None, b_on[tr])
            for j in np.flatnonzero(te):
                f = L.correction(blind[j] if use_blind else None, b_on[j], cal, a[j] if use_state else None)[0]
                out[j] = b[j] * f
        return out

    halves = [(half != h, half == h) for h in (0, 1)]
    forward = [(~fwd, fwd)]
    model = N.load(models / "error_model_tied.npz")
    result = {}
    for title, split, sel in (("fitted on the other half, all observations", halves, np.ones(n, bool)), ("fitted inside the training period, forward year", forward, fwd)):
        log(f"\n{title}: error per observation beyond counting noise, per cent (mean residual in brackets); chi2 of 39 bins against the error model of tied spectra")
        result[title] = {}
        for name, us, ub in (("tie alone", False, False), ("+ state", True, False), ("+ contrast", False, True), ("+ state + contrast", True, True)):
            c = corrected(us, ub, split)[sel]
            so = s[sel]
            row = {k: [sc(so[:, w].sum(1) / c[:, w].sum(1) - 1, np.sqrt(so[:, w].sum(1)) / c[:, w].sum(1)), 100 * float(so[:, w].sum() / c[:, w].sum() - 1)] for k, w in BANDS.items()}
            chi = np.array([N.chi2(si, ci, model) for si, ci in zip(so, c)])
            per_bin = [sc(so[:, i] / c[:, i] - 1, np.sqrt(so[:, i]) / c[:, i]) for i in range(8, 18)]
            result[title][name] = {k: v[0] for k, v in row.items()} | {"chi2": float(chi.mean())}
            log(f"  {name:>20}: " + ";  ".join(f"{k} {v[0]:.2f} ({v[1]:+.2f})" for k, v in row.items()) + f";  chi2 {chi.mean():.1f}")
            log("                        bins of 50-84 keV: " + " ".join(f"{v:.2f}" for v in per_bin))

    cal = L.fit(s, b, blind, a, b_on)
    m, em = L.contrast(blind, cal["ratio"] * b_on)
    log()
    log(f"calibration from all observations: per unit state, amplitude of the line shape in the science residual {cal['kappa']:.3f}, contrast of the blind detector "
        f"{cal['kappa_blind']:.3f}; around that the contrast varies by {100 * np.sqrt(cal['variance']):.2f}%, counting error of one observation {100 * np.median(em):.2f}% "
        f"(weight {np.median(cal['variance'] / (cal['variance'] + em ** 2)):.2f}); contrast inside the training period {100 * m[~fwd].mean():+.2f}%, after {100 * m[fwd].mean():+.2f}%")
    L.save(models / "line.json", cal | {"state": table}, fitted_on=f"{n} blank-sky observations not seen in training, usable time, tied in level", spectrum_error=result)
    log(f"written {models / 'line.json'}")


if __name__ == "__main__":
    main()
