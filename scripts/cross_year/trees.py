"""Tree stage of the cross-year test: the slow level given in different ways, trees on top.

    python scripts/cross_year/trees.py <split> <variants> [bins|all]

The expected rate of the blind detector is always its reference (place in the orbit
and particle monitors, fitted on the training observations) plus a level per
observation and bin; the variants differ in where the level comes from:

  cur    excess of the blind detector per bin, 10 d window (the current model)
  amp    two amplitudes of the blind detector (broadband, I-125 lines), 10 d, response per bin fitted
  phys   no count of the blind detector: I-125 state and dose in the SAA, response per bin fitted
  both   amp and phys together
  none   no level
  live   trees on the count rate itself (no reference, no level)
  amp1   count rate times one amplitude per observation: broadband excess of the blind detector, 10 d
Suffixes: "+nb" leaves the short-term rates of the blind detector out of the tree inputs;
"+add" takes the I-125 lines as an additive component of known size, the saturation curve of
59.4 d times an amplitude per bin fitted on the training observations; "+f125" gives that
curve to the trees as an input instead (for trees the same as giving them the date, since
the curve only rises); "+addw" is "+add" with the curve weighted by the dose in the SAA; "+addt" is "+add" with the
amplitudes tied to the shape of the two lines (two numbers instead of one per bin); "+fg" gives them the dose in the SAA as an input;
"+as" adds the activation states with time constants up to 22.5 h (the model has none by default).
Needs D:/NeuBacH/y12/physics_obs.npz (physics.py) and <split>_ref.npy (run.py).
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import erf

sys.path.insert(0, str(Path(__file__).parent))
from run import ROOT, make_split  # noqa: E402

from neubach.data import dataset as D  # noqa: E402
from neubach.eval.systematics import background_systematics, intrinsic_dispersion  # noqa: E402
from neubach.models import baseline as B  # noqa: E402
from neubach.models import slow as S  # noqa: E402
from neubach.models import spectrum as SP  # noqa: E402

np.set_printoptions(linewidth=250, suppress=True, precision=2)
log = lambda s: print(s, flush=True)  # noqa: E731
mode, configs = sys.argv[1], sys.argv[2].split(",")
arg = sys.argv[3] if len(sys.argv) > 3 else ""
bins = list(range(D.N_SPEC)) if arg == "all" else [int(b) for b in arg.split(",")] if arg else [1, 4, 5, 8, 13, 14, 15, 18, 22, 25, 34]
SC = [f"s_{i:02d}" for i in range(D.N_SPEC)]

df = pd.read_parquet(ROOT / "table.parquet")
split = make_split(df, mode)
kev = D.pi_to_kev(D.SPEC_EDGES)
live, live_b = df.live.to_numpy(float), df.live_blind.to_numpy(float)
obsid = df.obsid.to_numpy()
rich = np.load(ROOT / f"{mode}_ref.npy").astype(float)
ph = np.load(ROOT / "physics_obs.npz", allow_pickle=True)

# ---- per observation ---------------------------------------------------------------
wide = (df.mask_wide & df.blind_on).to_numpy()
ids, tm, Xb, Cb, Eb = S.observation_sums(df, df[S.BLIND_BINS].to_numpy(), rich, live_b, wide)
_, _, Xs, Cs, Fs = S.observation_sums(df, df[SC].to_numpy(), rich, live, wide)      # Fs: blind reference over the science exposure
assert (ids == ph["ids"]).all()
part = pd.Series(split.to_numpy(), index=obsid).groupby(level=0).first().loc[ids].to_numpy()
tr = part == "train"
NO, NB = len(ids), D.N_SPEC
eb = (Cb - Eb) / Xb[:, None]
base_b = Eb[tr].sum(0) / Xb[tr].sum()


def template(mu):
    s = 0.585 * np.sqrt(mu)
    return np.diff(0.5 * (1 + erf((kev - mu) / (s * np.sqrt(2)))))


tK, tL = template(67.3), template(39.9)
free = (tK + tL) < 0.02
line_t = (tK + tL) / (tK + tL).sum()
wk = 1 / np.maximum(Cb / Xb[:, None] ** 2, 1e-12)
cb = (eb[tr] * Xb[tr][:, None]).sum(0) / Xb[tr].sum()
d_own = (wk * (eb - cb) * base_b)[:, free].sum(1) / (wk * base_b ** 2)[:, free].sum(1)
res = eb - cb - np.outer(d_own, base_b)
l_own = (wk * res * line_t)[:, ~free].sum(1) / (wk * line_t ** 2)[:, ~free].sum(1)


def smooth(v, sigma=10.0):
    return S.slow_level(tm, Xb, (v * Xb)[:, None], np.zeros((NO, 1)), sigma_days=sigma)[0][:, 0]


d10, l10 = smooth(d_own), smooth(l_own)
center = lambda v: v - np.average(v[tr], weights=Xs[tr])  # noqa: E731
a125, gc = center(ph["a125"]), center(ph["g30"])


def fitted_level(regs_bin, regs_shape=()):
    """Level [obs, bin] in units of the blind detector: amplitudes acting on the base spectrum
    (regs_bin) or on a given shape (regs_shape), each with a response per bin fitted on the
    training observations to the counts of the science detectors."""
    lev = np.zeros((NO, NB))
    for k in range(NB):
        cols = [Fs[:, k] / Xs] + [v * base_b[k] for v in regs_bin] + [v[:, k] for v in regs_shape]
        A = np.stack(cols, axis=1)
        w = Xs[tr] / np.sqrt(np.maximum(Cs[tr, k], 25.0))
        co, *_ = np.linalg.lstsq(A[tr] * w[:, None], (Cs[tr, k] / Xs[tr]) * w, rcond=None)
        lev[:, k] = A[:, 1:] @ (co[1:] / co[0])
    return lev


LEVELS = {
    "cur": lambda: S.slow_level(tm, Xb, Cb, Eb, sigma_days=10.0)[0],
    "amp": lambda: fitted_level([d10], [np.outer(l10, line_t)]),
    "phys": lambda: fitted_level([a125, gc]),
    "both": lambda: fitted_level([d10, a125, gc], [np.outer(l10, line_t)]),
    "none": lambda: np.zeros((NO, NB)),
}
row_obs = np.searchsorted(ids, obsid)
SHORT_ACT = [f"act_{k:02d}" for k in range(7)]

# I-125: rate per live second at saturation in every bin of its lines, from the excess of the
# science detectors over their orbit-only reference (physics.py), fitted on the training observations
es = (ph["Cs"] - ph["Es"]) / ph["Xs"][:, None]
weighted = any("addw" in c for c in configs)
curve = ph["a125"] if weighted else ph["a125_plain"]
A = np.stack([np.ones(NO), curve, gc], axis=1)
sat = np.zeros(NB)
for k in np.flatnonzero(~free):
    w = ph["Xs"][tr] / np.sqrt(np.maximum(ph["Cs"][tr, k], 25.0))
    sat[k] = max(np.linalg.lstsq(A[tr] * w[:, None], es[tr, k] * w, rcond=None)[0][1], 0.0)
if any("addt" in c for c in configs):
    # two amplitudes: K line (67.3 keV) and L line with escape (39.9 keV), shapes from the resolution
    G = np.stack([np.ones(tr.sum()), gc[tr]], axis=1)
    num, den = np.zeros(2), np.zeros((2, 2))
    for k in np.flatnonzero(~free):
        w = ph["Xs"][tr] / np.sqrt(np.maximum(ph["Cs"][tr, k], 25.0))
        proj = lambda v: (v - G @ np.linalg.lstsq(G * w[:, None], v * w, rcond=None)[0]) * w  # noqa: E731
        y, x = proj(es[tr, k]), proj(curve[tr])
        t = np.array([tK[k], tL[k]])
        num += t * (x @ y)
        den += np.outer(t, t) * (x @ x)
    aK, aL = np.linalg.solve(den, num)
    sat = np.where(~free, np.maximum(aK * tK + aL * tL, 0.0), 0.0)
    log(f"line amplitudes at saturation: K {aK:.1f}, L {aL:.1f} counts/s")
base_s = ph["Es"][tr].sum(0) / ph["Xs"][tr].sum()
log(f"I-125 ({'dose-weighted' if weighted else 'plain'} curve) at saturation, % of the rate of the bin: "
    + " ".join(f"{kev[k]:.0f}:{100 * sat[k] / base_s[k]:.0f}" for k in np.flatnonzero(~free)))
df["f_a125"], df["f_g30"] = curve[row_obs], ph["g30"][row_obs]
F0 = SP.features(df)

good = df.mask_good.to_numpy()
sel = {}
for p in ("valid", "test"):
    rows = good & (split == p).to_numpy()
    g = df[rows].groupby("obsid", sort=False)
    info = pd.DataFrame({"exposure": g.live.sum(), "start": g.time.min()})
    sel[p] = (rows, info[info.exposure >= 300].sort_values("start").index)
lowb = [b for b in bins if kev[b + 1] <= 102.5]


def report(name, pred):
    for p, (rows, oid) in sel.items():
        bias, sys_ = [], []
        to = tp = 0
        order = np.argsort(df.time.to_numpy()[rows])
        lv = live[rows][order]
        for b in bins:
            y, q = df[f"s_{b:02d}"].to_numpy(float)[rows], pred[b][rows]
            o = pd.Series(y).groupby(obsid[rows]).sum().loc[oid].to_numpy()
            e = pd.Series(q).groupby(obsid[rows]).sum().loc[oid].to_numpy()
            r = intrinsic_dispersion((o - e) / e, np.sqrt(np.maximum(e, 1)) / e)
            bias.append(100 * r.bias)
            sys_.append(100 * r.sigma_sys)
            if b in lowb:
                to, tp = to + y, tp + q
        bias, sys_ = np.array(bias), np.array(sys_)
        o = pd.Series(to).groupby(obsid[rows]).sum().loc[oid]
        e = pd.Series(tp).groupby(obsid[rows]).sum().loc[oid]
        r = intrinsic_dispersion(((o - e) / e).to_numpy(), (np.sqrt(e) / e).to_numpy())
        m1 = background_systematics(to[order], tp[order], lv, 1000)
        m4 = background_systematics(to[order], tp[order], lv, 4000)
        log(f"{name:9s} {p:5s} n={len(oid):3d} | per bin: bias rms {np.sqrt((bias ** 2).mean()):.2f} range {bias.min():+.1f}..{bias.max():+.1f}, "
            f"sys/obs med {np.median(sys_):.2f} | <100 keV sum: bias {100 * r.bias:+.2f} sys/obs {100 * r.sigma_sys:.2f} "
            f"sys/1ks {100 * m1.sigma_sys:.2f} sys/4ks {100 * m4.sigma_sys:.2f}")
        if p == "test":
            resid = ((o - e) / e).to_numpy()
            q4 = np.array_split(np.arange(len(resid)), 4)
            log(f"      bias per bin {bias.round(1)}   by quarter of the test period: " + " ".join(f"{100 * resid[i].mean():+.2f}" for i in q4))
            log(f"      sys per bin  {sys_.round(1)}")


log(f"{mode}: bins {[f'{kev[b]:.0f}-{kev[b + 1]:.0f}' for b in bins]}")
for cfg in configs:
    t0 = time.time()
    base, flags = cfg.split("+")[0], cfg.split("+")[1:]
    level = LEVELS[base]() if base in LEVELS else None
    feats = [f for f in F0 if not f.startswith("blind_")] if "nb" in flags else list(F0)
    if "as" in flags:   # activation states up to 22.5 h; the longer ones follow the density of observations
        feats += SHORT_ACT
    feats += (["f_a125"] if "f125" in flags else []) + (["f_g30"] if "fg" in flags else [])
    pred = {}
    for b in bins:
        if base == "live":
            expected = None
        elif base == "amp1":
            expected = live * np.maximum(1 + d10[row_obs], 0.5)
        else:
            expected = live * np.maximum(rich[:, b] + level[row_obs, b], 0.05 * rich[:, b])
        additive = live * sat[b] * curve[row_obs] if ({"add", "addw", "addt"} & set(flags)) and sat[b] > 0 else None
        pred[b] = B.fit_band(df, split, None, feats, target=f"s_{b:02d}", expected=expected, additive=additive)[1]
    report(cfg, pred)
    log(f"      ({time.time() - t0:.0f} s)")
    if arg == "all":
        test = (split == "test").to_numpy()
        keep = df.loc[test, ["time", "obsid", "live", "mask_good", "mask_wide"]].copy()
        for b in bins:
            keep[f"s_{b:02d}"] = df.loc[test, f"s_{b:02d}"].to_numpy()
            keep[f"p_{b:02d}"] = pred[b][test]
        d = ROOT / f"{mode}_{cfg.replace('+', '_')}"
        d.mkdir(parents=True, exist_ok=True)
        keep.to_parquet(d / "test_predictions.parquet", index=False)
