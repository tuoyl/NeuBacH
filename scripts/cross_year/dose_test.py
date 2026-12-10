"""Does the dose history without gaps explain the level error of an observation?

    python scripts/cross_year/dose_test.py corr     residuals of the current model against the activation states
    python scripts/cross_year/dose_test.py fit      band models with the states among the inputs

States (dose_history.py): actm_## from the dose map alone (the same for every attitude),
actf_## with the recorded monitor where there is one; time constants 5 min to 100 d.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
from run import ROOT, make_split  # noqa: E402

from neubach.data import dataset as D  # noqa: E402
from neubach.eval.systematics import background_systematics, intrinsic_dispersion  # noqa: E402
from neubach.models import baseline as B  # noqa: E402
from neubach.models import spectrum as SP  # noqa: E402

HIST = Path("D:/NeuBacH/y123/dose_history.parquet")
TAUS_H = np.geomspace(300.0, 100 * 86400.0, 12) / 3600
ACTM, ACTF = [f"actm_{k:02d}" for k in range(12)], [f"actf_{k:02d}" for k in range(12)]


def log(s=""):
    print(s, flush=True)


def load():
    df = pd.read_parquet(ROOT / "table.parquet")
    h = pd.read_parquet(HIST).set_index("time").loc[df.time.to_numpy()]
    for c in ACTM + ACTF:
        df[c] = h[c].to_numpy()
    return df, make_split(df, "cross")


def pair_coherence(start, r):
    t = np.asarray(start, float) / 86400
    i, j = np.triu_indices(len(r), 1)
    gap = np.abs(t[i] - t[j])
    prod = (r[i] - r.mean()) * (r[j] - r.mean()) / r.var()
    return prod[gap < 0.5].mean(), prod[(gap >= 0.5) & (gap < 2)].mean()


def corr():
    df, split = load()
    pred = pd.read_parquet(ROOT / "cross_live" / "test_predictions.parquet")
    info, obs, prd = SP.observation_counts(pred)
    kev = D.pi_to_kev(D.SPEC_EDGES)
    low = kev[1:] <= 102.5
    rows = (df.mask_good & (split == "test")).to_numpy()
    means = df.loc[rows, ACTM + ACTF].groupby(df.obsid[rows]).mean().loc[info.index]
    log(f"{ROOT.name}: residual of {len(info)} test observations (current model, 39 bins) against the activation states over the good time, rank correlation (chance probability)")
    for name, m in (("26-100 keV", low), ("100-250 keV", ~low)):
        r = (obs[:, m].sum(1) - prd[:, m].sum(1)) / prd[:, m].sum(1)
        log(f"  {name}")
        for label, cols in (("map only", ACTM), ("with the recorded monitor", ACTF)):
            log(f"    {label:26s} " + "  ".join(f"{TAUS_H[k]:.3g}h {stats.spearmanr(means[c], r)[0]:+.2f}" + ("*" if stats.spearmanr(means[c], r)[1] < 0.01 else "")
                                                for k, c in enumerate(cols)))
        X = np.column_stack([np.ones(len(r))] + [stats.zscore(means[c].to_numpy()) for c in ACTM[4:9]])
        loo = np.array([X[i] @ np.linalg.lstsq(np.delete(X, i, 0), np.delete(r, i), rcond=None)[0] for i in range(len(r))])
        stat = 1 / np.sqrt(prd[:, m].sum(1))
        log(f"    intrinsic scatter {100 * intrinsic_dispersion(r, stat).sigma_sys:.2f}%; after a linear fit to the map states of 3.5 h to 6 d, leave-one-out: "
            f"{100 * intrinsic_dispersion(r - loo, stat).sigma_sys:.2f}%")
    log("  (* chance probability below 1%)")


def fit():
    df, split = load()
    kev = D.pi_to_kev(D.SPEC_EDGES)
    base = SP.features(df)
    sets = {"current inputs": base, "+ states from the map": base + ACTM, "+ states with the recorded monitor": base + ACTF,
            "+ map states of 3.5 h and longer": base + ACTM[4:], "+ map states up to 6 d": base + ACTM[:9]}
    only = sys.argv[2].split(",") if len(sys.argv) > 2 else None
    good = df.mask_good.to_numpy()
    oid = df.obsid.to_numpy()
    live = df.live.to_numpy(float)
    out = {}
    for p in ("valid", "test"):
        rows = good & (split == p).to_numpy()
        g = pd.DataFrame({"live": live[rows], "t": df.time.to_numpy()[rows]}).groupby(oid[rows]).agg(live=("live", "sum"), t=("t", "min"))
        out[p] = (rows, g.index[g.live >= 300], g.t[g.live >= 300])
    for band, m in (("26-100 keV", kev[1:] <= 102.5), ("100-250 keV", kev[:-1] >= 102.5)):
        df["t_band"] = df[[f"s_{i:02d}" for i in np.flatnonzero(m)]].sum(axis=1)
        y = df.t_band.to_numpy(float)
        log(f"\n{ROOT.name}, {band}")
        for k, (name, feats) in enumerate(sets.items()):
            if only and str(k) not in only:
                continue
            booster, pred = B.fit_band(df, split, None, feats, target="t_band")
            line = f"   {name:36s} trees {booster.best_iteration:4d} |"
            for p, (rows, keep, start) in out.items():
                o = pd.Series(y[rows]).groupby(oid[rows]).sum().loc[keep].to_numpy()
                q = pd.Series(pred[rows]).groupby(oid[rows]).sum().loc[keep].to_numpy()
                r = intrinsic_dispersion((o - q) / q, 1 / np.sqrt(q))
                order = np.argsort(df.time.to_numpy()[rows])
                k1 = background_systematics(y[rows][order], pred[rows][order], live[rows][order], 1000)
                c1, c2 = pair_coherence(start.loc[keep], (o - q) / q)
                line += f" {p}: bias {100 * r.bias:+.2f}% sys/obs {100 * r.sigma_sys:.2f}% 1 ks {100 * k1.sigma_sys:.2f}% same-day {c1:+.2f} |"
            log(line)
            new = [c for c in feats if c.startswith("act")]
            if new:
                gain = pd.Series(booster.feature_importance("gain"), index=feats)
                top = gain[new].sort_values(ascending=False).head(4)
                log(f"      share of the gain of the trees in the states: {100 * gain[new].sum() / gain.sum():.1f}%; largest: "
                    + ", ".join(f"{TAUS_H[int(c[-2:])]:.3g} h {100 * v / gain.sum():.1f}%" for c, v in top.items()))


if __name__ == "__main__":
    {"corr": corr, "fit": fit}[sys.argv[1]]()
