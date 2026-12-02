"""How the accuracy depends on the training data: its length, its distance in time, its density.

    NEUBACH_CROSS=3 python scripts/cross_year/data_amount.py     -> <root>/data_amount.json and the log

Three targets, one model each (count-rate trees, inputs of neubach.models.spectrum):
26-100 keV, 100-258 keV and the three bins of the I-125 K line (64-73 keV), summed over
the science detectors. Per test observation (300 s of good time or more) the bias and the
scatter beyond counting noise.

A  forward to the third year, trained on the last 3, 6, 12 or 24 months before it
B  trained on the first year only, tested on the following half years (distance 0-2 years)
C  blocks of five observations held out over the three years (official_split.py, all years),
   trained on all, half or a quarter of the other blocks: what a model that is retrained
   as blank-sky data come in would reach, and how dense those data have to be
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from run import N_VALID, ROOT, YEAR2, YEAR3  # noqa: E402

from neubach.data import dataset as D  # noqa: E402
from neubach.eval.systematics import intrinsic_dispersion  # noqa: E402
from neubach.models import baseline as B  # noqa: E402
from neubach.models import spectrum as SP  # noqa: E402

log = lambda s="": print(s, flush=True)  # noqa: E731
kev = D.pi_to_kev(D.SPEC_EDGES)
MONTH = 30.44 * 86400
TARGETS = {"26-100 keV": np.flatnonzero(kev[1:] <= 102.5), "100-258 keV": np.flatnonzero(kev[:-1] >= 102.5),
           "64-73 keV": np.flatnonzero((kev[:-1] >= 63.5) & (kev[1:] <= 73.5))}
THREADS = {"num_threads": 12}


def per_observation(df, pred, rows, target):
    g = pd.DataFrame({"obsid": df.obsid[rows], "o": df[target][rows], "p": pred[rows], "live": df.live[rows], "time": df.time[rows]})
    s = g.groupby("obsid").agg(o=("o", "sum"), p=("p", "sum"), live=("live", "sum"), start=("time", "min"))
    return s[s.live >= 300].sort_values("start")


def stats(s):
    if len(s) < 4:
        return None
    r = intrinsic_dispersion((s.o - s.p) / s.p, np.sqrt(np.maximum(s.p, 1.0)) / s.p)
    return {"n": int(len(s)), "bias": 100 * r.bias, "sys": 100 * r.sigma_sys, "lo": 100 * r.sigma_sys_lo, "hi": 100 * r.sigma_sys_hi,
            "train_ks": None}


def main():
    df = pd.read_parquet(ROOT / "table.parquet")
    feats = SP.features(df)
    for name, bins in TARGETS.items():
        df[name] = df[[f"s_{i:02d}" for i in bins]].sum(axis=1)
    start = df.groupby("obsid")["time"].min().sort_values()
    obs_start = df.obsid.map(start).to_numpy()
    good = df.mask_good.to_numpy()
    out = {"A": {}, "B": {}, "C": {}}

    def fit(split, target):
        return B.fit_band(df, split, None, feats, target=target, params=THREADS)[1]

    def label(train_obs, valid_obs, test_obs):
        lab = {o: "train" for o in train_obs} | {o: "valid" for o in valid_obs} | {o: "test" for o in test_obs}
        return df.obsid.map(lab).fillna("unused")

    def train_ks(split):
        return float(df.live[(split == "train").to_numpy() & good].sum() / 1e3)

    log("A  forward to the third year, by the length of the training period")
    before = start.index[start < YEAR3].to_numpy()
    test3 = start.index[start >= YEAR3].to_numpy()
    for months in (3, 6, 12, 24):
        first = start.index[(start >= YEAR3 - months * MONTH) & (start < YEAR3)].to_numpy()
        split = label(first[:-N_VALID], first[-N_VALID:], test3)
        out["A"][months] = {}
        for target in TARGETS:
            s = per_observation(df, fit(split, target), good & (split == "test").to_numpy(), target)
            out["A"][months][target] = stats(s) | {"train_ks": train_ks(split), "train_obs": int(len(first) - N_VALID)}
            r = out["A"][months][target]
            log(f"  {months:2d} months ({r['train_obs']} observations, {r['train_ks']:.0f} ks), {target:>11}: bias {r['bias']:+.2f}%, scatter {r['sys']:.2f}% ({r['lo']:.2f}-{r['hi']:.2f}), {r['n']} observations")

    log("\nB  trained on the first year, tested on the following half years")
    year1 = start.index[start < YEAR2].to_numpy()
    later = start.index[start >= YEAR2].to_numpy()
    split = label(year1[:-N_VALID], year1[-N_VALID:], later)
    half = 182.6 * 86400
    for target in TARGETS:
        pred = fit(split, target)
        out["B"][target] = {}
        for k in range(4):
            rows = good & (split == "test").to_numpy() & (obs_start >= YEAR2 + k * half) & (obs_start < YEAR2 + (k + 1) * half)
            r = stats(per_observation(df, pred, rows, target))
            if r is None:
                continue
            out["B"][target][k] = r
            log(f"  {6 * k:2d}-{6 * k + 6:2d} months after the training, {target:>11}: bias {r['bias']:+.2f}%, scatter {r['sys']:.2f}% ({r['lo']:.2f}-{r['hi']:.2f}), {r['n']} observations")

    log("\nC  blocks held out over the three years, by the share of the other blocks used for training")
    block = pd.Series(np.arange(len(start)) // 5, index=start.index)
    test = block.index[block % 3 == 1].to_numpy()
    valid = block.index[block % 9 == 5].to_numpy()
    rest = block[(block % 3 != 1) & (block % 9 != 5)]
    order = np.random.default_rng(3).permutation(rest.unique())
    for share in (1.0, 0.5, 0.25):
        use = set(order[: max(1, int(round(share * len(order))))])
        split = label(rest.index[rest.isin(use)].to_numpy(), valid, test)
        out["C"][share] = {}
        for target in TARGETS:
            pred = fit(split, target)
            rows = good & (split == "test").to_numpy()
            r = stats(per_observation(df, pred, rows, target)) | {"train_ks": train_ks(split)}
            out["C"][share][target] = r
            log(f"  {100 * share:3.0f}% ({r['train_ks']:.0f} ks), {target:>11}: bias {r['bias']:+.2f}%, scatter {r['sys']:.2f}% ({r['lo']:.2f}-{r['hi']:.2f}), {r['n']} observations")
            for y, (a, b) in enumerate(((0, YEAR2), (YEAR2, YEAR3), (YEAR3, np.inf)), 1):
                ry = stats(per_observation(df, pred, rows & (obs_start >= a) & (obs_start < b), target))
                if ry:
                    out["C"][share][target][f"year{y}"] = ry
                    log(f"        year {y}: bias {ry['bias']:+.2f}%, scatter {ry['sys']:.2f}% ({ry['lo']:.2f}-{ry['hi']:.2f}), {ry['n']} observations")
    json.dump(out, open(ROOT / "data_amount.json", "w"), indent=1)


if __name__ == "__main__":
    main()
