"""Check before a card: if the monitor of a ratio model also carried the spectrum of the blind detector of the
observation (the share of every bin in its band), what would the trees of 0008 give after the cut?
Emulated on the predictions of 0008: p_i * share_i(observation) / share_i(before the cut). Blank sky, good time.
Also: how many counts the blind detector has per bin in an observation (the noise of such a share).

    python -I scripts/physics_study/forward_shape_share.py <out.npz>
"""
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from neubach.data import dataset as D
from neubach.products import background as PB

CUT, QUARTER = 347155200.0, 7889400.0
N = D.N_SPEC
S = [f"s_{i:02d}" for i in range(N)]
SB = [f"sb_{i:02d}" for i in range(N)]
P = [f"p_{i:02d}" for i in range(N)]
BAND = [c.replace("_s256", "") for c in PB.monitor_columns()]
BANDS = sorted(set(BAND))
kev = D.pi_to_kev(D.SPEC_EDGES)
centre = 0.5 * (kev[:-1] + kev[1:])


def per_observation(path, cols, keep):
    f = pq.ParquetFile(path)
    parts = []
    for g in range(f.metadata.num_row_groups):
        t = f.read_row_group(g, columns=["time", "obsid"] + keep + cols).to_pandas()
        k = np.ones(len(t), bool)
        for c in keep:
            k &= t[c].to_numpy(bool)
        t = t[k & np.all(np.isfinite(t[cols].to_numpy(float)), axis=1)]
        t["obsid"] = t.obsid.astype(str)
        a = t.groupby("obsid", sort=False)[cols].sum()
        a["start"] = t.groupby("obsid", sort=False).time.min()
        parts.append(a)
    a = pd.concat(parts)
    start = a.groupby(level=0).start.min()
    a = a.drop(columns="start").groupby(level=0).sum()
    a["start"] = start
    return a


good = per_observation("D:/NeuBacH/y17_25/table.parquet", ["live", "live_blind"] + SB + BANDS, ["mask_good", "blind_on"])
wide = per_observation("D:/NeuBacH/y17_25/table.parquet", ["live_blind"] + SB + BANDS, ["mask_wide", "blind_on"])
trees = per_observation("D:/NeuBacH/y17_22m/forward/test_predictions.parquet", S + P, ["mask_good", "all_on"])
ref = per_observation("D:/NeuBacH/y17_22r/forward/test_predictions.parquet", S + P, ["mask_good", "all_on"])


def share(t):
    return np.column_stack([t[SB[i]].to_numpy(float) / t[BAND[i]].to_numpy(float) for i in range(N)])


before = (wide.start < CUT).to_numpy()
mean = np.array([wide[SB[i]].to_numpy(float)[before].sum() / wide[BAND[i]].to_numpy(float)[before].sum() for i in range(N)])
print("counts of the blind detector per bin in one observation (usable time): quantiles 5%, 50% of the smallest bin below 100 keV:",
      np.percentile(wide[[SB[i] for i in range(N) if centre[i] < 100]].to_numpy(float).min(1), [5, 50]).round(0),
      "; of the median bin:", np.percentile(np.median(wide[SB].to_numpy(float), axis=1), [5, 50]).round(0))
print("scatter of the share between observations before the cut, per bin (%), and its counting noise (median, %):")
sh = share(wide)
noise = 1 / np.sqrt(np.clip(wide[SB].to_numpy(float), 1, None))
print("   scatter:", " ".join("%.1f" % (100 * np.std(np.log(sh[before, i]))) for i in range(N)))
print("   noise:  ", " ".join("%.1f" % (100 * np.median(noise[before, i])) for i in range(N)))
print("share after the cut relative to before, 2024 Q4 on (%):",
      " ".join("%+.0f" % (100 * (np.array([wide[SB[i]].to_numpy(float)[wide.start >= CUT + 7 * QUARTER].sum() / wide[BAND[i]].to_numpy(float)[wide.start >= CUT + 7 * QUARTER].sum() for i in range(N)])[i] / mean[i] - 1)) for i in range(N)))

out = {}
for source, tab in (("usable time", wide), ("good time", good)):
    corr = pd.DataFrame(share(tab) / mean, index=tab.index).reindex(trees.index).to_numpy(float)
    for label, lo in (("far", 3), ("last", 7)):
        rows = (trees.start >= CUT + lo * QUARTER).to_numpy() & np.isfinite(corr).all(1) & (trees[S].to_numpy(float).sum(1) > 0)
        c, p = trees[S].to_numpy(float)[rows], trees[P].to_numpy(float)[rows]
        r0, r1 = ref[S].to_numpy(float)[rows], ref[P].to_numpy(float)[rows]
        for name, cc, model in (("reference", r0, r1), ("0008", c, p), ("0008 x share of the observation", c, p * corr[rows])):
            # the level of each observation taken out (one free factor), as the product corrects the level
            f = cc.sum(1) / model.sum(1)
            res = cc.sum(0) / model.sum(0) - 1
            chi = ((cc - model) ** 2 / np.clip(model, 1, None)).sum(1)
            chi_f = ((cc - model * f[:, None]) ** 2 / np.clip(model * f[:, None], 1, None)).sum(1)
            print(f"{source:11s} {label:4s} {name:32s} n {rows.sum():3d}  residual of the summed spectrum: mean {100 * res.mean():+5.2f}%, rms about it {100 * np.std(res):4.2f}%, "
                  f"largest {100 * np.abs(res - res.mean()).max():5.2f}%;  chi2 per observation, median {np.median(chi):6.0f}, with its level free {np.median(chi_f):6.0f}")
            out[f"{source}/{label}/{name}"] = res
np.savez(sys.argv[1], kev=centre, **{k.replace("/", "__"): v for k, v in out.items()})
