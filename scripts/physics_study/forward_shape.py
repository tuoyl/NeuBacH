"""After experiment 0008: where does the spectral shape of the ratio trees go wrong after 2023, and would another
form of the tie to the blind detector do better? Blank sky, good time, one number per observation and bin.

Forms fitted on the observations before the cut and applied after it, without trees:
  ratio/band   science bin = a * blind rate of the band (what 0008 holds outside the range of the training)
  affine/band  science bin = a * blind rate of the band + c
  ratio/bin    science bin = a * blind rate of the same bin
  affine/bin   science bin = a * blind rate of the same bin + c
Against them the trees of the reference (y17_22r) and of 0008 (y17_22m) on the same observations.

    python -I scripts/physics_study/forward_shape.py <out.json> <out.png>
"""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from neubach.data import dataset as D
from neubach.products import background as PB

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
CUT, QUARTER = 347155200.0, 7889400.0
N = D.N_SPEC
S = [f"s_{i:02d}" for i in range(N)]
SB = [f"sb_{i:02d}" for i in range(N)]
P = [f"p_{i:02d}" for i in range(N)]
BAND = [c.replace("_s256", "") for c in PB.monitor_columns()]          # blind_<band> of every bin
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


o = per_observation("D:/NeuBacH/y17_25/table.parquet", ["live", "live_blind"] + S + SB + BANDS, ["mask_good", "blind_on"])
o = o[o.live > 1000]
train, far = (o.start < CUT).to_numpy(), (o.start >= CUT + 3 * QUARTER).to_numpy()
last = (o.start >= CUT + 7 * QUARTER).to_numpy()
print(f"{len(o)} observations, {train.sum()} before the cut, {far.sum()} from 2023 Q4, {last.sum()} from 2024 Q4", flush=True)
live, lb = o.live.to_numpy(float), o.live_blind.to_numpy(float)
obs = np.column_stack([o[c].to_numpy(float) for c in S])                 # counts [observation, bin]
pred = {}
for name, mon in (("band", [o[BAND[i]].to_numpy(float) / lb for i in range(N)]), ("bin", [o[SB[i]].to_numpy(float) / lb for i in range(N)])):
    ratio, affine = np.zeros_like(obs), np.zeros_like(obs)
    const = np.zeros(N)
    for i in range(N):
        m, r = mon[i], obs[:, i] / live
        w = live[train]
        ratio[:, i] = obs[train, i].sum() / (m[train] * w).sum() * m * live
        A = np.column_stack([m[train], np.ones(train.sum())])
        (a, c), *_ = np.linalg.lstsq(A * np.sqrt(w)[:, None], r[train] * np.sqrt(w), rcond=None)
        affine[:, i] = (a * m + c) * live
        const[i] = c / np.average(r[train], weights=w)                  # share of the constant in the mean rate before the cut
    pred[f"ratio/{name}"], pred[f"affine/{name}"] = ratio, affine
    pred[f"const/{name}"] = const
trees = {}
for name, root in (("trees, reference", "D:/NeuBacH/y17_22r"), ("trees, 0008", "D:/NeuBacH/y17_22m")):
    t = per_observation(root + "/forward/test_predictions.parquet", S + P, ["mask_good", "all_on"])
    trees[name] = t.reindex(o.index)


def profile(counts, model, rows):
    """Residual per bin of the summed spectra of the rows, and the mean over observations of chi2 with counting noise only."""
    res = counts[rows].sum(0) / model[rows].sum(0) - 1
    chi = ((counts[rows] - model[rows]) ** 2 / np.clip(model[rows], 1, None)).sum(1)
    return res, float(np.mean(chi))


out = {"kev": centre.tolist(), "n": {"train": int(train.sum()), "far": int(far.sum()), "last": int(last.sum())}}
for label, rows in (("far", far), ("last", last), ("train", train)):
    out[label] = {}
    for name in ("ratio/band", "affine/band", "ratio/bin", "affine/bin"):
        res, chi = profile(obs, pred[name], rows)
        out[label][name] = {"residual": res.tolist(), "chi2": chi}
    if label != "train":
        for name, t in trees.items():
            k = rows & np.isfinite(t[S[0]].to_numpy(float))
            res, chi = profile(t[S].to_numpy(float), t[P].to_numpy(float), k)
            out[label][name] = {"residual": res.tolist(), "chi2": chi}
    print(label)
    for name, v in out[label].items():
        r = 100 * np.array(v["residual"])
        low = centre < 100
        print(f"  {name:18s} mean residual below 100 keV {r[low].mean():+6.2f}%, rms over the bins about their mean {np.std(r):5.2f}%, "
              f"largest {np.abs(r - r.mean()).max():5.2f}%, chi2 per observation (39 bins, counting noise only) {v['chi2']:8.0f}")
out["constant_share"] = {"band": pred["const/band"].tolist(), "bin": pred["const/bin"].tolist()}
print("share of the constant in the mean rate before the cut, per bin (%), tie to the band:", " ".join("%.0f" % (100 * c) for c in pred["const/band"]))
print("   tie to the same bin:", " ".join("%.0f" % (100 * c) for c in pred["const/bin"]))
json.dump(out, open(sys.argv[1], "w"), indent=1)

INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
series = [("trees, reference", "参照的树（停在训练范围的边上）", "#eb6834", "s", 2.0), ("trees, 0008", "比值树（实验 0008）", "#2a78d6", "o", 2.0),
          ("ratio/band", "不用树：对同能段盲探测器的固定比值", "#898781", "^", 1.2), ("affine/bin", "不用树：对同一道盲探测器的线性关系（比例 + 常数）", "#1baf7a", "D", 2.0)]
fig, axes = plt.subplots(1, 2, figsize=(15, 5.6), facecolor=SURFACE, sharey=True)
for ax, label, title in ((axes[0], "far", "2023 Q4 – 2025 Q1（%d 次观测）" % out["n"]["far"]), (axes[1], "last", "其中 2024 Q4 – 2025 Q1（%d 次，轨道最低）" % out["n"]["last"])):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=8)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.axhline(0, color=AXIS, lw=1)
    for key, name, color, marker, lw in series:
        ax.plot(centre, 100 * np.array(out[label][key]["residual"]), marker=marker, color=color, lw=lw, ms=5.5, markeredgecolor=SURFACE,
                markeredgewidth=0.7, label=name)
    ax.set_xscale("log")
    ax.set_xticks([30, 40, 50, 70, 100, 150, 200, 250])
    ax.set_xticklabels(["30", "40", "50", "70", "100", "150", "200", "250"])
    ax.set_xlabel("能量 (keV)", color=INK2, fontsize=10)
axes[0].set_ylabel("（实测 − 预言）/ 预言，%", color=INK2, fontsize=10)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=10, labelcolor=INK2, loc="upper left", bbox_to_anchor=(0.008, 0.94), ncol=2)
fig.suptitle("空天区叠加谱的残差：训练到 2022 年底，预言之后的观测（好时间，未经产品的修正）", x=0.012, ha="left", fontsize=13.5, color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.84))
fig.savefig(sys.argv[2], dpi=140, facecolor=SURFACE)
print("written", sys.argv[2])
