"""Step 0 of the structured model, as a forward test at the level of observations: do activation states from the
measured dose (dose_states.py), with coefficients fitted before the cut, predict how the spectrum of the blank sky
changes after it?

    python -I scripts/physics_study/dose_forward.py <states.npz> <out.json> <out.png> [all]

"all": the coefficients are fitted on every observation, those after the cut included. Not a forward test: it
tells whether the forms can describe the later spectra at all, that is whether a failure of the forward test is one
of the form or of what the years before the cut can determine.

Blank sky, good time, one spectrum per observation. Fitted on the observations from 2019-07 (the states need half
a year to forget their start) to the end of 2022, applied from 2023 on. Forms, per spectral bin:
  ratio      rate = a * blind rate of the band                      (what the ratio trees of 0008 hold outside their range)
  dose       rate = a * blind rate of the band + sum_k b_k * state_k + c
  dose only  rate = sum_k b_k * state_k + c                         (nothing from the blind detector)
The states and the ridge of the fit are chosen inside the training period: fitted to the end of 2021, scored on 2022.
For comparison the trees of the reference and of 0008 on the same observations.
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
START = 236649600.0          # 2019-07-01
INNER = 315532800.0          # 2022-01-01
N = D.N_SPEC
S = [f"s_{i:02d}" for i in range(N)]
P = [f"p_{i:02d}" for i in range(N)]
BAND = [c.replace("_s256", "") for c in PB.monitor_columns()]
BANDS = sorted(set(BAND))
kev = D.pi_to_kev(D.SPEC_EDGES)
centre = 0.5 * (kev[:-1] + kev[1:])

st = np.load(sys.argv[1])
NAMES = [str(n) for n in st["names"]]


def per_observation(path, cols, keep, states=False):
    f = pq.ParquetFile(path)
    parts = []
    for g in range(f.metadata.num_row_groups):
        t = f.read_row_group(g, columns=["time", "obsid"] + keep + cols).to_pandas()
        k = np.ones(len(t), bool)
        for c in keep:
            k &= t[c].to_numpy(bool)
        t = t[k & np.all(np.isfinite(t[cols].to_numpy(float)), axis=1)].copy()
        t["obsid"] = t.obsid.astype(str)
        extra = []
        if states:                                           # states and their measured share, weighted with the live time
            for n in NAMES:
                for kind in ("s_", "k_"):
                    t[kind + n] = np.interp(t.time.to_numpy(float), st["time"], st[kind + n], left=np.nan, right=np.nan) * t.live.to_numpy(float)
                    extra.append(kind + n)
        a = t.groupby("obsid", sort=False)[cols + extra].sum(min_count=1)
        a["start"] = t.groupby("obsid", sort=False).time.min()
        parts.append(a)
    a = pd.concat(parts)
    start = a.groupby(level=0).start.min()
    a = a.drop(columns="start").groupby(level=0).sum(min_count=1)
    a["start"] = start
    return a


o = per_observation("D:/NeuBacH/y17_25/table.parquet", ["live", "live_blind"] + S + BANDS, ["mask_good", "blind_on"], states=True)
o = o[o.live > 1000]
for n in NAMES:
    o["s_" + n], o["k_" + n] = o["s_" + n] / o.live, o["k_" + n] / o.live
short = [n for n in NAMES if n in ("0.6h", "3h", "19h", "6d")]
usable = np.isfinite(o[["s_" + n for n in NAMES]]).all(1) & (o[["k_" + n for n in short]].min(1) > 0.9) & (o.start >= START)
print(f"{len(o)} observations with more than 1000 s; with states from 2019-07 and at least 90% of the short states measured: {usable.sum()}", flush=True)
o = o[usable]
start = o.start.to_numpy(float)
train, inner_fit, inner_test = start < CUT, start < INNER, (start >= INNER) & (start < CUT)
groups = {"near": (start >= CUT) & (start < CUT + 3 * QUARTER), "far": start >= CUT + 3 * QUARTER, "last": start >= CUT + 7 * QUARTER}
print("observations: fit", int(train.sum()), "(of them 2022:", int(inner_test.sum()), ");", {k: int(v.sum()) for k, v in groups.items()})
print("states, median before the cut and from 2024 Q4, relative:", " ".join(
    "%s %.2f" % (n, np.median(o["s_" + n].to_numpy()[groups["last"]]) / np.median(o["s_" + n].to_numpy()[train])) for n in NAMES))
live, lb = o.live.to_numpy(float), o.live_blind.to_numpy(float)
obs = np.column_stack([o[c].to_numpy(float) for c in S])
rate = obs / live[:, None]
mon = np.column_stack([o[BAND[i]].to_numpy(float) / lb for i in range(N)])
print("blind rate of the bands, from 2024 Q4 relative to before the cut:", " ".join("%s %.2f" % (b, np.median((o[b] / lb)[groups["last"]]) / np.median((o[b] / lb)[train])) for b in BANDS))


def design(i, names, with_monitor, rows=slice(None)):
    cols = ([mon[rows, i]] if with_monitor else []) + [o["s_" + n].to_numpy(float)[rows] for n in names] + [np.ones(len(o))[rows]]
    return np.column_stack(cols)


def fit(i, names, with_monitor, rows, ridge):
    """Weighted least squares on the rates; the ridge acts on the standardised state columns only."""
    A, y, w = design(i, names, with_monitor, rows), rate[rows, i], live[rows]
    scale = np.sqrt((A ** 2 * w[:, None]).sum(0) / w.sum())
    An = A / scale
    pen = np.zeros(A.shape[1])
    first = 1 if with_monitor else 0
    pen[first:first + len(names)] = ridge
    G = (An * w[:, None]).T @ An / w.sum() + np.diag(pen)
    return np.linalg.solve(G, (An * w[:, None]).T @ y / w.sum()) / scale


def model(names, with_monitor, rows_fit, ridge):
    out = np.zeros_like(rate)
    for i in range(N):
        out[:, i] = design(i, names, with_monitor) @ fit(i, names, with_monitor, rows_fit, ridge)
    return out * live[:, None]


def ratio_model(rows_fit):
    return np.column_stack([obs[rows_fit, i].sum() / (mon[rows_fit, i] * live[rows_fit]).sum() * mon[:, i] * live for i in range(N)])


def score(counts, pred, rows):
    res = counts[rows].sum(0) / pred[rows].sum(0) - 1
    f = counts[rows].sum(1) / pred[rows].sum(1)
    chi = ((counts[rows] - pred[rows]) ** 2 / np.clip(pred[rows], 1, None)).sum(1)
    chi_f = ((counts[rows] - pred[rows] * f[:, None]) ** 2 / np.clip(pred[rows] * f[:, None], 1, None)).sum(1)
    low = centre < 100
    return {"residual": res.tolist(), "level": float(res[low].mean()), "rms": float(np.std(res)), "largest": float(np.abs(res - res.mean()).max()),
            "chi2": float(np.median(chi)), "chi2_level_free": float(np.median(chi_f)), "level_scatter": float(np.std(f))}


# choice of the states and of the ridge inside the training period: fitted to the end of 2021, scored on 2022
SETS = {"19h": ["19h"], "86d": ["86d"], "19h+86d": ["19h", "86d"], "3h+19h+86d": ["3h", "19h", "86d"], "19h+6d+86d": ["19h", "6d", "86d"],
        "19h+86d+1y": ["19h", "86d", "1y"], "all": NAMES}
choice = {}
for with_monitor in (True, False):
    best = None
    for name, names in SETS.items():
        for ridge in (0.0, 1e-4, 1e-3, 1e-2):
            s = score(obs, model(names, with_monitor, inner_fit, ridge), inner_test)
            key = (s["chi2_level_free"] if with_monitor else s["chi2"])
            if best is None or key < best[0]:
                best = (key, name, ridge)
            print(f"   inner, monitor {with_monitor}: {name:12s} ridge {ridge:6.4f}: 2022 chi2 {s['chi2']:7.0f}, level free {s['chi2_level_free']:7.0f}, rms of the profile {100 * s['rms']:.2f}%")
    choice[with_monitor] = best
    print("chosen", "with" if with_monitor else "without", "the blind detector:", best[1], "ridge", best[2], flush=True)

rows_fit = np.ones(len(o), bool) if "all" in sys.argv[4:] else train
print("coefficients fitted on", int(rows_fit.sum()), "observations")
pred = {"ratio": ratio_model(rows_fit), "dose": model(SETS[choice[True][1]], True, rows_fit, choice[True][2]),
        "dose only": model(SETS[choice[False][1]], False, rows_fit, choice[False][2])}
trees = {}
for name, root in (("trees, reference", "D:/NeuBacH/y17_22r"), ("trees, 0008", "D:/NeuBacH/y17_22m")):
    trees[name] = per_observation(root + "/forward/test_predictions.parquet", S + P, ["mask_good", "all_on"]).reindex(o.index)
out = {"kev": centre.tolist(), "chosen": {"with the blind detector": choice[True][1:], "without": choice[False][1:]}, "n": {k: int(v.sum()) for k, v in groups.items()}}
for label, rows in groups.items():
    out[label] = {name: score(obs, p, rows) for name, p in pred.items()}
    for name, t in trees.items():
        k = rows & np.isfinite(t[S[0]].to_numpy(float))
        out[label][name] = score(t[S].to_numpy(float), t[P].to_numpy(float), k)
    # the trees of 0008 times what the dose form says about the change of the ratio
    t = trees["trees, 0008"]
    k = rows & np.isfinite(t[S[0]].to_numpy(float))
    out[label]["trees, 0008 x dose / ratio"] = score(t[S].to_numpy(float), t[P].to_numpy(float) * pred["dose"] / pred["ratio"], k)
    print(label, int(rows.sum()))
    for name, v in out[label].items():
        print(f"  {name:28s} level below 100 keV {100 * v['level']:+6.2f}%, profile: rms {100 * v['rms']:5.2f}%, largest {100 * v['largest']:5.2f}%; "
              f"chi2 per observation, median {v['chi2']:7.0f}, level free {v['chi2_level_free']:7.0f}; scatter of the level {100 * v['level_scatter']:.2f}%")
# rolling: the cut moved on quarter by quarter, the two quarters after it predicted
out["rolling"] = []
print("rolling cut: fitted before, scored on the two quarters after (dose with the blind band | ratio | dose only)")
for q in range(0, 8):
    cut = CUT + q * QUARTER
    before, after = start < cut, (start >= cut) & (start < cut + 2 * QUARTER)
    if after.sum() < 5:
        continue
    row = {"cut_quarter": q, "n_fit": int(before.sum()), "n_test": int(after.sum()),
           "dose_before_over_test": float(np.median(o["s_86d"].to_numpy()[after]) / np.percentile(o["s_86d"].to_numpy()[before], 1))}
    for name, pr in (("dose", model(SETS[choice[True][1]], True, before, choice[True][2])), ("ratio", ratio_model(before)),
                     ("dose only", model(SETS[choice[False][1]], False, before, choice[False][2]))):
        row[name] = {k: v for k, v in score(obs, pr, after).items() if k != "residual"}
    out["rolling"].append(row)
    print(f"  cut 2023 Q1 + {q} quarters: fit {row['n_fit']:3d}, test {row['n_test']:3d}, 86 d state of the test over its 1% quantile before {row['dose_before_over_test']:.2f}: " + " | ".join(
        f"level {100 * row[n]['level']:+5.2f}% rms {100 * row[n]['rms']:4.2f}% chi2 free {row[n]['chi2_level_free']:5.0f}" for n in ("dose", "ratio", "dose only")))
json.dump(out, open(sys.argv[2], "w"), indent=1)

INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
series = [("trees, reference", "参照的树", "#eb6834", "s", 1.6), ("trees, 0008", "比值树（实验 0008）", "#2a78d6", "o", 1.6),
          ("dose", "不用树：盲探测器能段计数率 + 实测剂量的活化状态量", "#1baf7a", "D", 2.2), ("dose only", "不用树、不用盲探测器：只有活化状态量", "#898781", "^", 1.4)]
fig, axes = plt.subplots(1, 2, figsize=(15, 5.8), facecolor=SURFACE, sharey=True)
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
        ax.plot(centre, 100 * np.array(out[label][key]["residual"]), marker=marker, color=color, lw=lw, ms=5.5, markeredgecolor=SURFACE, markeredgewidth=0.7, label=name)
    ax.set_xscale("log")
    ax.set_xticks([30, 40, 50, 60, 70, 100, 150, 200, 250])
    ax.set_xticklabels(["30", "40", "50", "60", "70", "100", "150", "200", "250"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("能量 (keV)", color=INK2, fontsize=10)
axes[0].set_ylabel("（实测 − 预言）/ 预言，%", color=INK2, fontsize=10)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=10, labelcolor=INK2, loc="upper left", bbox_to_anchor=(0.008, 0.94), ncol=2)
fig.suptitle(("系数用全部观测定（不是前向）：2023 年之后叠加谱的逐道残差" if "all" in sys.argv[4:] else "系数只用 2023 年之前的空天区定，预言之后的叠加谱：逐道残差"), x=0.012, ha="left", fontsize=13.5, color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.84))
fig.savefig(sys.argv[3], dpi=140, facecolor=SURFACE)
print("written", sys.argv[3])
