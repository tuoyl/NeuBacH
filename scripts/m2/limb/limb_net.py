"""The Crab's step at the Earth's limb in the NaI against the good-time net rate of a set of predictions: a reading of a
predicted background on a source that uses no background model, no response and no power law.

    python -I scripts/m2/limb/limb_net.py <dir with the stacks> <out.json> <name>=<predictions.parquet>[,<predictions.parquet>...] [...]
    python -I scripts/m2/limb/limb_net.py figure <out.json> <out.png>

If the predicted background is right, the net rate (observed - predicted, per live second of good time) of an observation is
the rate of the source, and that is the step of the NaI when the source passes the limb. The stacks are those of limb_table.py
(edge_<set>.npz/.parquet of limb_csi.py and edge2_<set>.npz/.parquet of limb_monitors.py, sets crab, crab_new and blank), and
the step is measured as there: rate = quadratic(t) + step x (t > 0), 300 s on each side, 30 s around the limb left out;
passages with COR > 6 and more than 600 s from the SAA; the step of each NaI band regressed on the steps of three monitors
that hold no source (csia summed, veto, large_evt) over the passages of blank sky and the regression taken off the Crab's
steps; observations with a median NaI step at 102-154 keV below 38 / s left out. limb_table.py calls those off the axis;
they are the observations where the Crab passes the limb slowly (below 0.04 deg / s, the others at 0.04-0.063) and is still
behind the atmosphere 30 s later: their pointing and their net rate are those of the others. For the same reason the step
at 26-100 keV is about 0.6 % low in the observations that stay (leaving out 60 s after the limb moves net - step of 0045 and
of 0050 from +0.7 % to +0.1 and +0.3 %; at 102-154 keV by -0.5 %, at 154-258 keV by +0.3 %): that band reads to 1 %, no better.

A name is one set of predictions (one file per Crab set; the observations read are those of its files that are on the axis
and have passages). Per name, band and epoch (date of the observation's passages): the limb step, the net rate and their
difference, in counts / s and in % of the limb step. Every passage carries the net rate of its observation, so an
observation weighs by its passages in both and the difference is paired; passages more than 4 robust sigma from the median
step of the epoch are left out; errors by leaving one observation out. The good time is mask_good of the predictions
(ELV > 10, pointing within 0.04 deg, as the stacks). A band is left out, and said so, if the stacks or a prediction file
lack its columns. The output is not overwritten. 2026-12-10: docs/roadmap.md (H5), docs/experiments/0050-source-out-of-csi-v2.skeptic.md.
"""
import json
import sys
from pathlib import Path
import numpy as np, pandas as pd

BANDS = {"26-100": (0, 21), "102-154": (21, 30), "154-258": (30, 39)}          # the spectral bins of a band, as limb_csi.py sums them
EPOCHS = {"all": ("2012-01-01", "2100-01-01"), "before 2020-06": ("2012-01-01", "2020-06-01"), "from 2020-08": ("2020-08-01", "2100-01-01")}
TPL = ["csia", "veto", "large_evt"]; HALF, GAP = 300, 30

def clip(x, n=4):
    ok = np.isfinite(x)
    for _ in range(2):
        med = np.median(x[ok]); sig = 1.4826 * np.median(np.abs(x[ok] - med)); ok &= np.abs(x - med) <= n * sig
    return ok

def steps(d):
    """Per passage of the on-axis Crab observations: the step of every NaI band with the background's own step taken off."""
    t = np.arange(-HALF, HALF + 1); use = np.abs(t) >= GAP
    pv = np.linalg.pinv(np.column_stack([(t[use] / 100.0) ** k for k in range(3)] + [(t[use] > 0).astype(float)])).T[:, -1]
    sets = [s for s in ("crab", "crab_new") if (d / f"edge_{s}.npz").exists()]
    bands = [b for b in BANDS if all("nai_" + b in [str(x) for x in np.load(d / f"edge_{s}.npz")["names"]] for s in ["blank"] + sets)]
    nai = ["nai_" + b for b in bands]
    def load(name):
        z, m = np.load(d / f"edge_{name}.npz"), pd.read_parquet(d / f"edge_{name}.parquet").reset_index(drop=True)
        z2, m2 = np.load(d / f"edge2_{name}.npz"), pd.read_parquet(d / f"edge2_{name}.parquet").reset_index(drop=True)
        assert (m.exp_id.to_numpy() == m2.exp_id.to_numpy()).all() and (m.time.to_numpy() == m2.time.to_numpy()).all()
        flip = m.rise.to_numpy()[:, None, None]
        P, n = np.where(flip, z["profile"].astype(float), z["profile"].astype(float)[:, ::-1, :]), [str(x) for x in z["names"]]
        P2, n2 = np.where(flip, z2["profile"].astype(float), z2["profile"].astype(float)[:, ::-1, :]), [str(x) for x in z2["names"]]
        live = np.where(P[:, :, n.index("live")] > 0, P[:, :, n.index("live")], np.nan)
        for q in nai:
            m[q] = (P[:, :, n.index(q)] / live)[:, use] @ pv
        m["csia"] = (P2[:, :, [n2.index(f"csia_b{k}") for k in range(9)]].sum(axis=2) / live)[:, use] @ pv
        for q in ("veto", "large_evt"):
            m[q] = P2[:, :, n2.index(q)][:, use] @ pv
        m["obs"] = m.exp_id.str[:11]
        keep = ((m.t_saa > 600) | (m.t_saa < 0)) & (m.tn_saa > 600) & (m.cor > 6) & np.isfinite(m[nai + TPL]).all(axis=1)
        return m[keep].reset_index(drop=True)
    bl = load("blank"); cr = pd.concat([load(s) for s in sets], ignore_index=True)
    low = sorted(cr.obs[cr.groupby("obs")["nai_102-154"].transform("median") <= 38].unique())
    cr = cr[~cr.obs.isin(low)].reset_index(drop=True)
    A = np.column_stack([np.ones(len(bl))] + [bl[q].to_numpy() for q in TPL]); Ac = np.column_stack([np.ones(len(cr))] + [cr[q].to_numpy() for q in TPL])
    for b in bands:
        y = bl["nai_" + b].to_numpy(); ok = clip(y)
        for _ in range(2):
            co = np.linalg.lstsq(A[ok], y[ok], rcond=None)[0]; ok = clip(y - A @ co)
        cr[b] = cr["nai_" + b].to_numpy() - Ac @ co
    cr["date"] = (pd.Timestamp("2012-01-01") + pd.to_timedelta(cr.groupby("obs").time.transform("median"), unit="s")).dt.strftime("%Y-%m-%d")
    return cr[["obs", "date"] + bands], bands, low, len(bl)

def net(paths, obsids, bands):
    """Per observation and band: (observed - predicted) / live time over the good time; and the bands the files do not hold."""
    import pyarrow.parquet as pq
    lack = [b for b in bands if any(f"{c}_{i:02d}" not in pq.read_schema(p).names for p in paths for c in "sp" for i in range(*BANDS[b]))]
    bands, rows = [b for b in bands if b not in lack], []
    for p in paths:
        cols = [f"{c}_{i:02d}" for b in bands for c in "sp" for i in range(*BANDS[b])]
        x = pq.read_table(p, columns=["obsid", "live"] + cols, filters=[("mask_good", "==", True), ("obsid", "in", sorted(obsids))]).to_pandas()
        g = {}
        for b in bands:
            v = x[[f"s_{i:02d}" for i in range(*BANDS[b])]].to_numpy(float).sum(axis=1) - x[[f"p_{i:02d}" for i in range(*BANDS[b])]].to_numpy(float).sum(axis=1); ok = np.isfinite(v)
            s = pd.DataFrame({"obs": x.obsid.to_numpy()[ok], "n": v[ok], "live": x.live.to_numpy(float)[ok]}).groupby("obs").sum(); g[b] = s.n / s.live
        rows.append(pd.DataFrame(g))
    r = pd.concat(rows); assert not r.index.duplicated().any(), "an observation in two prediction files"
    return r, lack

def reading(v, obs, n):
    """Limb step, net rate, net - step and its % of the step over the passages (v, obs) with n the net rate per observation."""
    names = np.unique(obs); w = n.reindex(obs).to_numpy(float); ok = clip(v)
    def f(k):
        return v[k].mean(), w[k].mean(), w[k].mean() - v[k].mean(), 100 * (w[k].mean() / v[k].mean() - 1)
    r = {"observations": len(names), "passages": int(ok.sum()), "passages_clipped": int((~ok).sum())}
    if len(names) < 2:
        return r
    full = np.array(f(ok)); loo = np.array([f(ok & (obs != o)) for o in names])
    err = np.sqrt((len(names) - 1) / len(names) * ((loo - loo.mean(axis=0)) ** 2).sum(axis=0))
    for k, key in enumerate(("limb_step", "net", "diff", "diff_pct")):
        r[key], r[key + "_error"] = round(float(full[k]), 3), round(float(err[k]), 3)
    return r

def main():
    d, out = Path(sys.argv[1]), Path(sys.argv[2])
    if out.exists():
        raise SystemExit(f"{out} exists")
    cr, bands, low, nblank = steps(d)
    res = {"what": "The Crab in the NaI of the 17 science detectors: the step at the Earth's limb (counts per live second; the step of three monitors without a source regressed out, coefficients "
                   f"from {nblank} passages of blank sky) against the net rate of a set of predictions over the good time (observed - predicted, per live second). net and limb_step are means over "
                   "the passages, each passage with the net rate of its observation; diff = net - limb_step, diff_pct in % of limb_step; zero if the predicted background is right. Errors by "
                   "leaving one observation out. An epoch is by the date of the observation's passages. per_observation: mean step of all its passages (before the clip) and its net rate. "
                   "Left out: observations with a median step at 102-154 keV below 38 / s (the source passes the limb slowly and is not clear of the atmosphere 30 s later); for the same reason "
                   "the step at 26-100 keV is about 0.6 % low. scripts/m2/limb/limb_net.py",
           "bands_keV": bands, "bands_left_out": {b: "not in the stacks" for b in BANDS if b not in bands}, "left_out_step_below_38": low, "sets": {}}
    for a in sys.argv[3:]:
        name, paths = a.split("=", 1)
        n, lack = net(paths.split(","), set(cr.obs), bands); g = cr[cr.obs.isin(n.index)].reset_index(drop=True); have = [b for b in bands if b not in lack]
        per = g.groupby("obs").agg(date=("date", "first"), passages=("date", "size"), **{"limb_" + b: (b, "mean") for b in have}).join(n.add_prefix("net_")).round(3)
        res["sets"][name] = {"predictions": paths.split(","), "bands_left_out": {b: "not in the predictions" for b in lack},
                             "readings": {b: {e: reading(g[b].to_numpy()[k], g.obs.to_numpy()[k], n[b]) for e, (lo, hi) in EPOCHS.items() for k in [((g.date >= lo) & (g.date < hi)).to_numpy()]} for b in have},
                             "per_observation": per.to_dict("index")}
        for b in have:
            for e, r in res["sets"][name]["readings"][b].items():
                print(f"{name:10s} {b:8s} {e:15s} {r['observations']:3d} obs {r['passages']:4d} passages" + (f"  limb {r['limb_step']:7.3f} +- {r['limb_step_error']:.3f}  net {r['net']:7.3f} +- {r['net_error']:.3f}"
                      f"  net - limb {r['diff']:+.3f} +- {r['diff_error']:.3f} = {r['diff_pct']:+.1f} +- {r['diff_pct_error']:.1f} %" if "diff" in r else "  too few observations"))
    with open(out, "xb") as f:
        f.write((json.dumps(res, indent=1) + "\n").encode())
    print("written", out)

def figure(src, png):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]; plt.rcParams["axes.unicode_minus"] = False
    res = json.load(open(src, encoding="utf-8")); sets = res["sets"]; bands = res["bands_keV"]
    colors = ["0.55", "#2a78d6", "#d9822b", "#3a9a5c"]; label = {"all": "全部观测", "before 2020-06": "2020-06 之前", "from 2020-08": "2020-08 起"}
    fig, axes = plt.subplots(1, len(EPOCHS), figsize=(12, 4.8), sharey=True)
    for ax, e in zip(axes, EPOCHS):
        nobs, npas = set(), set()
        for j, (name, s) in enumerate(sets.items()):
            r = [s["readings"].get(b, {}).get(e, {}) for b in bands]; x = np.arange(len(bands)) + 0.2 * (j - (len(sets) - 1) / 2)
            y, dy = np.array([q.get("diff_pct", np.nan) for q in r]), np.array([q.get("diff_pct_error", np.nan) for q in r])
            ax.errorbar(x, y, dy, fmt="os^D"[j % 4], color=colors[j % 4], ms=7, capsize=3, lw=1.4, label=name)
            for k in np.flatnonzero(np.isfinite(y)):                                # the numbers in rows at the foot of the panel, clear of the points
                ax.text(k, 0.03 + 0.065 * (len(sets) - 1 - j), f"{y[k]:+.1f} ± {dy[k]:.1f}", transform=ax.get_xaxis_transform(), ha="center", fontsize=9, color=colors[j % 4])
            nobs |= {q["observations"] for q in r if q}; npas |= {q["passages"] for q in r if q}
        ax.axhline(0, color="0.2", lw=1); ax.grid(alpha=0.3, axis="y")
        ax.set_xticks(range(len(bands))); ax.set_xticklabels([b + " keV" for b in bands]); ax.set_xlim(-0.6, len(bands) - 0.4)
        span = lambda v: f"{min(v)}" if len(v) == 1 else f"{min(v)}–{max(v)}"
        ax.set_title(f"{label[e]}\n{span(nobs)} 次观测，{span(npas)} 次过临边", fontsize=10)
    lo, hi = axes[0].get_ylim(); axes[0].set_ylim(lo - (0.03 + 0.075 * len(sets)) * (hi - lo), hi)
    axes[0].set_ylabel("（净计数率 − 临边台阶）/ 临边台阶（%）"); axes[0].legend(loc="upper left", frameon=False, ncol=len(sets), fontsize=9)
    fig.suptitle("Crab：好时间净计数率（观测 − 预言本底）对源过地球临边时 NaI 的台阶；0 = 预言的本底水平正确，负 = 本底预言偏高", x=0.01, ha="left", fontsize=11.5)
    fig.text(0.01, 0.012, "台阶不经本底模型、响应和幂律；误差为逐次去掉一次观测。26–100 keV：过临边 30 s 后大气尚未全透，台阶偏低约 0.6%，该能段只读到 1%。", fontsize=8.5, color="0.35")
    fig.tight_layout(rect=(0, 0.04, 1, 0.95)); fig.savefig(png, dpi=130); print(png)

if __name__ == "__main__":
    figure(sys.argv[2], sys.argv[3]) if sys.argv[1] == "figure" else main()
