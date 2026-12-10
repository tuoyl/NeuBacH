"""Which input of the unified model makes its own part of the level offset: reading E1a (line L9, paused; a
diagnosis allowed by mentor review 11, no card).

    python -I scripts/physics_study/level_inputs.py [--root E:/NeuBacH/m2_allm1] [--cache E:/NeuBacH/inputs_v1/cache_all_lcs2]
            [--run D:/NeuBacH/runs/base-0050-rules7] [--trees D:/NeuBacH/runs/ref-0007-without-six] [--out out/harness/level_inputs]

E1b (level_fit_or_counts.py): two models fitted separately to the same counts share only about half of the offset of
an observation, the seeds of one model agree, and a fit that has seen the observation keeps 62 % of the variance. So
at least half of the offset is made by the prediction. Which input makes it?

Mechanism looked at first: the Sun angle of the pointing does not change inside an observation and changes between
observations, also for the same field at another time. The prompt part is a network of width 128 on position and
pointing; to it the Sun angle is a label of the observation. A fit that has seen an observation can use the label
(the offset is smaller in fit); a fit that has not interpolates between the labels it has seen and gives a factor
that is constant over the observation and has nothing to do with it.

Measured on the fits that left an observation out (the fold of the cross-predictions, mean of the four seeds), over
the seconds the fit sums per observation (good time, usable, not flagged), 26-100 keV (bins 0..20):

    effect of input j on an observation = 100 * ln( P / P with input j taken away )

  Sun angle, sunshine   replaced by the median over all these seconds
  each of the monitors  at its mean of the training (its term of the power law is then 1)
  each dose state       set to zero (its activation term absent)

An effect is how much of the predicted level of this observation rests on the input. If what the model makes of an
input is real, the offset (counts / prediction - 1) does not follow the effect; if it is made up, the offset follows
it with slope -1.

Read between observations, folds made of whole batches (cv_share of level_offset.py), for three targets: the level of
the direct output, the level of the default product, and the difference of the unified model and the tree model
(direct output; what the unified model does not share with the trees).

Controls, read first:
  positive   P summed here must reproduce the level of the direct output in the scorecard (correlation 0.98 or more),
             otherwise nothing else is read
  planted    the levels are shuffled between observations (no relation left) and minus the effect of one input is
             added: the reading must return a slope of -1 within 0.2 and the share that was planted within 0.1,
             for the Sun angle alone and for one monitor found by the group of all monitors

Thresholds, written before the script was run on the data:
  NAMED        a group explains 0.30 or more of the product level out of fold (the mentor's condition to lift the
               pause), for the Sun angle with a negative slope
  CONTRIBUTES  0.10 or more that is also 3 of its errors from zero
  TOO_SMALL    the effect of the Sun angle varies by less than 0.15 % between observations (inside batches): it cannot
               make an offset of 0.6 %, whatever the fit does with it
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import level_offset as L  # noqa: E402
import level_per_detector as P  # noqa: E402
from neubach.models import structured as M  # noqa: E402

NAMED, CONTRIBUTES, SIGMAS, TOO_SMALL, CONTROL = 0.30, 0.10, 3.0, 0.15, 0.98
LOW = slice(0, 21)
SEEDS = ["", "_s1", "_s2", "_s3"]
FLAGGED = ("frozen", "box_fault", "box_doubled", "short_state")
GEO_SWAP = {"sun_ang": 9, "sunshine": 10}              # their columns in structured.geometry


def share(X, y, g) -> dict:
    s = L.cv_share(X, y, g)
    if s["share"] is not None:
        s["named"] = bool(s["share"] >= NAMED)
        s["contributes"] = bool(s["share"] >= CONTRIBUTES and s["share"] >= SIGMAS * s["error"])
    return s


def slope(x, y) -> dict:
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok] - x[ok].mean(), y[ok] - y[ok].mean()
    b = float((x * y).sum() / (x * x).sum())
    r = y - b * x
    return {"slope": b, "error": float(np.sqrt((r * r).sum() / (len(x) - 2) / (x * x).sum()))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("E:/NeuBacH/m2_allm1"))
    ap.add_argument("--cache", type=Path, default=Path("E:/NeuBacH/inputs_v1/cache_all_lcs2"))
    ap.add_argument("--run", type=Path, default=Path("D:/NeuBacH/runs/base-0050-rules7"))
    ap.add_argument("--trees", type=Path, default=Path("D:/NeuBacH/runs/ref-0007-without-six"))
    ap.add_argument("--out", type=Path, default=Path("out/harness/level_inputs"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    ids, card = L.observations(a.run)
    _, card_t = L.observations(a.trees)
    fold = pq.read_table(a.root / "cross_live" / "test_predictions.parquet", columns=["obsid", "fold"]).to_pandas().drop_duplicates().set_index("obsid")["fold"]
    fold.index = fold.index.astype(str)
    names = [o for o in ids if o in fold.index]
    code = {o: i for i, o in enumerate(names)}
    n_obs = len(names)

    cache = a.out / "effects.npz"
    feats = json.load(open(a.cache / "names.json"))
    state_names = [str(s) for s in feats["states"]]
    feats = feats["features"]
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        P0, PV, S0, start, variants = z["p0"], z["pv"], z["s0"], z["start"], [str(v) for v in z["variants"]]
    else:
        have = pq.ParquetFile(a.cache / "meta.parquet").schema_arrow.names
        meta = pq.read_table(a.cache / "meta.parquet", columns=["obsid", "time", "live", "mask_good", "mask_wide"] + [c for c in FLAGGED if c in have],
                             read_dictionary=["obsid"]).to_pandas()
        x = np.load(a.cache / "x.npy", mmap_mode="r"); y = np.load(a.cache / "y.npy", mmap_mode="r"); st = np.load(a.cache / "states.npy", mmap_mode="r")
        oc = np.array([code.get(str(c), -1) for c in meta.obsid.cat.categories])[meta.obsid.cat.codes.to_numpy()]
        live = meta.live.to_numpy(float)
        use = (oc >= 0) & meta.mask_good.to_numpy(bool) & meta.mask_wide.to_numpy(bool) & (live > 0)
        for c in FLAGGED:
            if c in meta:
                use &= ~meta[c].to_numpy().astype(bool)
        rows = np.flatnonzero(use)
        fo = fold.loc[names].to_numpy(int)[oc[rows]]
        time = meta.time.to_numpy(float)
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        fits = {(k, s): M.Saved(a.root / "fits" / f"fold_{k}{s}" / "model.pt", str(dev)) for k in range(3) for s in SEEDS}
        sv = fits[(0, "")]
        mons = list(sv.monitors)
        variants = list(GEO_SWAP) + mons + [f"state {s}" for s in state_names]
        gi = [feats.index(n) for n in M.GEO]
        med = {n: float(np.nanmedian(np.asarray(x[rows[::7]][:, feats.index(n)], float))) for n in GEO_SWAP}
        print("medians", med, "| rows", len(rows), "| observations", n_obs, "| variants", len(variants), "| device", dev, flush=True)
        P0, PV, S0 = np.zeros(n_obs), np.zeros((n_obs, len(variants))), np.zeros(n_obs)
        start = np.full(n_obs, np.inf)
        np.minimum.at(start, oc[rows], time[rows])
        T = lambda v: torch.as_tensor(v, dtype=torch.float32, device=dev)   # noqa: E731
        step = 200000
        with torch.no_grad():
            for i in range(0, len(rows), step):
                r = rows[i:i + step]; f = fo[i:i + step]; o = oc[r]
                part = np.asarray(x[r.min():r.max() + 1])[r - r.min()]
                sta = np.asarray(st[r.min():r.max() + 1], np.float32)[r - r.min()]
                yy = np.asarray(y[r.min():r.max() + 1])[r - r.min()][:, LOW].sum(1).astype(float)
                lv = live[r]
                geo = M.geometry(part[:, gi], M.GEO)
                p0, pv = np.zeros(len(r)), np.zeros((len(r), len(variants)))
                for (k, s), sv in fits.items():
                    m = f == k
                    if not m.any():
                        continue
                    g = T((geo[m] - sv.geo_mu) / sv.geo_sd); mo = T(M.monitors(part[m], feats, sv.monitors) - sv.mon_mu); sa = T(sta[m] / sv.state_mu)
                    tot = lambda g_, m_, s_: (sum(sv.model.parts(g_, m_, s_))[:, LOW].sum(1)).double().cpu().numpy()   # noqa: E731
                    p0[m] += tot(g, mo, sa) / len(SEEDS)
                    for j, v in enumerate(variants):
                        if v in GEO_SWAP:
                            c = GEO_SWAP[v]; g2 = g.clone()
                            ref = {"sun_ang": med[v] / 180.0, "sunshine": med[v]}[v]
                            g2[:, c] = float((ref - sv.geo_mu[c]) / sv.geo_sd[c])
                            pv[m, j] += tot(g2, mo, sa) / len(SEEDS)
                        elif v in mons:
                            m2 = mo.clone(); m2[:, mons.index(v)] = 0.0
                            pv[m, j] += tot(g, m2, sa) / len(SEEDS)
                        else:
                            s2 = sa.clone(); s2[:, state_names.index(v[6:])] = 0.0
                            pv[m, j] += tot(g, mo, s2) / len(SEEDS)
                ok = np.isfinite(p0) & np.isfinite(pv).all(1)
                np.add.at(P0, o[ok], (p0 * lv)[ok]); np.add.at(S0, o[ok], yy[ok])
                for j in range(len(variants)):
                    np.add.at(PV[:, j], o[ok], (pv[:, j] * lv)[ok])
                print(f"  rows {i + len(r)} of {len(rows)}", flush=True)
        np.savez_compressed(cache, p0=P0, pv=PV, s0=S0, start=start, variants=np.array(variants))

    ok = (P0 > 0) & (PV > 0).all(1)
    level = 100 * (S0 / np.where(ok, P0, np.nan) - 1)
    E = 100 * np.log(np.where(ok, P0, np.nan)[:, None] / np.where(PV > 0, PV, np.nan))
    direct = np.array([card["trees"][o] for o in names])
    product = np.array([card["product"].get(o, np.nan) for o in names])
    tree = np.array([card_t["trees"].get(o, np.nan) for o in names])
    order = np.argsort(start)
    batch = np.empty(n_obs, int); batch[order] = np.cumsum(np.r_[0, np.diff(start[order]) > 86400.0])
    out = {"thresholds": {"named": NAMED, "contributes": CONTRIBUTES, "sigmas": SIGMAS, "too_small": TOO_SMALL, "control": CONTROL},
           "sample": {"observations": int(ok.sum()), "batches": int(batch.max() + 1), "variants": variants}}
    c = L.corr(level, direct)
    out["control_positive"] = {**c, "rms_difference": float(np.sqrt(np.nanmean((level - direct) ** 2))), "passed": bool(c["r"] is not None and c["r"] >= CONTROL)}
    print("control", out["control_positive"])
    if not out["control_positive"]["passed"]:
        (a.out / "readings.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
        print("the positive control failed: nothing else is read"); return

    big = np.bincount(batch)[batch] >= 3
    wsd = lambda v: float(np.sqrt((P.within(v[big & np.isfinite(v)], batch[big & np.isfinite(v)])[0] ** 2).sum() / max(P.within(v[big & np.isfinite(v)], batch[big & np.isfinite(v)])[1], 1)))  # noqa: E731
    mons = [v for v in variants if v not in GEO_SWAP and not v.startswith("state ")]
    cols = {v: j for j, v in enumerate(variants)}
    groups = {"Sun angle": ["sun_ang"], "sunshine": ["sunshine"], "monitors": mons, "dose states": [v for v in variants if v.startswith("state ")], "all": variants}
    targets = {"level of the direct output": direct, "level of the default product": product, "unified minus trees, direct output": direct - tree}
    out["effects_sd_inside_batches_percent"] = {v: wsd(E[:, cols[v]]) for v in variants}
    out["effects_sd_all_percent"] = {v: float(np.nanstd(E[:, cols[v]])) for v in variants}
    out["targets_sd_inside_batches_percent"] = {k: wsd(v) for k, v in targets.items()}
    out["shares"] = {tn: {gn: share(E[:, [cols[v] for v in g]], t, batch) for gn, g in groups.items()} for tn, t in targets.items()}
    out["sun_angle"] = {tn: {**slope(E[:, cols["sun_ang"]], t), "correlation": L.corr(E[:, cols["sun_ang"]], t, batch)} for tn, t in targets.items()}
    out["single"] = {v: {"with the direct output": L.corr(E[:, cols[v]], direct, batch), "with unified minus trees": L.corr(E[:, cols[v]], direct - tree, batch),
                         **{"slope_" + k: w for k, w in slope(E[:, cols[v]], direct).items()}} for v in variants}

    # planted controls: no relation left, minus the effect of one input added
    rng = np.random.default_rng(11)
    shuffled = direct[rng.permutation(n_obs)]
    planted = {}
    mid = mons[int(np.argsort([out["effects_sd_all_percent"][v] for v in mons])[len(mons) // 2])]
    for label, v, grp in (("Sun angle, read alone", "sun_ang", ["sun_ang"]), (f"one monitor ({mid}), read by the group of all monitors", mid, mons)):
        e = E[:, cols[v]]; okk = np.isfinite(e) & np.isfinite(shuffled)
        e = np.where(okk, e, np.nan)
        scale = 0.6 / max(float(np.nanstd(e)), 1e-9)                      # planted with a scatter of 0.6 %, the size looked for
        t = shuffled - scale * (e - np.nanmean(e))
        expected = float(np.nanvar(scale * e) / np.nanvar(t))
        s = share(E[:, [cols[w] for w in grp]], t, batch)
        sl = slope(scale * e, t)
        planted[label] = {"planted_share": expected, "recovered": s, **sl, "passed": bool(s["share"] is not None and abs(s["share"] - expected) <= 0.1 and abs(sl["slope"] + 1) <= 0.2)}
    out["control_planted"] = planted
    es = out["effects_sd_inside_batches_percent"]["sun_ang"]
    pr = out["shares"]["level of the default product"]
    out["verdict"] = {"sun_angle_too_small": bool(es < TOO_SMALL), "sun_angle_named": bool(pr["Sun angle"].get("named") and out["sun_angle"]["level of the default product"]["slope"] < 0),
                      "named": [g for g, s in pr.items() if s.get("named")], "contributes": [g for g, s in pr.items() if s.get("contributes")],
                      "planted_controls_passed": bool(all(p["passed"] for p in planted.values()))}
    for tn in targets:
        print(tn, {g: (round(s["share"], 3), round(s["error"], 3)) for g, s in out["shares"][tn].items() if s["share"] is not None})
    print("sun angle", json.dumps(out["sun_angle"])[:600])
    print("effects sd inside batches", {k: round(v, 3) for k, v in out["effects_sd_inside_batches_percent"].items()})
    print("planted", json.dumps(planted)[:900])
    print("verdict", out["verdict"])
    (a.out / "readings.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    BLUE, ORANGE, GREEN, GREY = "#0B5CAD", "#D97706", "#15803D", "#6B7280"
    zh = {"Sun angle": "太阳角", "sunshine": "日照", "monitors": "全部监测量", "dose states": "剂量状态量", "all": "以上全部"}
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.4), gridspec_kw={"wspace": 0.3, "width_ratios": [1.25, 1]})
    q = ax[0]; ks = list(zh); yy = np.arange(len(ks))[::-1]
    for dy, (tn, lab, col) in zip((0.26, 0.0, -0.26), (("level of the direct output", "统一模型的直接输出", BLUE), ("level of the default product", "默认产品", ORANGE),
                                                       ("unified minus trees, direct output", "统一模型减树模型", GREEN))):
        e = out["shares"][tn]
        q.barh(yy + dy, [100 * (e[k]["share"] or 0) for k in ks], xerr=[100 * (e[k]["error"] or 0) for k in ks], height=0.24, color=col, label=lab, error_kw={"lw": 1, "ecolor": "#1F2937"})
    q.axvline(100 * NAMED, color="#DC2626", lw=1, ls="--"); q.axvline(100 * CONTRIBUTES, color="#DC2626", lw=1, ls=":"); q.axvline(0, color=GREY, lw=0.8)
    q.set_yticks(yy, [zh[k] for k in ks]); q.set_xlabel("交叉验证下能解释的方差份额 (%)")
    q.set_title("(a) 模型各输入对预言水平的作用能解释多少偏移（虚线：10% 和 30%）", fontsize=10.5, loc="left"); q.legend(fontsize=8.5, loc="upper right")
    q = ax[1]; e = E[:, cols["sun_ang"]]
    q.scatter(e - np.nanmean(e), direct, s=7, color=BLUE, alpha=0.6, lw=0)
    sl = out["sun_angle"]["level of the direct output"]
    q.set_xlabel("太阳角对这次观测预言水平的作用 (%)"); q.set_ylabel("直接输出的水平偏差 (%)")
    q.set_title(f"(b) 太阳角：斜率 {sl['slope']:+.2f} ± {sl['error']:.2f}（虚假时应为 −1）", fontsize=10.5, loc="left")
    for q in ax:
        q.grid(color="#E5E7EB", lw=0.6); q.set_axisbelow(True)
        for side in ("top", "right"):
            q.spines[side].set_visible(False)
    fig.savefig(a.out / "level_inputs.png", dpi=170, bbox_inches="tight"); plt.close(fig)
    print("written", a.out / "readings.json")


if __name__ == "__main__":
    main()
