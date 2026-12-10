"""Readings on a forward period against the last months of the fit: what in the model is off? (H18, section 4)

    python -I scripts/harness/raise_readings.py <cache of the period> [--reference <cache> --reference-from 2024-11-01 --reference-until 2025-03-01]
                                                [--model E:/NeuBacH/m2_allm1/fits/all/model.pt] [--out <json>] [--figure <png>]

Applies one fitted structured model to the arrays of a cache (scripts/m2/cache.py --all, with the states of the fit)
and compares observed and predicted counts of the official good time, per band:

  1. against the time since the SAA (< 20 min, 20-60 min, 1-3 h, > 3 h)
  2. month by month
  3. against the cut-off rigidity (three classes with equal seconds)
  4. bin by bin (the 39 spectral bins)
  5. term by term: the predicted rate split into the prompt part, every activation state and the constant, in the period
     and in the reference months (the end of the fit), next to the change of the observed rate.
  6. the factor each group of terms (prompt part; activation states; constant) needs to fit the counts of every second:
     the prompt part follows the orbit within minutes, the states do not. Added after 1 to 5 had been read.
  7. the prompt part monitor by monitor: the change of every monitor times its exponent. Added with 6.

The residual is observed over predicted minus one, in per cent; errors by bootstrap over the observations. The readings
and what each mechanism predicts for them were written down before the data of 2025-03 to 08 were opened
(docs/experiments/h18-forward-above-73.md, section 4). Development data only.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from neubach.models import structured as M2

EPOCH = pd.Timestamp("2012-01-01")
BANDS = {"27-64": slice(0, 13), "64-73": slice(13, 16), "73-102": slice(16, 21), "102-154": slice(21, 30), "154-258": slice(30, 39)}
SAA = ((0, 1200, "< 20 min"), (1200, 3600, "20-60 min"), (3600, 10800, "1-3 h"), (10800, np.inf, "> 3 h"))


def parts(saved: M2.Saved, x, names, states, step=200000):
    """Predicted rate per second of live time: prompt [row, bin], every state [row, state, bin], constant [row, bin]."""
    n, k = len(x), len(saved.state_mu)
    prompt, const, act = np.empty((n, M2.N), np.float32), np.empty((n, M2.N), np.float32), np.empty((n, k, M2.N), np.float32)
    mon, geo = np.empty((n, len(saved.monitors)), np.float32), np.empty((n, M2.N), np.float32)   # monitors as the prompt part takes them; f(geometry)
    T = lambda v: torch.as_tensor(v, dtype=torch.float32, device=saved.dev)   # noqa: E731
    w = torch.nn.functional.softplus(saved.model.w)
    with torch.no_grad():
        for a in range(0, n, step):
            part = np.asarray(x[a:a + step])
            g = (M2.geometry(part[:, [names.index(c) for c in M2.GEO]], M2.GEO) - saved.geo_mu) / saved.geo_sd
            m = M2.monitors(part, names, saved.monitors) - saved.mon_mu
            st = np.asarray(states[a:a + step], np.float32) / saved.state_mu
            p, _, c = saved.model.parts(T(g), T(m), T(st))
            prompt[a:a + step], const[a:a + step] = p.cpu().numpy(), c.cpu().numpy()
            act[a:a + step] = (T(st)[:, :, None] * w[None, :, :]).cpu().numpy()
            mm = T(m)
            if saved.model.v is not None:                               # as Model.parts: the monitor without its own activation
                own = mm[:, saved.model.act_mon]
                left = torch.clamp(1.0 - (T(st) @ torch.nn.functional.softplus(saved.model.v)) * torch.exp(-own), min=0.05)
                mm = mm.index_copy(1, saved.model.act_mon, own + torch.log(left))
            mon[a:a + step], geo[a:a + step] = mm.cpu().numpy(), saved.model.net(T(g)).cpu().numpy()
    return prompt, act, const, mon, geo


def load(cache: Path, saved, t0=None, t1=None):
    names = json.load(open(cache / "names.json"))
    meta = pd.read_parquet(cache / "meta.parquet")
    keep = meta.mask_good.to_numpy(bool).copy()
    for c in ("box_fault", "frozen"):
        if c in meta:
            keep &= ~meta[c].to_numpy(bool)
    if t0 is not None:
        keep &= (meta.time.to_numpy() >= t0) & (meta.time.to_numpy() < t1)
    rows = np.flatnonzero(keep)
    x = np.load(cache / "x.npy", mmap_mode="r")[rows]
    st = np.load(cache / "states.npy", mmap_mode="r")[rows]
    y = np.load(cache / "y.npy", mmap_mode="r")[rows].astype(np.float32)
    meta = meta.iloc[rows].reset_index(drop=True)
    prompt, act, const, mon, geo = parts(saved, x, names["features"], st)
    raw = M2.monitors(np.asarray(x), names["features"], saved.monitors)
    live = meta.live.to_numpy(np.float32)[:, None]
    total = prompt + act.sum(1) + const
    ok = np.isfinite(total).all(1) & (y >= 0).all(1)
    f = names["features"]
    d = {"obsid": meta.obsid.astype(str).to_numpy()[ok], "time": meta.time.to_numpy(float)[ok], "live": live[ok, 0], "y": y[ok], "pred": (total * live)[ok],
         "prompt": (prompt * live)[ok], "act": (act * live[:, None])[ok], "const": (const * live)[ok],
         "t_saa": np.asarray(x[:, f.index("t_saa")], float)[ok], "cor": np.asarray(x[:, f.index("cor")], float)[ok], "states": names["states"], "mon": mon[ok], "raw": raw[ok], "geo": geo[ok]}
    print(f"{cache}: {int(keep.sum())} seconds of good time, {int(ok.sum())} with a prediction, {len(set(d['obsid']))} observations")
    return d


def residual(d, group, labels, rng, n_boot=300, bands=BANDS, bins=False):
    """Residual in per cent per class of ``group`` (integers; -1: left out) and band, with bootstrap errors over observations."""
    obs, idx = np.unique(d["obsid"], return_inverse=True)
    out = {}
    for g, label in enumerate(labels):
        m = group == g
        o, p = np.zeros((len(obs), M2.N)), np.zeros((len(obs), M2.N))
        np.add.at(o, idx[m], d["y"][m]), np.add.at(p, idx[m], d["pred"][m])
        use = p.sum(1) > 0
        o, p = o[use], p[use]
        cols = {str(i): slice(i, i + 1) for i in range(M2.N)} if bins else bands
        row = {"seconds": int(m.sum()), "observations": int(use.sum())}
        draws = rng.integers(0, len(o), (n_boot, len(o))) if len(o) else np.zeros((0, 0), int)
        for b, s in cols.items():
            ob, pb = o[:, s].sum(1), p[:, s].sum(1)
            v = 100 * (ob.sum() / pb.sum() - 1) if len(o) else float("nan")
            se = float((100 * (ob[draws].sum(1) / pb[draws].sum(1) - 1)).std()) if len(o) > 1 else float("nan")
            row[b] = [float(v), se]
        out[label] = row
    return out


def terms(d):
    """Mean rate per band (counts per second of live time): observed, predicted and every term."""
    live = d["live"].sum()
    out = {}
    for b, s in BANDS.items():
        row = {"observed": float(d["y"][:, s].sum() / live), "predicted": float(d["pred"][:, s].sum() / live), "prompt": float(d["prompt"][:, s].sum() / live),
               "const": float(d["const"][:, s].sum() / live)}
        for k, name in enumerate(d["states"]):
            row[f"state {name}"] = float(d["act"][:, k, s].sum() / live)
        out[b] = row
    return out


def scales(d, rng, groups, n_boot=300):
    """The factor each group of terms needs to fit the observed counts, per band: weighted least squares of the counts
    of every second on the predicted counts of the groups (weights 1 / predicted: Poisson), errors by bootstrap over
    the observations. The prompt part follows the orbit within minutes, the activation states do not: a term that is
    off shows as a factor away from one. ``groups``: {name: function of d and the band's slice giving counts per second}."""
    obs, idx = np.unique(d["obsid"], return_inverse=True)
    out = {}
    for b, s in BANDS.items():
        X = np.column_stack([f(d, s) for f in groups.values()]).astype(np.float64)
        y, w = d["y"][:, s].sum(1).astype(np.float64), 1.0 / np.maximum(d["pred"][:, s].sum(1), 1e-6)
        A, v = np.zeros((len(obs), X.shape[1], X.shape[1])), np.zeros((len(obs), X.shape[1]))
        np.add.at(A, idx, X[:, :, None] * X[:, None, :] * w[:, None, None])
        np.add.at(v, idx, X * (y * w)[:, None])
        k = np.linalg.solve(A.sum(0), v.sum(0))
        draws = rng.integers(0, len(obs), (n_boot, len(obs)))
        boot = np.array([np.linalg.solve(A[i].sum(0), v[i].sum(0)) for i in draws])
        out[b] = {name: [float(k[j]), float(boot[:, j].std())] for j, name in enumerate(groups)}
        out[b]["share"] = {name: float(X[:, j].sum() / X.sum()) for j, name in enumerate(groups)}
    return out


def show(title, table, cols):
    print(f"\n{title}")
    print(f"{'':12s}" + "".join(f"{c:>16s}" for c in cols) + "   seconds  obs")
    for label, row in table.items():
        print(f"{label:12s}" + "".join(f"{row[c][0]:+9.2f} {row[c][1]:5.2f} " for c in cols) + f"{row['seconds']:9d} {row['observations']:4d}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("cache", type=Path)
    ap.add_argument("--reference", type=Path, default=Path("E:/NeuBacH/inputs_v1/cache_all_lcs2"))
    ap.add_argument("--reference-from", default="2024-11-01")
    ap.add_argument("--reference-until", default="2025-03-01")
    ap.add_argument("--model", type=Path, default=Path("E:/NeuBacH/m2_allm1/fits/all/model.pt"))
    ap.add_argument("--out", type=Path, default=Path("out/harness/raise-readings.json"))
    ap.add_argument("--figure", type=Path, default=Path("out/harness/raise-readings.png"))
    args = ap.parse_args()
    rng, saved = np.random.default_rng(3), M2.Saved(args.model)
    sec = lambda day: (pd.Timestamp(day) - EPOCH).total_seconds()   # noqa: E731
    per = load(args.cache, saved)
    ref = load(args.reference, saved, sec(args.reference_from), sec(args.reference_until))
    cols = list(BANDS)
    out = {"model": str(args.model), "period": str(args.cache), "reference": [str(args.reference), args.reference_from, args.reference_until], "unit": "per cent"}

    out["all"] = {"period": residual(per, np.zeros(len(per["time"]), int), ["all"], rng), "reference": residual(ref, np.zeros(len(ref["time"]), int), ["all"], rng)}
    show("0. all good time", {"period": out["all"]["period"]["all"], "reference": out["all"]["reference"]["all"]}, cols)

    def saa(d):
        g = np.full(len(d["time"]), -1)
        for k, (a, b, _) in enumerate(SAA):
            g[(d["t_saa"] >= a) & (d["t_saa"] < b)] = k
        return g
    labels = [s[2] for s in SAA]
    out["saa"] = {"period": residual(per, saa(per), labels, rng), "reference": residual(ref, saa(ref), labels, rng)}
    show("1. against the time since the SAA: the period", out["saa"]["period"], cols)
    show("   the reference months", out["saa"]["reference"], cols)

    when = EPOCH + pd.to_timedelta(per["time"], unit="s")
    months = sorted(set(when.strftime("%Y-%m")))
    out["month"] = residual(per, np.searchsorted(months, when.strftime("%Y-%m")), months, rng)
    show("2. month by month", out["month"], cols)
    whenr = EPOCH + pd.to_timedelta(ref["time"], unit="s")
    monthsr = sorted(set(whenr.strftime("%Y-%m")))
    out["month_reference"] = residual(ref, np.searchsorted(monthsr, whenr.strftime("%Y-%m")), monthsr, rng)
    show("   the reference months", out["month_reference"], cols)

    edges = np.quantile(per["cor"], [1 / 3, 2 / 3])
    cl = [f"cor < {edges[0]:.1f}", f"{edges[0]:.1f}-{edges[1]:.1f}", f"cor > {edges[1]:.1f}"]
    out["cor"] = {"edges": edges.tolist(), "period": residual(per, np.searchsorted(edges, per["cor"]), cl, rng),
                  "reference": residual(ref, np.searchsorted(edges, ref["cor"]), cl, rng)}
    show("3. against the cut-off rigidity (GV): the period", out["cor"]["period"], cols)
    show("   the reference months", out["cor"]["reference"], cols)

    out["bins"] = {"period": residual(per, np.zeros(len(per["time"]), int), ["all"], rng, bins=True)["all"],
                   "reference": residual(ref, np.zeros(len(ref["time"]), int), ["all"], rng, bins=True)["all"]}
    print("\n4. bin by bin (period): " + " ".join(f"{out['bins']['period'][str(i)][0]:+.1f}" for i in range(M2.N)))
    print("   reference:           " + " ".join(f"{out['bins']['reference'][str(i)][0]:+.1f}" for i in range(M2.N)))

    tp, tr = terms(per), terms(ref)
    out["terms"] = {"period": tp, "reference": tr}
    print("\n5. term by term: change from the reference months to the period, in per cent of the predicted rate of the reference")
    keys = ["prompt"] + [f"state {n}" for n in per["states"]] + ["const"]
    print(f"{'':10s}{'observed':>10s}{'predicted':>10s}" + "".join(f"{k.replace('state ', 's '):>9s}" for k in keys) + "   | share of the prediction in the period: prompt, states, const")
    for b in BANDS:
        base = tr[b]["predicted"]
        act = sum(tp[b][k] for k in keys[1:-1])
        print(f"{b:10s}{100 * (tp[b]['observed'] / tr[b]['observed'] - 1):+10.2f}{100 * (tp[b]['predicted'] / base - 1):+10.2f}"
              + "".join(f"{100 * (tp[b][k] - tr[b][k]) / base:+9.2f}" for k in keys)
              + f"   | {tp[b]['prompt'] / tp[b]['predicted']:.2f} {act / tp[b]['predicted']:.2f} {tp[b]['const'] / tp[b]['predicted']:.2f}")
    # 6. added after the readings 1 to 5 were seen (they left the prompt part and the slower states): which term is off?
    two = {"prompt": lambda d, s: d["prompt"][:, s].sum(1), "rest": lambda d, s: d["act"][:, :, s].sum((1, 2)) + d["const"][:, s].sum(1)}
    three = {"prompt": two["prompt"], "states to 19 d": lambda d, s: d["act"][:, :5, s].sum((1, 2)),
             "slow and constant": lambda d, s: d["act"][:, 5:, s].sum((1, 2)) + d["const"][:, s].sum(1)}
    out["scales"] = {"two": {"period": scales(per, rng, two), "reference": scales(ref, rng, two)},
                     "three": {"period": scales(per, rng, three), "reference": scales(ref, rng, three)}}
    for kind, groups in (("two", two), ("three", three)):
        print()
        print(f"6. the factor each group of terms needs ({kind} groups): period | reference months")
        for b in BANDS:
            r = out["scales"][kind]
            print(f"{b:10s}" + "  ".join(f"{g}: {r['period'][b][g][0]:.3f} +/- {r['period'][b][g][1]:.3f} (share {r['period'][b]['share'][g]:.2f})" for g in groups)
                  + "   |   " + "  ".join(f"{r['reference'][b][g][0]:.3f} +/- {r['reference'][b][g][1]:.3f}" for g in groups))
    # 7. added with 6: the prompt part monitor by monitor. ln(prompt) = f(geometry) + sum gamma * ln(monitor without its
    # own activation); the change of each mean from the reference months to the period times gamma, averaged over the band
    gamma = saved.model.gamma.detach().cpu().numpy()
    dm, draw = per["mon"].mean(0) - ref["mon"].mean(0), per["raw"].mean(0) - ref["raw"].mean(0)
    dgeo = per["geo"].mean(0) - ref["geo"].mean(0)
    out["monitors"] = {"change_of_log_rate": dict(zip(saved.monitors, draw.astype(float))), "change_as_taken": dict(zip(saved.monitors, dm.astype(float))),
                       "geometry": {b: float(100 * dgeo[s].mean()) for b, s in BANDS.items()},
                       "contribution": {b: {m: float(100 * gamma[j, s].mean() * dm[j]) for j, m in enumerate(saved.monitors)} for b, s in BANDS.items()}}
    print()
    print("7. the prompt part monitor by monitor: change of the mean log rate (raw, and without its own activation) in per cent, and what it adds to ln(prompt) per band")
    print(f"{'':20s}{'raw':>8s}{'taken':>8s}" + "".join(f"{b:>10s}" for b in BANDS))
    order = np.argsort(-np.abs(gamma[:, BANDS['154-258']].mean(1) * dm))
    for j in order:
        print(f"{saved.monitors[j]:20s}{100 * draw[j]:+8.1f}{100 * dm[j]:+8.1f}" + "".join(f"{100 * gamma[j, s].mean() * dm[j]:+10.2f}" for s in BANDS.values()))
    print(f"{'all monitors':36s}" + "".join(f"{100 * (gamma[:, s].mean(1) * dm).sum():+10.2f}" for s in BANDS.values()))
    print(f"{'f(geometry)':36s}" + "".join(f"{100 * dgeo[s].mean():+10.2f}" for s in BANDS.values()))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1), encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Microsoft YaHei"
    plt.rcParams["axes.unicode_minus"] = False
    ink, muted, grid = "#1f2430", "#6b7280", "#e5e7eb"
    colour = {"27-64": "#9ca3af", "64-73": "#4b5563", "73-102": "#60a5fa", "102-154": "#2563eb", "154-258": "#1e3a8a"}
    fig, ax = plt.subplots(1, 4, figsize=(20, 5), gridspec_kw={"width_ratios": [1, 1.1, 1, 1.5]})
    for a, (key, title, xl) in zip(ax[:3], (("saa", "按离开 SAA 的时间", ["<20 分", "20–60 分", "1–3 时", ">3 时"]), ("month", "按月", None), ("cor", "按截止刚度（三等分）", ["低", "中", "高"]))):
        t = out[key]["period"] if key != "month" else out[key]
        lab = list(t)
        for j, b in enumerate(BANDS):
            v = np.array([t[k][b] for k in lab])
            a.errorbar(np.arange(len(lab)) + 0.07 * (j - 2), v[:, 0], v[:, 1], fmt="o-", color=colour[b], ms=5, lw=1.4, capsize=2, label=f"{b} keV")
        a.axhline(0, color=ink, lw=0.9)
        a.set_xticks(range(len(lab)), xl or [m[5:] + " 月" for m in lab])
        a.set_title(title, loc="left", fontsize=12.5, color=ink)
    ax[0].set_ylabel("残差：观测 / 预言 − 1（%）", color=muted)
    ax[0].legend(frameon=False, fontsize=9.5)
    a = ax[3]
    kev = np.array(json.load(open(args.model.parent / "log.json"))["kev"]) if (args.model.parent / "log.json").exists() else np.arange(M2.N)
    for key, c, lab in (("reference", "#9ca3af", "拟合的最后四个月（2024-11 到 2025-02）"), ("period", "#2563eb", "拟合之后的半年（2025-03 到 08）")):
        v = np.array([out["bins"][key][str(i)] for i in range(M2.N)])
        a.errorbar(kev[:M2.N], v[:, 0], v[:, 1], fmt="o-", color=c, ms=4, lw=1.3, capsize=2, label=lab)
    a.axhline(0, color=ink, lw=0.9)
    a.set_xlabel("能量（keV）", color=muted)
    a.set_title("逐能道的残差谱", loc="left", fontsize=12.5, color=ink)
    a.legend(frameon=False, fontsize=9.5)
    for a in ax:
        a.grid(color=grid, lw=0.8)
        a.set_axisbelow(True)
        a.tick_params(colors=muted)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
    fig.suptitle("抬轨之后的半年：统一模型直接输出的残差（官方好时间）", x=0.01, ha="left", fontsize=14, color=ink)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(args.figure, dpi=150)
    print("written", args.out, args.figure)


if __name__ == "__main__":
    main()
