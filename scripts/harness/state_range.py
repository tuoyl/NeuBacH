"""Where a period sits in the range of the model's activation states: is a forward period an extrapolation? (H18 b)

    python -I scripts/harness/state_range.py [--states D:/NeuBacH/m2_forward/states_launch_2025.npz] [--fit-end 2025-03-01]
                                             [--until 2025-09-01] [--out out/harness/state-range.json] [--figure out/harness/state-range.png]

The activation states of the unified model are the dose rate of the particle monitor (continuous housekeeping from the
launch on; no detector counts, no observation) through first-order filters of 0.6 h to 1 y. The script averages every
state over calendar months and asks, for every month after the end of the fit, how far its combination of states lies
from the months of the fit: the distance to the nearest fitted month in the standardised logarithms of the states,
against the same distance of every fitted month to its nearest other fitted month (leaving out the two neighbours in
time, which are close by construction). A month beyond the 99 % quantile of that reference is an extrapolation in
the states even when every single state is inside its own range. Reads housekeeping only.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

EPOCH = pd.Timestamp("2012-01-01")
SLOW = ("19d", "86d", "1y")


def monthly(path):
    z = np.load(path)
    names = [str(n) for n in z["names"]]
    when = EPOCH + pd.to_timedelta(z["time"], unit="s")
    d = pd.DataFrame({n: z[f"s_{n}"] for n in names} | {"dose": z["dose"].astype(float), "known": z["known"].astype(float)}, index=when)
    m = d.resample("MS").mean()
    return m[m.known > 0.5], names


def distances(m, names, fit_end):
    x = np.log(m[names].clip(lower=1e-12).to_numpy(float))
    fit = (m.index < fit_end)
    mu, sd = x[fit].mean(0), x[fit].std(0)
    u = (x - mu) / sd
    k = np.flatnonzero(fit)
    out = np.full(len(m), np.nan)
    for i in range(len(m)):
        others = k[np.abs(k - i) > 1] if fit[i] else k
        out[i] = np.sqrt(((u[others] - u[i]) ** 2).sum(1)).min()
    return out, fit


def figure(m, names, dist, fit, until, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Microsoft YaHei"
    plt.rcParams["axes.unicode_minus"] = False
    ink, muted, grid, blue = "#1f2430", "#6b7280", "#e5e7eb", "#2563eb"
    after = ~fit & (m.index < until)
    fig, ax = plt.subplots(1, 3, figsize=(18, 5.2), gridspec_kw={"width_ratios": [1.5, 1, 1]})
    a = ax[0]
    for n, c in (("19h", "#9ca3af"), ("19d", "#4b5563"), ("86d", "#c2410c"), ("1y", "#7c3aed")):
        a.plot(m.index, m[n] / m[n][fit].mean(), color=c, lw=1.8, label=f"时间常数 {n}")
    a.axvspan(m.index[after][0], m.index[after][-1] + pd.offsets.MonthEnd(1), color=blue, alpha=0.08, lw=0)
    a.set_title("剂量历史经各时间常数滤波后的状态量（月平均，除以拟合期的平均）", loc="left", fontsize=12, color=ink)
    a.legend(frameon=False, fontsize=10, ncol=4, loc="upper center")
    a.set_ylabel("相对值", color=muted)
    a = ax[1]
    a.scatter(m["1y"][fit], m["19d"][fit] / m["1y"][fit], s=22, color="#9ca3af", label="拟合期内的月份")
    a.scatter(m["1y"][after], m["19d"][after] / m["1y"][after], s=60, marker="s", color=blue, label="拟合之后的半年")
    for t, xx, yy in zip(m.index[after], m["1y"][after], (m["19d"] / m["1y"])[after]):
        a.annotate(t.strftime("%m"), (xx, yy), textcoords="offset points", xytext=(6, 4), fontsize=9, color=blue)
    a.set_xlabel("一年时间常数的状态量（长寿命活化的量度）", color=muted)
    a.set_ylabel("19 天状态量 / 一年状态量", color=muted)
    a.set_title("快慢状态量之比：拟合之后的半年在拟合期的范围之外吗", loc="left", fontsize=12, color=ink)
    a.legend(frameon=False, fontsize=10)
    a = ax[2]
    a.plot(m.index[fit], dist[fit], color="#9ca3af", lw=1.2, marker="o", ms=3, label="拟合期内的月份（到最近的其他月份）")
    a.plot(m.index[after], dist[after], color=blue, lw=0, marker="s", ms=8, label="拟合之后的半年（到最近的拟合月份）")
    a.axhline(np.nanquantile(dist[fit], 0.99), color=ink, lw=0.9, ls="--")
    a.set_title("状态量组合到拟合期的距离（标准化的对数；虚线是拟合期的 99 % 分位）", loc="left", fontsize=12, color=ink)
    a.legend(frameon=False, fontsize=9.5)
    for a in ax:
        a.grid(color=grid, lw=0.8)
        a.set_axisbelow(True)
        a.tick_params(colors=muted)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", type=Path, default=Path("D:/NeuBacH/m2_forward/states_launch_2025.npz"))
    ap.add_argument("--fit-end", default="2025-03-01")
    ap.add_argument("--until", default="2025-09-01")
    ap.add_argument("--out", type=Path, default=Path("out/harness/state-range.json"))
    ap.add_argument("--figure", type=Path, default=Path("out/harness/state-range.png"))
    args = ap.parse_args()
    fit_end, until = pd.Timestamp(args.fit_end), pd.Timestamp(args.until)
    m, names = monthly(args.states)
    m = m[m.index < until]
    m["19d/1y"], m["86d/1y"], m["19h/86d"] = m["19d"] / m["1y"], m["86d"] / m["1y"], m["19h"] / m["86d"]
    dist, fit = distances(m, names, fit_end)
    q99, q50 = float(np.nanquantile(dist[fit], 0.99)), float(np.nanquantile(dist[fit], 0.5))
    rows = {}
    print(f"months of the fit: {int(fit.sum())}; reference distance: median {q50:.2f}, 99 % quantile {q99:.2f}")
    print(f"{'month':9s}{'distance':>9s}" + "".join(f"{c:>10s}" for c in (*names, "19d/1y", "86d/1y")) + "   (states and ratios as quantiles of the fitted months)")
    for i in np.flatnonzero(~fit):
        t = m.index[i]
        q = {c: float((m[c][fit] < m[c].iloc[i]).mean()) for c in (*names, "19d/1y", "86d/1y", "19h/86d")}
        rows[t.strftime("%Y-%m")] = {"distance": float(dist[i]), "beyond_q99": bool(dist[i] > q99), "quantile_in_fit": q,
                                     "relative_to_fit_mean": {c: float(m[c].iloc[i] / m[c][fit].mean()) for c in names}}
        print(f"{t.strftime('%Y-%m'):9s}{dist[i]:9.2f}" + "".join(f"{q[c]:10.3f}" for c in (*names, "19d/1y", "86d/1y")))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"states": str(args.states), "fit_end": args.fit_end, "fitted_months": int(fit.sum()),
                                    "reference": {"median": q50, "q99": q99}, "months": rows}, indent=1), encoding="utf-8")
    figure(m, names, dist, fit, until, args.figure)
    print("written", args.out, args.figure)


if __name__ == "__main__":
    main()
