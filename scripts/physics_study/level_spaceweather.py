"""Does space weather explain the level offset of an observation (line L9, a diagnosis: no card, no fit of the model).

    python -I scripts/physics_study/level_spaceweather.py [--run D:/NeuBacH/runs/0052-unified-against-trees]
                                                          [--indices D:/NeuBacH/spaceweather] [--out out/harness/level_spaceweather]

The level of an observation on blank sky is off by one common direction over the 39 bins, constant inside an observation,
with a memory of hours to days; nothing source-free on disk explains it (level_offset.py, 2026-12-10). The reading left:
a state the satellite's own monitors do not see. The model takes the cutoff rigidity from a static field; in a geomagnetic
disturbance the true cutoff falls and more primaries arrive, and the flux of galactic cosmic rays itself moves by a few
percent over days (Forbush decreases, the 27-day recurrence). Both are independent of the target and public.

Against it, known before the run: the blind detector should feel the same and hardly shares the offset (r about 0.1).

Indices (public, downloaded 2026-12-10 with the user's yes, kept outside the repository):
  gfz/Kp_ap_Ap_SN_F107_since_1932.txt   GFZ Potsdam: Kp and ap every 3 h, daily Ap, sunspot number, F10.7
  omni/omni2_<year>.dat                 NASA OMNI2, hourly: Dst (word 41), Kp x 10 (39), ap (50), F10.7 (51)
  nmdb_oulu/oulu_hourly_<year>.html     NMDB NEST, Oulu neutron monitor, hourly, corrected for pressure and efficiency

Per observation every index is the mean over the stretches of good time (weights: seconds) of its value at the hour of
the stretch, or of its history before that hour. Groups of regressors:

  geomagnetic, now       Dst, Kp, ap at the hour
  geomagnetic, history   Dst mean of the last 6, 24, 72 h; lowest Dst of the last 72 h; highest Kp of the last 24, 72 h; ap mean of 24 h
  cosmic rays            Oulu at the hour and mean of the last 24 h, both against its running mean of 27 days; that mean against one year
  solar                  F10.7 and sunspot number of the day; F10.7 against its mean of 27 days
  all                    the four together

What is read: the share of the variance of the amplitude a(obs) each group explains out of fold (folds of whole batches,
ridge; cv_share of level_offset.py), for the direct output and for the level of 26-100 keV of the default product; the
plain correlations with their errors (batches resampled).

Thresholds, written before the script was run on the data:
  PROMISING    as in level_offset.py: a group is a handle worth a card at an out-of-fold share of 0.30 or more
  CONTRIBUTES  the mechanism is real but not the main part at a share of 0.10 or more that is also 3 of its errors from zero
  below both   space weather as these indices give it is not the cause of the offset

A clue without a threshold: a fall of the cutoff matters where the cutoff is low, so if the mechanism holds the amplitude
of stretches at low rigidity follows Dst more than that of stretches at high rigidity.
"""

from __future__ import annotations

import argparse
import calendar
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import level_offset as L  # noqa: E402

PROMISING, CONTRIBUTES, SIGMAS = 0.30, 0.10, 3.0
MET0 = calendar.timegm((2012, 1, 1, 0, 0, 0))            # the zero of the mission time, s of Unix time
H0, H1 = (calendar.timegm((2016, 1, 1, 0, 0, 0)) - MET0) // 3600, (calendar.timegm((2026, 1, 1, 0, 0, 0)) - MET0) // 3600
NH = H1 - H0                                            # hourly grid of 2016 .. 2025 in hours of mission time


def hour_of(y, m, d, h=0) -> int:
    return (calendar.timegm((int(y), int(m), int(d), int(h), 0, 0)) - MET0) // 3600 - H0


def read_omni(d: Path) -> dict:
    out = {k: np.full(NH, np.nan) for k in ("dst", "kp", "ap", "f107")}
    for f in sorted(d.glob("omni2_*.dat")):
        for line in f.read_text(encoding="ascii", errors="replace").splitlines():
            w = line.split()
            if len(w) < 51:
                continue
            i = (calendar.timegm((int(w[0]), 1, 1, 0, 0, 0)) - MET0) // 3600 - H0 + (int(w[1]) - 1) * 24 + int(w[2])
            if not 0 <= i < NH:
                continue
            for k, j, fill, scale in (("dst", 40, 99999, 1.0), ("kp", 38, 99, 0.1), ("ap", 49, 999, 1.0), ("f107", 50, 999.9, 1.0)):
                v = float(w[j])
                if abs(v) < fill:
                    out[k][i] = v * scale
    return out


def read_gfz(f: Path) -> dict:
    out = {k: np.full(NH, np.nan) for k in ("kp", "ap", "sn", "f107")}
    for line in f.read_text(encoding="ascii", errors="replace").splitlines():
        if line.startswith("#"):
            continue
        w = line.split()
        if len(w) < 27 or not 2016 <= int(w[0]) <= 2025:
            continue
        i0 = hour_of(w[0], w[1], w[2])
        for j in range(8):
            for k, v in (("kp", float(w[7 + j])), ("ap", float(w[15 + j]))):
                if v >= 0:
                    out[k][i0 + 3 * j:i0 + 3 * j + 3] = v
        for k, v in (("sn", float(w[24])), ("f107", float(w[26]))):
            if v >= 0:
                out[k][i0:i0 + 24] = v
    return out


def read_oulu(d: Path) -> np.ndarray:
    out = np.full(NH, np.nan)
    pat = re.compile(r"^(\d{4})-(\d\d)-(\d\d) (\d\d):00:00;\s*([-0-9.eE]+)\s*$")
    for f in sorted(d.glob("oulu_hourly_*.html")):
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            m = pat.match(line)
            if m:
                i = hour_of(*m.groups()[:4])
                if 0 <= i < NH and float(m.group(5)) > 0:
                    out[i] = float(m.group(5))
    return out


def trailing(x: np.ndarray, hours: int, how: str = "mean", least: float = 0.6) -> np.ndarray:
    """Per hour, the mean (lowest, highest) of the `hours` values that end with it; NaN with fewer than `least` of them."""
    ok = np.isfinite(x)
    if how == "mean":
        c, n = np.cumsum(np.r_[0.0, np.where(ok, x, 0.0)]), np.cumsum(np.r_[0, ok])
        i = np.arange(1, len(x) + 1); j = np.maximum(i - hours, 0)
        cnt = n[i] - n[j]
        return np.where(cnt >= least * hours, (c[i] - c[j]) / np.maximum(cnt, 1), np.nan)
    pad = np.r_[np.full(hours - 1, np.nan), x]
    win = np.lib.stride_tricks.sliding_window_view(pad, hours)
    with np.errstate(all="ignore"):
        r = np.nanmin(win, 1) if how == "min" else np.nanmax(win, 1)
    return np.where(np.isfinite(win).sum(1) >= least * hours, r, np.nan)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, default=Path("D:/NeuBacH/runs/0052-unified-against-trees"))
    ap.add_argument("--indices", type=Path, default=Path("D:/NeuBacH/spaceweather"))
    ap.add_argument("--stretches", type=Path, default=Path("out/harness/level_offset/stretches.npz"), help="the cache of level_offset.py")
    ap.add_argument("--out", type=Path, default=Path("out/harness/level_spaceweather"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------ the indices on the hourly grid
    om, gf, nm = read_omni(a.indices / "omni"), read_gfz(a.indices / "gfz" / "Kp_ap_Ap_SN_F107_since_1932.txt"), read_oulu(a.indices / "nmdb_oulu")
    kp = np.where(np.isfinite(gf["kp"]), gf["kp"], om["kp"]); apx = np.where(np.isfinite(gf["ap"]), gf["ap"], om["ap"])
    f107 = np.where(np.isfinite(gf["f107"]), gf["f107"], om["f107"])
    nm27, nm365 = trailing(nm, 27 * 24), trailing(nm, 365 * 24)
    series = {
        "dst": om["dst"], "kp": kp, "ap": apx,
        "dst_6h": trailing(om["dst"], 6), "dst_24h": trailing(om["dst"], 24), "dst_72h": trailing(om["dst"], 72), "dst_min_72h": trailing(om["dst"], 72, "min"),
        "kp_max_24h": trailing(kp, 24, "max"), "kp_max_72h": trailing(kp, 72, "max"), "ap_24h": trailing(apx, 24),
        "oulu_vs_27d": 100 * (nm / nm27 - 1), "oulu_24h_vs_27d": 100 * (trailing(nm, 24) / nm27 - 1), "oulu_27d_vs_1y": 100 * (nm27 / nm365 - 1),
        "f107": f107, "sunspots": gf["sn"], "f107_vs_27d": f107 - trailing(f107, 27 * 24)}
    groups = {"geomagnetic, now (Dst, Kp, ap)": ["dst", "kp", "ap"],
              "geomagnetic, history of 6 h to 3 days": ["dst_6h", "dst_24h", "dst_72h", "dst_min_72h", "kp_max_24h", "kp_max_72h", "ap_24h"],
              "cosmic rays (Oulu neutron monitor)": ["oulu_vs_27d", "oulu_24h_vs_27d", "oulu_27d_vs_1y"],
              "solar (F10.7, sunspot number)": ["f107", "sunspots", "f107_vs_27d"]}
    groups["all four"] = [c for v in groups.values() for c in v]
    cover = {k: float(np.isfinite(v[hour_of(2017, 7, 1):hour_of(2025, 9, 1)]).mean()) for k, v in series.items()}

    # ------------------------------------------------------------ the amplitude per observation, as level_offset.py makes it
    ids, card = L.observations(a.run)
    r = dict(np.load(a.stretches, allow_pickle=False))
    n_obs, ob = len(ids), r["obs"]
    so, po, sec = L.by_group(ob, n_obs, r["s"], r["p"], r["seconds"])
    oi = np.flatnonzero((sec > 500) & (po > 0).all(1))
    F, V = 100 * (so[oi] / po[oi] - 1), 1e4 * so[oi] / po[oi] ** 2
    u, share1, _ = L.first_direction(F, V)
    amp, amp_err = L.project(F, V, u)
    t_obs = (np.bincount(ob, r["tmean"] * r["seconds"], n_obs) / np.maximum(sec, 1))[oi]
    order = np.argsort(t_obs)
    batch = np.empty(len(oi), int); batch[order] = np.cumsum(np.r_[0, np.diff(t_obs[order]) > 86400.0])
    names = [ids[i] for i in oi]
    prod = np.array([card["product"].get(o, np.nan) for o in names])

    hs = np.clip((r["tmean"] // 3600).astype(int) - H0, 0, NH - 1)               # the hour of every stretch
    X = {}
    for k, v in series.items():
        val = v[hs]; okv = np.isfinite(val)
        num, den = np.bincount(ob, np.where(okv, val, 0.0) * r["seconds"], n_obs), np.bincount(ob, okv * r["seconds"], n_obs)
        X[k] = np.where(den[oi] >= 0.8 * sec[oi], num[oi] / np.maximum(den[oi], 1), np.nan)

    out = {"thresholds": {"promising": PROMISING, "contributes": CONTRIBUTES, "sigmas": SIGMAS},
           "sample": {"run": str(a.run), "observations": int(len(oi)), "batches": int(batch.max() + 1), "direction_share": share1,
                      "amplitude_sd": float(amp.std(ddof=1)), "amplitude_counting_error_median": float(np.median(amp_err)),
                      "product_observations": int(np.isfinite(prod).sum()), "product_level_sd": float(np.nanstd(prod, ddof=1))},
           "coverage_of_the_indices_2017-07_to_2025-08": cover,
           "indices_over_the_observations": {k: {"mean": float(np.nanmean(v)), "sd": float(np.nanstd(v)), "missing": int((~np.isfinite(v)).sum())} for k, v in X.items()}}

    targets = {"amplitude of the first direction, direct output": amp, "level of 26-100 keV, default product": prod}
    out["explained"], out["correlations"] = {}, {}
    for tn, y in targets.items():
        g_ = {}
        for gn, cols in groups.items():
            s = L.cv_share(np.stack([X[c] for c in cols], 1), y, batch)
            s["columns_named"] = cols
            if s["share"] is not None:
                s["promising"] = bool(s["share"] >= PROMISING)
                s["contributes"] = bool(s["share"] >= CONTRIBUTES and s["share"] >= SIGMAS * s["error"])
            g_[gn] = s
        out["explained"][tn] = g_
        out["correlations"][tn] = {k: L.corr(X[k], y, batch) for k in series}
        print(tn, {gn: (round(s["share"], 3), round(s["error"], 3)) for gn, s in g_.items() if s["share"] is not None})
    best = max((s["share"] for g_ in out["explained"].values() for s in g_.values() if s["share"] is not None), default=None)
    any_p = any(s.get("promising") for g_ in out["explained"].values() for s in g_.values())
    any_c = any(s.get("contributes") for g_ in out["explained"].values() for s in g_.values())
    out["verdict"] = {"largest_share": best, "promising": bool(any_p), "contributes": bool(any_c),
                      "reading": "a handle worth a card" if any_p else ("real but not the main part" if any_c else "these indices do not explain the offset")}

    # ------------------------------------------------------------ the clue: stretches at low and at high rigidity
    pos = np.full(n_obs, -1); pos[oi] = np.arange(len(oi))
    sk = (r["seconds"] >= L.MIN_STRETCH) & (pos[ob] >= 0) & (r["p"] > 0).all(1)
    Fs, Vs = 100 * (r["s"][sk] / r["p"][sk] - 1), 1e4 * r["s"][sk] / r["p"][sk] ** 2
    a_s, _ = L.project(Fs, Vs, u)
    cor_s, dst_s, nm_s, b_s = (r["cor"] / r["seconds"])[sk], series["dst_24h"][hs][sk], series["oulu_24h_vs_27d"][hs][sk], batch[pos[ob[sk]]]
    cut = float(np.median(cor_s))
    out["clue_by_rigidity"] = {"median_rigidity_GV": cut, "stretches": int(sk.sum())}
    for nm_, m in (("low rigidity", cor_s < cut), ("high rigidity", cor_s >= cut)):
        out["clue_by_rigidity"][nm_] = {"stretches": int(m.sum()), "mean_rigidity_GV": float(cor_s[m].mean()), "amplitude_sd": float(np.std(a_s[m], ddof=1)),
                                        "with_dst_24h": L.corr(dst_s[m], a_s[m], b_s[m]), "with_oulu_24h": L.corr(nm_s[m], a_s[m], b_s[m])}
    print("verdict", out["verdict"]); print("clue", json.dumps(out["clue_by_rigidity"])[:700])
    (a.out / "readings.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")

    # ------------------------------------------------------------ figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    BLUE, ORANGE, GREY = "#0B5CAD", "#D97706", "#6B7280"
    short = {"geomagnetic, now (Dst, Kp, ap)": "地磁活动：当时（Dst、Kp、ap）", "geomagnetic, history of 6 h to 3 days": "地磁活动：此前 6 小时到 3 天",
             "cosmic rays (Oulu neutron monitor)": "宇宙线流量（Oulu 中子监测器）", "solar (F10.7, sunspot number)": "太阳活动（F10.7、黑子数）", "all four": "以上四组合在一起"}
    fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.6), gridspec_kw={"wspace": 0.3, "width_ratios": [1.25, 1, 1]})
    q = ax[0]; ks = list(short); y = np.arange(len(ks))[::-1]
    for dy, (tn, col, lab) in zip((0.19, -0.19), (("amplitude of the first direction, direct output", BLUE, "模型直接输出"), ("level of 26-100 keV, default product", ORANGE, "默认产品 26–100 keV"))):
        e = out["explained"][tn]
        q.barh(y + dy, [100 * (e[k]["share"] or 0) for k in ks], xerr=[100 * (e[k]["error"] or 0) for k in ks], height=0.34, color=col, label=lab, error_kw={"lw": 1, "ecolor": "#1F2937"})
    q.axvline(100 * PROMISING, color="#DC2626", lw=1, ls="--"); q.axvline(100 * CONTRIBUTES, color="#DC2626", lw=1, ls=":"); q.axvline(0, color=GREY, lw=0.8)
    q.text(100 * PROMISING + 0.7, y[0] + 0.42, "值得立卡", color="#DC2626", fontsize=8.5); q.text(100 * CONTRIBUTES + 0.7, y[0] + 0.42, "有贡献", color="#DC2626", fontsize=8.5)
    q.set_yticks(y, [short[k] for k in ks], fontsize=9.5); q.set_xlabel("交叉验证下能解释的方差份额 (%)"); q.set_xlim(-20, 45)
    q.set_title(f"(a) 空间天气指数能解释多少（{len(oi)} 次空天区观测）", fontsize=10.5, loc="left"); q.legend(fontsize=8.5, loc="lower right")
    for q, k, xl, tl in ((ax[1], "dst_24h", "此前 24 小时的平均 Dst (nT)", "(b) 幅度对地磁活动"), (ax[2], "oulu_24h_vs_27d", "Oulu 中子计数：24 小时平均对 27 天平均 (%)", "(c) 幅度对宇宙线流量")):
        c = out["correlations"]["amplitude of the first direction, direct output"][k]
        q.errorbar(X[k], amp, amp_err, fmt="o", ms=2.6, lw=0.5, color=BLUE, alpha=0.6)
        q.axhline(0, color="#16A34A", lw=0.9); q.set_xlabel(xl); q.set_ylabel("每次观测的幅度 a (%)")
        q.set_title(f"{tl}：r = {c['r']:+.2f} ± {c['error']:.2f}", fontsize=10.5, loc="left")
    for q in ax:
        q.grid(color="#E5E7EB", lw=0.6); q.set_axisbelow(True)
        for side in ("top", "right"):
            q.spines[side].set_visible(False)
    fig.savefig(a.out / "level_spaceweather.png", dpi=170, bbox_inches="tight"); plt.close(fig)
    print("written", a.out / "readings.json")


if __name__ == "__main__":
    main()
