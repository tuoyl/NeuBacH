"""Which detectors carry the level offset of an observation (line L9, a diagnosis: no card, no fit of the model).

    python -I scripts/physics_study/level_per_detector.py [--perdet D:/NeuBacH/official/perdet]
            [--assess out/report/stage_full/assess.json] [--official D:/NeuBacH/official/hpipeline] [--out out/harness/level_per_detector]

The level of an observation on blank sky is off by about 0.7 % as one factor over the spectrum, constant inside an
observation; no source-free quantity on disk explains it, the blind detector does not share it, space weather does not
explain it (level_offset.py, level_spaceweather.py). The tables hold only the sum of the 17 science detectors. On the
server the official tools made the spectrum of every detector in the official good time (scripts/server/perdet_job.sh).
There is no model per detector, so what is read is the share of a detector in the sum, s = ln(rate of d / rate of the 17),
at 26-100 keV (PI 8-59) and at 100-250 keV (PI 60-169), against the level a of the observation (observed / our default
product - 1 in the official good time, from the frozen full-sample reading). Slow drifts of the shares are of no interest:
everything is read inside a batch (observations less than a day apart), as deviations from the mean of the batch, batches
of three observations or more.

Three pictures and what each predicts:

  a few detectors   the offset is the wander of one or a few detectors: their share rises with a, the others' fall.
                    Read: the loading k_d = 1 + slope of s_d on a (k = 1 for all when all move together), and the number
                    of detectors that carry the offset, N = 1 / sum (w_d k_d)^2, w the mean shares.
  each on its own   every detector wanders independently (as the blind one does, by 2-3 %): the sum of 17 then wanders by
                    that over sqrt(17), which is the size of the offset. Read: the wander of each share beyond counting,
                    sigma_d, and V = sum w_d^2 sigma_d^2 against the variance of a.
  all together      a state of the environment or of the whole instrument: k = 1 for all and the shares do not wander
                    beyond counting by anything like sqrt(17) times the offset.

Thresholds, written before the outputs of the server were read:
  FEW          N <= 6: a few detectors carry it; worth a card on those detectors
  TOGETHER     N >= 12 and no detector with |k - 1| > 1 at three of its errors
  ON_ITS_OWN   V / var(a) between 0.5 and 2: independent wander of the single detectors is of the size of the offset;
               below 0.25 it is too small to make it
  STRUCTURED   the two largest eigenvalues of the covariance of the shares (beyond counting) hold more than half of it:
               the shares move in groups, not each on its own, and V must not be read as independent wander (about 0.2
               is expected from 17 independent detectors and this many observations)

What the shares cannot tell: independent wander from a response to the environment that differs between detectors and
cancels in the sum. STRUCTURED guards against the plain cases of it only.

A check of the job itself: the 17 spectra add up to the spectrum hpipeline made for the same exposure (same tools, same
good time); the difference is written out and must be zero.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

FEW, TOGETHER, OWN_LO, OWN_HI, TOO_SMALL, STRUCTURED = 6.0, 12.0, 0.5, 2.0, 0.25, 0.5
SCI = np.array([d for d in range(18) if d != 16])
BANDS = {"26-100": slice(8, 60), "100-250": slice(60, 170)}


def load(perdet: Path, official: Path) -> dict:
    obs = {}
    check = []
    for f in sorted(perdet.glob("*/*/he_perdet.npz")):
        o, x = f.parent.parent.name, f.parent.name
        z = np.load(f)
        r = obs.setdefault(o, {"counts": np.zeros((18, 256)), "exposure": np.zeros(18), "t": [], "exposures": 0})
        r["counts"] += z["counts"]; r["exposure"] += z["exposure"]; r["exposures"] += 1
        if len(z["gti"]):
            r["t"].append(float(z["gti"][:, 0].min()))
        g = list((official / o / x).glob("*_HE_spec_g0.pha"))
        if g:
            from astropy.io import fits
            with fits.open(g[0]) as h:
                c = np.asarray(h[1].data["COUNTS"], float)
            check.append((o, float(np.abs(z["counts"][SCI].sum(0) - c).sum()), float(c.sum())))
    return obs, check


def within(x: np.ndarray, batch: np.ndarray) -> tuple[np.ndarray, int]:
    """Deviations from the mean of the batch (rows: observations); the degrees of freedom left."""
    out = np.array(x, float)
    for b in np.unique(batch):
        m = batch == b
        out[m] -= out[m].mean(0)
    return out, int(len(batch) - len(np.unique(batch)))


def read(s: np.ndarray, cv: np.ndarray, a: np.ndarray, batch: np.ndarray, w: np.ndarray) -> dict:
    """s[obs, 17] log shares, cv their counting variances, a[obs] the level as a fraction, batch, w mean shares."""
    ds, dof = within(s, batch)
    da, _ = within(a, batch)
    var_a = float((da ** 2).sum() / dof)
    slope = (ds * da[:, None]).sum(0) / (da ** 2).sum()
    k = 1 + slope
    n_eff = float(1 / ((w * k) ** 2).sum())
    var_s = (ds ** 2).sum(0) / dof
    sig2 = var_s - cv.mean(0)
    v = float((w ** 2 * np.clip(sig2, 0, None)).sum())
    C = ds.T @ ds / dof - np.diag(cv.mean(0))
    ev = np.sort(np.linalg.eigvalsh(C))[::-1]
    top2 = float(ev[:2].sum() / np.clip(ev, 0, None).sum())
    pred = (w * np.clip(sig2, 0, None) - v) / var_a
    return {"k": k, "n_eff": n_eff, "var_a": var_a, "sigma": np.sqrt(np.clip(sig2, 0, None)), "sigma_counting": np.sqrt(cv.mean(0)), "v": v, "ratio": v / var_a, "top2": top2,
            "slope_pred": pred, "dof": dof}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--perdet", type=Path, default=Path("D:/NeuBacH/official/perdet"))
    ap.add_argument("--official", type=Path, default=Path("D:/NeuBacH/official/hpipeline"))
    ap.add_argument("--assess", type=Path, default=Path("out/report/stage_full/assess.json"))
    ap.add_argument("--out", type=Path, default=Path("out/harness/level_per_detector"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    obs, check = load(a.perdet, a.official)
    per = json.loads(a.assess.read_text(encoding="utf-8"))["per_observation"]
    names = sorted(o for o in obs if o in per and obs[o]["t"] and (obs[o]["exposure"] > 0).all())
    t = np.array([min(obs[o]["t"]) for o in names])
    order = np.argsort(t)
    batch = np.empty(len(names), int); batch[order] = np.cumsum(np.r_[0, np.diff(t[order]) > 86400.0])
    size = np.bincount(batch)
    keep = size[batch] >= 3
    out = {"thresholds": {"few": FEW, "together": TOGETHER, "on_its_own": [OWN_LO, OWN_HI], "too_small": TOO_SMALL, "structured": STRUCTURED},
           "sample": {"observations_with_spectra": len(obs), "with_a_level_in_the_frozen_reading": len(names), "in_batches_of_three_or_more": int(keep.sum()),
                      "batches": int(len(np.unique(batch[keep])))},
           "check_sum_of_17_against_hpipeline": {"exposures": len(check), "largest_difference_counts": max((c[1] for c in check), default=None),
                                                 "exposures_that_differ": [c[0] for c in check if c[1] > 0][:20]}}
    print(out["sample"], out["check_sum_of_17_against_hpipeline"])
    rng = np.random.default_rng(5)
    res = {}
    for band, sl in BANDS.items():
        key = "ours_low" if band == "26-100" else "ours_high"
        N = np.array([obs[o]["counts"][:, sl].sum(1) for o in names])                       # [obs, 18]
        R = N / np.array([obs[o]["exposure"] for o in names])
        lvl = np.array([per[o][key] for o in names]) / 100.0
        tot = R[:, SCI].sum(1, keepdims=True)
        wo = R[:, SCI] / tot
        s = np.log(wo)
        cv = (1 - wo) ** 2 / N[:, SCI] + ((wo ** 2 / N[:, SCI]).sum(1, keepdims=True) - wo ** 2 / N[:, SCI])
        sb, cvb = np.log(R[:, 16] / tot[:, 0]), 1 / N[:, 16] + (wo ** 2 / N[:, SCI]).sum(1)
        m = keep
        w = wo[m].mean(0)
        r = read(s[m], cv[m], lvl[m], batch[m], w)
        ub = np.unique(batch[m]); members = [np.flatnonzero(batch[m] == b) for b in ub]
        bs = {"k": [], "n_eff": [], "ratio": [], "top2": [], "sigma": []}
        for _ in range(400):
            pick = rng.integers(0, len(ub), len(ub))
            i = np.concatenate([members[j] for j in pick]); bb = np.concatenate([np.full(len(members[j]), n) for n, j in enumerate(pick)])
            q = read(s[m][i], cv[m][i], lvl[m][i], bb, w)
            for kk in bs:
                bs[kk].append(q[kk])
        ke, se = np.std(bs["k"], 0), np.std(bs["sigma"], 0)
        dsb, dof = within(sb[m], batch[m])
        blind = float(np.sqrt(max((dsb ** 2).sum() / dof - cvb[m].mean(), 0)))
        dab, _ = within(lvl[m], batch[m])
        stands = [int(SCI[j]) for j in range(17) if abs(r["k"][j] - 1) > 1 and abs(r["k"][j] - 1) > 3 * ke[j]]
        ok = np.isfinite(r["slope_pred"]) & (np.abs(r["slope_pred"]) > 0)
        verdict = {"few": bool(r["n_eff"] <= FEW), "together": bool(r["n_eff"] >= TOGETHER and not stands),
                   "on_its_own": bool(OWN_LO <= r["ratio"] <= OWN_HI), "too_small": bool(r["ratio"] < TOO_SMALL), "structured": bool(r["top2"] > STRUCTURED)}
        res[band] = {"observations": int(m.sum()), "level_sd_inside_a_batch_percent": 100 * float(np.sqrt(r["var_a"])),
                     "detectors": [int(d) for d in SCI], "mean_share": [float(x) for x in w],
                     "loading_k": [float(x) for x in r["k"]], "loading_error": [float(x) for x in ke],
                     "detectors_that_stand_out": stands, "n_eff": r["n_eff"], "n_eff_error": float(np.std(bs["n_eff"])),
                     "share_wander_beyond_counting_percent": [100 * float(x) for x in r["sigma"]], "share_wander_error_percent": [100 * float(x) for x in se],
                     "share_counting_percent": [100 * float(x) for x in r["sigma_counting"]],
                     "sum_of_independent_wander_percent": 100 * float(np.sqrt(r["v"])), "ratio_to_the_variance_of_the_level": r["ratio"], "ratio_error": float(np.std(bs["ratio"])),
                     "top_two_eigenvalues_share": r["top2"], "top_two_error": float(np.std(bs["top2"])),
                     "blind_against_the_science_sum_wander_percent": 100 * blind,
                     "blind_against_the_science_sum_with_level": float(np.corrcoef(dsb, dab)[0, 1]),
                     "clue_slopes_against_those_of_independent_wander": float(np.corrcoef(r["k"][ok] - 1, r["slope_pred"][ok])[0, 1]) if ok.sum() > 3 else None,
                     "verdict": verdict}
        print(band, json.dumps({k: v for k, v in res[band].items() if not isinstance(v, list)})[:900])
    out["bands"] = res
    (a.out / "readings.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    BLUE, ORANGE, GREY, RED = "#0B5CAD", "#D97706", "#6B7280", "#DC2626"
    fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.6), gridspec_kw={"wspace": 0.26, "width_ratios": [1.15, 1.15, 0.8]})
    x = np.arange(17)
    for dx, (band, col) in zip((-0.17, 0.17), (("26-100", BLUE), ("100-250", ORANGE))):
        b = res[band]
        ax[0].errorbar(x + dx, b["loading_k"], b["loading_error"], fmt="o", ms=4, lw=1, color=col, label=f"{band} keV：承担偏移的探测器数 {b['n_eff']:.1f} ± {b['n_eff_error']:.1f}")
        ax[1].bar(x + dx, b["share_wander_beyond_counting_percent"], 0.34, yerr=b["share_wander_error_percent"], color=col, label=f"{band} keV（盲探测器 {b['blind_against_the_science_sum_wander_percent']:.1f}%）", error_kw={"lw": 0.8})
    ax[0].axhline(1, color="#16A34A", lw=1); ax[0].axhline(0, color=GREY, lw=0.7, ls=":")
    ax[0].set_xticks(x, [str(d) for d in SCI]); ax[0].set_xlabel("探测器编号"); ax[0].set_ylabel("载荷 k（1 = 与总和同步）")
    ax[0].set_title("(a) 水平偏移时各探测器动多少", fontsize=10.5, loc="left"); ax[0].legend(fontsize=8.5, loc="lower right"); ax[0].set_ylim(-0.6, 1.9)
    ax[1].set_xticks(x, [str(d) for d in SCI]); ax[1].set_xlabel("探测器编号"); ax[1].set_ylabel("份额的游走，扣掉计数涨落 (%)")
    ax[1].set_title("(b) 各探测器相对总和自己游走多少（批次内）", fontsize=10.5, loc="left"); ax[1].legend(fontsize=8.5)
    lab, v1, v2 = [], [], []
    for band in BANDS:
        b = res[band]; lab.append(band + " keV"); v1.append(b["level_sd_inside_a_batch_percent"]); v2.append(b["sum_of_independent_wander_percent"])
    xx = np.arange(len(lab))
    ax[2].bar(xx - 0.18, v1, 0.34, color=GREY, label="实际的水平偏移（批次内）"); ax[2].bar(xx + 0.18, v2, 0.34, color=RED, label="若各探测器独立游走，总和应有")
    ax[2].set_xticks(xx, lab); ax[2].set_ylabel("%"); ax[2].set_ylim(0, 1.5 * max(v1 + v2)); ax[2].set_title("(c) 独立游走够不够解释", fontsize=10.5, loc="left"); ax[2].legend(fontsize=8.5)
    for q in ax:
        q.grid(color="#E5E7EB", lw=0.6); q.set_axisbelow(True)
        for side in ("top", "right"):
            q.spines[side].set_visible(False)
    fig.savefig(a.out / "level_per_detector.png", dpi=170, bbox_inches="tight"); plt.close(fig)
    print("written", a.out / "readings.json")


if __name__ == "__main__":
    main()
