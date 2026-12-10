"""Readings before the first card of line L9 (the level of an observation), per observation.

    python -I scripts/harness/level_readings.py <run directory> [--out out/harness/level_readings]

Asked for by mentor review 10 (docs/reviews/2026-12-10-mentor-10.md) after the user said that what counts is the single
observation: a spectrum that sits off as a whole is not usable, whatever the average over observations says. The
thresholds below were written and committed before this script was run on a scorecard.

Read from ``scorecard.json`` of the run (the per-observation rows of the blank-sky suites, cases ``product`` and
``product_level``); nothing is fitted.

Acceptance of an observation set (user, 2026-12-10: "每次观测 ... 上都有不错的表现", the number left to me):
    the level of 26-100 keV, |observed / predicted - 1|, over the observations of a suite
        90th percentile          <= P90      (0.7 %)
        share beyond BEYOND      <= SHARE    (1 % of the level; 5 % of the observations)
        the worst observation    <= WORST    (1.5 %)
  Why 1 %: at a typical exposure of 5 ks the counting error of a bin is 0.6 - 0.8 %; a spectrum 1 % off in every bin
  is seen by eye in a residual plot, which is how the user judged.

R-a  the share of the variance of the level that is common to a batch (observations following each other within
     GAP days). At SHARE_DAY or more the level belongs to the day rather than to the observation.

R-c  the occulted seconds of the same observation as an anchor that needs nothing from the source: the scatter over
     observations of (residual in view before the correction) - (residual of the occulted seconds), at 154-258 keV
     and at 26-100 keV, for observations with at least OCC_SECONDS occulted seconds. From the check files of the case
     ``product`` (``occulted_residual``, ``change_of_the_background``); the residual in view before the correction is
     taken to first order as the product's residual plus the change the correction made. On a source the same
     difference at 154-258 keV is the source's rate there, so its scatter on blank sky is the error with which the
     occultations could supply the source term of the level tie. Useful at STEP_HIGH or less at 154-258 keV (one half
     of it reaches the low band) and at STEP_LOW or less at 26-100 keV. (Thresholds added and committed before R-c
     was run; R-a and the acceptance above had been run on the baseline by then.)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

P90, BEYOND, SHARE, WORST = 0.7, 1.0, 0.05, 1.5          # per cent, per cent, fraction, per cent
GAP, SHARE_DAY = 1.0, 0.5                                # days; fraction of the variance
BAND, HIGH = "26-100", "154-258"
OCC_SECONDS, STEP_HIGH, STEP_LOW = 1000, 0.8, 0.4        # s; per cent; per cent


def batches(start: np.ndarray) -> np.ndarray:
    order = np.argsort(start)
    label = np.empty(len(start), int)
    label[order] = np.cumsum(np.r_[0, np.diff(start[order]) > GAP * 86400.0])
    return label


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--out", type=Path, default=Path("out/harness/level_readings"))
    a = ap.parse_args()
    card = json.loads((a.run / "scorecard.json").read_text(encoding="utf-8"))
    suites = card.get("suites") or card.get("details") or card
    curves = {}
    out = {"run": str(a.run), "thresholds": {"p90": P90, "beyond": BEYOND, "share": SHARE, "worst": WORST, "gap_days": GAP, "share_day": SHARE_DAY}, "suites": {}}
    for name in ("blank", "blank_new"):
        if name not in suites or "cases" not in suites[name]:
            continue
        out["suites"][name] = {}
        for case in ("product", "product_level"):
            rows = [r for r in suites[name]["cases"][case]["observations"] if not r["flags"]]
            band = BAND if BAND in rows[0]["residual"] else sorted(rows[0]["residual"])[0]
            lev = 100 * np.array([r["residual"][band] for r in rows])
            start = np.array([r["start"] for r in rows])
            b = batches(start)
            mean_b = np.array([lev[b == k].mean() for k in np.unique(b)])
            size = np.array([(b == k).sum() for k in np.unique(b)])
            within = float(np.sum([((lev[b == k] - lev[b == k].mean()) ** 2).sum() for k in np.unique(b)]) / max(len(lev) - len(size), 1))
            n0 = (len(lev) - (size ** 2).sum() / len(lev)) / max(len(size) - 1, 1)                     # one-way random effects
            between = max((float((size * (mean_b - lev.mean()) ** 2).sum() / max(len(size) - 1, 1)) - within) / n0, 0.0)
            r = {"observations": len(lev), "band": band, "sd": float(lev.std(ddof=1)), "median_abs": float(np.median(np.abs(lev))),
                 "p90": float(np.percentile(np.abs(lev), 90)), "share_beyond": float((np.abs(lev) > BEYOND).mean()), "worst": float(np.abs(lev).max()),
                 "batches": int(len(size)), "sd_common_to_a_batch": float(np.sqrt(between)), "sd_within_a_batch": float(np.sqrt(within)),
                 "share_common_to_a_batch": float(between / (between + within)) if between + within > 0 else None}
            r["accepted"] = bool(r["p90"] <= P90 and r["share_beyond"] <= SHARE and r["worst"] <= WORST)
            if HIGH in rows[0]["residual"]:
                hi = 100 * np.array([x["residual"][HIGH] for x in rows])
                r["correlation_with_154-258"] = float(np.corrcoef(lev, hi)[0, 1])
            out["suites"][name][case] = r
            curves[name, case] = np.sort(np.abs(lev))
            print(name, case, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
        rows = {r["obsid"]: r for r in suites[name]["cases"]["product"]["observations"] if not r["flags"]}
        step = {BAND: [], HIGH: []}
        seconds = []
        for o, r in rows.items():
            f = a.run / name / "product" / f"{o}_he_check.json"
            occ = json.loads(f.read_text(encoding="utf-8"))["occultation"] if f.exists() else {}
            if not occ.get("applied") or occ.get("occulted_seconds", 0) < OCC_SECONDS:
                continue
            seconds.append(occ["occulted_seconds"])
            for b in (BAND, HIGH):
                step[b].append(100 * (r["residual"][b] + occ["change_of_the_background"][f"{b} keV"] - occ["occulted_residual"][f"{b} keV"]))
        rc = {"observations": len(seconds), "of": len(rows), "occulted_seconds_median": float(np.median(seconds)) if seconds else None}
        for b, limit in ((HIGH, STEP_HIGH), (BAND, STEP_LOW)):
            v = np.array(step[b])
            rc[b] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)), "p90_abs": float(np.percentile(np.abs(v - v.mean()), 90)), "limit": limit, "useful": bool(v.std(ddof=1) <= limit)}
            few, many = v[np.array(seconds) < np.median(seconds)], v[np.array(seconds) >= np.median(seconds)]
            rc[b]["sd_fewer_seconds"], rc[b]["sd_more_seconds"] = float(few.std(ddof=1)), float(many.std(ddof=1))
        out["suites"][name]["occultation_step"] = rc
        print(name, "R-c", json.dumps(rc)[:600])
    a.out.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    names = {"blank": "空天区（全时期）", "blank_new": "空天区（2020-10 之后）"}
    label = {"product": "默认产品", "product_level": "由本次观测 154–258 keV 定水平"}
    fig, ax = plt.subplots(1, len(out["suites"]), figsize=(11.5, 5.0), sharey=True)
    for q, name in zip(np.atleast_1d(ax), out["suites"]):
        for case, c in (("product", "#0B5CAD"), ("product_level", "#D97706")):
            v, r = curves[name, case], out["suites"][name][case]
            q.step(v, 100 * np.arange(1, len(v) + 1) / len(v), where="post", color=c, lw=1.8,
                   label=f"{label[case]}：90% 的观测在 {r['p90']:.2f}% 内，{100 * r['share_beyond']:.1f}% 超过 1%，最差 {r['worst']:.1f}%")
        q.axvline(P90, color="#6B7280", lw=0.9, ls="--"); q.axvline(BEYOND, color="#DC2626", lw=0.9, ls="--"); q.axhline(90, color="#6B7280", lw=0.6, ls=":")
        q.set_xlim(0, 2.4); q.set_ylim(0, 101); q.set_xlabel("每次观测 26–100 keV 水平偏差的绝对值 (%)")
        q.set_title(f"{names.get(name, name)}，{out['suites'][name]['product']['observations']} 次观测", fontsize=10.5, loc="left")
        q.legend(fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.17), frameon=False); q.grid(color="#E5E7EB", lw=0.6); q.set_axisbelow(True)
        for side in ("top", "right"):
            q.spines[side].set_visible(False)
    np.atleast_1d(ax)[0].set_ylabel("观测的累计比例 (%)")
    fig.tight_layout(); fig.savefig(a.out / "level_readings.png", dpi=170); plt.close(fig)
    (a.out / "level_readings.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print("written", a.out / "level_readings.json")


if __name__ == "__main__":
    main()
