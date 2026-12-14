"""python -I scripts/report/high_band_curves.py <hpipeline outputs> <untied product dir> <tied product dir> <assess.json> <out dir>

Light curves above 100 keV, the official background against ours, on blank sky inside the official good time.

Official: hpipeline wrote 1 s light curves and background light curves for 27-250 and 27-101 keV; their difference is
101-250 keV, observed and background alike. Ours: the product made inside the same good time by product_in_gti.py
--high-band, band 102-258 keV (bins 21-38), WITHOUT the tie: the tie of the default product follows the counts of
154-258 keV of the observation itself, so a tied background is not independent of the counts it is compared with.
As a second reading, the default (tied) product in 102-154 keV, whose counts the tie does not use.

Each background is compared with the observed counts of its own files and band, in blocks of 64 consecutive seconds
(shorter than half: dropped): observed / background - 1. Reported: the rms over all blocks, what counting noise alone
gives, and the difference in quadrature. The same reading in 26-100 keV is made as a check against curves.json of
stage_figures.py. No errors of the models are used (the official error of a difference of two bands is not known, ours
is not stated for this band). The observations are those of assess.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

official, untied, tied, assess, out = (Path(v) for v in sys.argv[1:6])
STEP = 64


def blocks(t, c, b):
    """(observed, background) summed over blocks of STEP consecutive seconds."""
    k = np.argsort(t)
    t, c, b = t[k], c[k], b[k]
    res = []
    for g in np.split(np.arange(len(t)), np.flatnonzero(np.diff(t) > 1.5) + 1):
        for i in range(0, len(g), STEP):
            q = g[i:i + STEP]
            if len(q) >= STEP // 2:
                res.append((c[q].sum(), b[q].sum()))
    return np.array(res).reshape(-1, 2)


def reading(pairs):
    """``pairs``: obsid -> blocks. The residuals pooled; and with the mean of each observation taken out (what is left
    is the change inside an observation)."""
    r, n, inside = [], [], []
    for v in pairs.values():
        if len(v) == 0:
            continue
        x = v[:, 0] / v[:, 1] - 1
        r.append(x); n.append(1 / v[:, 0]); inside.append(x - (v[:, 0].sum() / v[:, 1].sum() - 1))
    r, n, inside = np.concatenate(r), np.concatenate(n), np.concatenate(inside)
    rms, noise, rms_in = 100 * np.sqrt(np.mean(r ** 2)), 100 * np.sqrt(np.mean(n)), 100 * np.sqrt(np.mean(inside ** 2))
    return {"observations": len(pairs), "blocks": int(len(r)), "rms": float(rms), "counting": float(noise), "beyond_counting": float(np.sqrt(max(rms ** 2 - noise ** 2, 0))),
            "rms_inside_observation": float(rms_in), "beyond_counting_inside": float(np.sqrt(max(rms_in ** 2 - noise ** 2, 0))), "mean": float(100 * np.mean(r))}, 100 * r


def official_pairs(ids, high):
    res = {}
    for o in ids:
        rows = []
        for e in sorted(p.parent for p in official.glob(f"{o}/*/DONE")):
            f = lambda pat: fits.getdata(sorted(e.glob(pat))[0], 1)  # noqa: E731
            lw, bw = f("*_HE_lc_27.0-101.0keV_1s_g0.lc"), f("*_HE_lcbkg_27.0-101.0keV_1s_all.lc")
            t, c, b, whole = np.asarray(lw["TIME"], float), np.asarray(lw["COUNTS"], float), np.asarray(bw["Rate"], float), np.asarray(lw["FRACEXP"], float) > 0.999
            if high:
                la, ba = f("*_HE_lc_27.0-250.0keV_1s_g0.lc"), f("*_HE_lcbkg_27.0-250.0keV_1s_all.lc")
                if not (np.array_equal(t, np.asarray(la["TIME"], float)) and np.array_equal(t, np.asarray(ba["Time"], float))):
                    raise SystemExit(f"{e.name}: the two bands have different times")
                c, b, whole = np.asarray(la["COUNTS"], float) - c, np.asarray(ba["Rate"], float) - b, whole & (np.asarray(la["FRACEXP"], float) > 0.999)
            rows.append(blocks(t[whole], c[whole], b[whole]))
        res[o] = np.concatenate(rows) if rows else np.zeros((0, 2))
    return res


def our_pairs(ids, root, band):
    res = {}
    for o in ids:
        lc = fits.getdata(root / f"{o}_he_lc.fits", "LC_" + band)
        res[o] = blocks(np.asarray(lc["TIME"], float), np.asarray(lc["COUNTS"], float), np.asarray(lc["BKG"], float))
    return res


ids = sorted(json.loads(assess.read_text(encoding="utf-8"))["per_observation"])
ids = [o for o in ids if (untied / f"{o}_he_lc.fits").exists() and (tied / f"{o}_he_lc.fits").exists()]
cases = {"check_26-100": (official_pairs(ids, False), our_pairs(ids, tied, "26_100"), "official 27-101 keV; ours the default product, 26-100 keV"),
         "high": (official_pairs(ids, True), our_pairs(ids, untied, "102_258"), "official 101-250 keV (27-250 minus 27-101); ours WITHOUT the tie, 102-258 keV"),
         "high_untied_102-154": (official_pairs(ids, True), our_pairs(ids, untied, "102_154"), "ours WITHOUT the tie, 102-154 keV (official as in high)"),
         "high_default_102-154": (official_pairs(ids, True), our_pairs(ids, tied, "102_154"), "ours the default product (tie on the changes), 102-154 keV (official as in high)")}
numbers, res = {"step_s": STEP, "observations": len(ids), "official": str(official), "ours_untied": str(untied), "ours_default": str(tied)}, {}
for name, (off, ours, what) in cases.items():
    a, ra = reading(off)
    b, rb = reading(ours)
    numbers[name] = {"what": what, "official": a, "ours": b}
    res[name] = (ra, rb)
    print(name, "| official rms %.2f counting %.2f beyond %.2f inside %.2f | ours rms %.2f counting %.2f beyond %.2f inside %.2f" % (
        a["rms"], a["counting"], a["beyond_counting"], a["beyond_counting_inside"], b["rms"], b["counting"], b["beyond_counting"], b["beyond_counting_inside"]))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
plt.rcParams.update({"font.family": ["Segoe UI", "Microsoft YaHei"], "font.size": 11, "axes.unicode_minus": False})
OFF, OURS, INK = "#ED7D31", "#0F5AA8", "#1F2937"
fig, axes = plt.subplots(1, 2, figsize=(11.6, 3.9), sharey=False, gridspec_kw={"wspace": 0.16})
for ax, name, title in zip(axes, ("check_26-100", "high"), ("26–100 keV", "100–250 keV（本模型不用高能段联动）")):
    edges = np.arange(-10.25, 10.26, 0.5)
    n_ = numbers[name]
    for k, (who, col, label) in enumerate((("official", OFF, "官方模型"), ("ours", OURS, "本模型"))):
        h, _ = np.histogram(np.clip(res[name][k], -10.2, 10.2), edges)
        ax.step(edges[:-1] + 0.25, h / h.sum() * 100, where="mid", color=col, lw=1.8,
                label=f"{label}：均方根 {n_[who]['rms']:.1f}%，其中超出计数涨落 {n_[who]['beyond_counting']:.1f}%（计数涨落 {n_[who]['counting']:.1f}%）")
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_title(title, fontsize=12, loc="left")
    ax.set_xlabel("64 s 一点的光变残差：实测/本底 − 1 (%)")
    ax.set_ylim(0, 1.45 * ax.get_ylim()[1])
    ax.legend(loc="upper left", fontsize=9, frameon=False)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
axes[0].set_ylabel("时间点的占比 (%)")
out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "high_band_curves.png", dpi=170, bbox_inches="tight")
(out / "high_band_curves.json").write_text(json.dumps(numbers, indent=1, ensure_ascii=False), encoding="utf-8")
print("written", out / "high_band_curves.png")
