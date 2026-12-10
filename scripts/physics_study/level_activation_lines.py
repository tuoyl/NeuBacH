"""Is the level offset of an observation short-lived activation the dose states miss (line L9, a diagnosis: no card).

    python -I scripts/physics_study/level_activation_lines.py [--perdet D:/NeuBacH/official/perdet]
            [--assess out/report/stage_full/assess.json] [--run D:/NeuBacH/runs/0052-unified-against-trees]
            [--out out/harness/level_activation_lines]

What is known: the offset is one direction over the 39 bins that is not flat. As a fraction of the background it is
largest at 31-37 keV (1.2-1.3 of its mean) and at 183-206 keV (1.7-1.8) and smallest in the 63-76 keV lines (0.44); it
remembers hours to a day or so; all 18 detectors keep their proportions when it occurs; space weather, the orientation
of the satellite and every input of the model fail to explain it.

The two places where it is largest are where iodine activated in the crystals shows: 123-I (half-life 13.2 h) decays
by electron capture, the 159 keV gamma ray with the 32 keV of the tellurium K shell gives 191 keV, the K shell alone
about 31 keV. The 67 keV line where it is smallest is 125-I, 59 days, which cannot move in a day. So the reading to
test: the amount of short-lived activation in the crystals differs from what the dose states of the model give (they are
built from the counts of the particle monitor, which need not measure the protons that activate the crystals), all 18
crystals alike.

If that holds, the spectrum itself shows it without any model: when the level is high the 191 keV and the 31 keV
windows rise against the continuum next to them. And the blind detector, which no source reaches, would carry the same
signal: a handle. Reading A also separates the two readings left after the per-detector result: if the counts are fine
and it is the prediction that wanders, the observed ratios do not follow the offset at all.

Power, estimated before the run from the known direction and the counts: for the science sum the 191 keV ratio should
move by about 0.7 % per 1 % of level (0.5 % against a counting error near 0.45 %), the 31 keV ratio by about 0.3 %.
The blind detector alone in 109 observations has a quarter of that signal to noise, so B can show a handle only if the
effect is larger than the direction says; C (632 observations, the longer usable time) is the reading with power.

Read inside batches (observations less than a day apart, three or more), as deviations from the mean of the batch:

  A  mechanism, on the sum of the 17 science detectors (per-detector spectra of the server, official good time):
     ln(counts 165-212 keV / counts 105-150 keV) against the level of 26-100 keV, and
     ln(counts 29.5-38.5 keV / counts 41-58 keV) against the level of 100-250 keV (each ratio against the level of the
     other band, so that they share no counts).
  B  handle, the same two ratios in the blind detector alone, against both levels: correlation and the share of the
     variance explained out of fold (batches left out).
  C  the larger sample (the 632 observations of level_offset.py, bands of the blind detector in the table):
     ln(blind 154-258 / blind 100-150 keV) and ln(blind 30-50 / blind 50-80 keV) against the amplitude of the direct
     output and the level of the default product; inside batches, out of fold.

Thresholds, written before the script was run on the data:
  IN_THE_LINES  A: a correlation of 0.5 or more for either ratio; below 0.2 for both the offset is not in these lines
  PROMISING     B, C: an out-of-fold share of 0.30 or more is a handle worth a card
  CONTRIBUTES   B, C: 0.10 or more that is also 3 of its errors from zero
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import level_offset as L  # noqa: E402
import level_per_detector as P  # noqa: E402

D = L.D
IN_THE_LINES, NOT_IN, PROMISING, CONTRIBUTES, SIGMAS = 0.5, 0.2, 0.30, 0.10, 3.0
WINDOWS = {"line191": (165.0, 212.0), "cont_high": (105.0, 150.0), "lineK": (29.5, 38.5), "cont_low": (41.0, 58.0)}


def channels(lo: float, hi: float) -> slice:
    e = np.asarray(D.pi_to_kev(np.arange(257)), float)                  # lower edge of every PI channel
    return slice(int(np.searchsorted(e, lo)), int(np.searchsorted(e, hi)))


def within(x, batch):
    return P.within(np.asarray(x, float), batch)[0]


def cv_within(X: np.ndarray, y: np.ndarray, batch: np.ndarray) -> dict:
    s = L.cv_share(X, y, batch)
    if s["share"] is not None:
        s["promising"] = bool(s["share"] >= PROMISING)
        s["contributes"] = bool(s["share"] >= CONTRIBUTES and s["share"] >= SIGMAS * s["error"])
    return s


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--perdet", type=Path, default=Path("D:/NeuBacH/official/perdet"))
    ap.add_argument("--official", type=Path, default=Path("D:/NeuBacH/official/hpipeline"))
    ap.add_argument("--assess", type=Path, default=Path("out/report/stage_full/assess.json"))
    ap.add_argument("--run", type=Path, default=Path("D:/NeuBacH/runs/0052-unified-against-trees"))
    ap.add_argument("--stretches", type=Path, default=Path("out/harness/level_offset/stretches.npz"))
    ap.add_argument("--out", type=Path, default=Path("out/harness/level_activation_lines"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    W = {k: channels(*v) for k, v in WINDOWS.items()}
    out = {"thresholds": {"in_the_lines": IN_THE_LINES, "not_in": NOT_IN, "promising": PROMISING, "contributes": CONTRIBUTES, "sigmas": SIGMAS},
           "windows_keV": WINDOWS, "windows_PI": {k: [v.start, v.stop] for k, v in W.items()}}

    # ------------------------------------------------------------ A and B: the per-detector spectra
    obs, _ = P.load(a.perdet, a.official)
    per = json.loads(a.assess.read_text(encoding="utf-8"))["per_observation"]
    names = sorted(o for o in obs if o in per and obs[o]["t"] and (obs[o]["exposure"] > 0).all())
    t = np.array([min(obs[o]["t"]) for o in names]); order = np.argsort(t)
    batch = np.empty(len(names), int); batch[order] = np.cumsum(np.r_[0, np.diff(t[order]) > 86400.0])
    m = np.bincount(batch)[batch] >= 3
    b = batch[m]
    lvl = {"26-100": np.array([per[o]["ours_low"] for o in names])[m], "100-250": np.array([per[o]["ours_high"] for o in names])[m]}
    dl = {k: within(v, b) for k, v in lvl.items()}
    dof = int(m.sum() - len(np.unique(b)))

    def ratios(det) -> dict:
        C = np.array([obs[o]["counts"][det].reshape(-1, 256).sum(0) for o in names])[m]
        r = {}
        for nm, (num, den) in {"191 keV / continuum": ("line191", "cont_high"), "31 keV / continuum": ("lineK", "cont_low")}.items():
            n1, n2 = C[:, W[num]].sum(1), C[:, W[den]].sum(1)
            r[nm] = (100 * np.log(n1 / n2), 100 * np.sqrt(1 / n1 + 1 / n2))                 # per cent, and its counting error
        return r
    sci, blind = ratios(P.SCI), ratios([16])
    out["sample_per_detector"] = {"observations": int(m.sum()), "batches": int(len(np.unique(b))),
                                  "level_sd_inside_a_batch": {k: float(np.sqrt((v ** 2).sum() / dof)) for k, v in dl.items()}}
    A = {}
    for nm, target in (("191 keV / continuum", "26-100"), ("31 keV / continuum", "100-250")):
        x = within(sci[nm][0], b)
        c = L.corr(x, dl[target], b)
        A[nm] = {"against_the_level_of": target, **c, "ratio_sd_inside_a_batch_percent": float(np.sqrt((x ** 2).sum() / dof)), "ratio_counting_percent": float(np.sqrt((sci[nm][1] ** 2).mean())),
                 "slope_percent_of_ratio_per_percent_of_level": float((x * dl[target]).sum() / (dl[target] ** 2).sum())}
    rs = [abs(v["r"]) for v in A.values()]
    out["A_science_sum"] = {**A, "in_the_lines": bool(max(rs) >= IN_THE_LINES), "not_in_the_lines": bool(max(rs) < NOT_IN)}
    B = {"ratios": {}}
    for nm in blind:
        x = within(blind[nm][0], b)
        B["ratios"][nm] = {"sd_inside_a_batch_percent": float(np.sqrt((x ** 2).sum() / dof)), "counting_percent": float(np.sqrt((blind[nm][1] ** 2).mean())),
                           "with_level_26-100": L.corr(x, dl["26-100"], b), "with_level_100-250": L.corr(x, dl["100-250"], b),
                           "with_the_same_ratio_of_the_science_sum": L.corr(x, within(sci[nm][0], b), b)}
    Xb = np.stack([within(blind[nm][0], b) for nm in blind], 1)
    B["explained"] = {k: cv_within(Xb, v, b) for k, v in dl.items()}
    out["B_blind_detector"] = B
    print("A", json.dumps(out["A_science_sum"])[:700]); print("B", json.dumps(B)[:1100])

    # ------------------------------------------------------------ C: the larger sample, bands of the blind detector in the table
    ids, card = L.observations(a.run)
    r = dict(np.load(a.stretches, allow_pickle=False))
    n_obs, ob = len(ids), r["obs"]
    so, po, sec = L.by_group(ob, n_obs, r["s"], r["p"], r["seconds"])
    hi, c100, c50, c30, n100 = L.by_group(ob, n_obs, r["blind_hi"], r["t_blind_100-150"], r["t_blind_50-80"], r["t_blind_30-50"], r["n_blind_100-150"])
    oi = np.flatnonzero((sec > 500) & (po > 0).all(1) & (hi > 0) & (c100 > 0) & (c50 > 0) & (c30 > 0))
    F, V = 100 * (so[oi] / po[oi] - 1), 1e4 * so[oi] / po[oi] ** 2
    u, _, _ = L.first_direction(F, V)
    amp, _ = L.project(F, V, u)
    t_obs = (np.bincount(ob, r["tmean"] * r["seconds"], n_obs) / np.maximum(sec, 1))[oi]
    order = np.argsort(t_obs)
    bt = np.empty(len(oi), int); bt[order] = np.cumsum(np.r_[0, np.diff(t_obs[order]) > 86400.0])
    prod = np.array([card["product"].get(ids[i], np.nan) for i in oi])
    # the high band comes from the rows of the predictions, the other bands from the rows of the table: rates, not sums
    x1, x2 = 100 * np.log((hi[oi] / sec[oi]) / (c100[oi] / n100[oi])), 100 * np.log(c30[oi] / c50[oi])
    e1, e2 = 100 * np.sqrt(1 / hi[oi] + 1 / c100[oi]), 100 * np.sqrt(1 / c30[oi] + 1 / c50[oi])
    mm = np.bincount(bt)[bt] >= 3
    C = {"observations": int(mm.sum()), "batches": int(len(np.unique(bt[mm]))), "ratios": {}, "explained": {}}
    X = np.stack([within(x1[mm], bt[mm]), within(x2[mm], bt[mm])], 1)
    dfc = int(mm.sum() - len(np.unique(bt[mm])))
    for j, (nm, e) in enumerate((("blind 154-258 / 100-150 keV", e1), ("blind 30-50 / 50-80 keV", e2))):
        C["ratios"][nm] = {"sd_inside_a_batch_percent": float(np.sqrt((X[:, j] ** 2).sum() / dfc)), "counting_percent": float(np.sqrt((e[mm] ** 2).mean())),
                           "with_the_amplitude": L.corr(X[:, j], within(amp[mm], bt[mm]), bt[mm])}
    C["explained"]["amplitude of the first direction, direct output"] = cv_within(X, within(amp[mm], bt[mm]), bt[mm])
    pk = mm & np.isfinite(prod)
    pk &= np.bincount(bt[pk], minlength=bt.max() + 1)[bt] >= 3
    C["explained"]["level of 26-100 keV, default product"] = cv_within(np.stack([within(x1[pk], bt[pk]), within(x2[pk], bt[pk])], 1), within(prod[pk], bt[pk]), bt[pk])
    out["C_blind_bands_of_the_table"] = C
    print("C", json.dumps(C)[:1100])
    hs = [s for s in list(B["explained"].values()) + list(C["explained"].values()) if s["share"] is not None]
    out["verdict"] = {"in_the_lines": out["A_science_sum"]["in_the_lines"], "not_in_the_lines": out["A_science_sum"]["not_in_the_lines"],
                      "handle_promising": any(s.get("promising") for s in hs), "handle_contributes": any(s.get("contributes") for s in hs)}
    print("verdict", out["verdict"])
    (a.out / "readings.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    BLUE, ORANGE = "#0B5CAD", "#D97706"
    fig, ax = plt.subplots(1, 4, figsize=(17, 4.2), gridspec_kw={"wspace": 0.3})
    panels = ((sci, "191 keV / continuum", "26-100", "(a) 科学探测器：191 keV 窗 / 连续谱", BLUE), (sci, "31 keV / continuum", "100-250", "(b) 科学探测器：31 keV 窗 / 连续谱", BLUE),
              (blind, "191 keV / continuum", "26-100", "(c) 盲探测器：191 keV 窗 / 连续谱", ORANGE), (blind, "31 keV / continuum", "100-250", "(d) 盲探测器：31 keV 窗 / 连续谱", ORANGE))
    for q, (src, nm, target, title, col) in zip(ax, panels):
        x = within(src[nm][0], b); c = L.corr(x, dl[target], b)
        q.errorbar(dl[target], x, src[nm][1], fmt="o", ms=3, lw=0.5, color=col, alpha=0.7)
        q.axhline(0, color="#9CA3AF", lw=0.7); q.axvline(0, color="#9CA3AF", lw=0.7)
        q.set_xlabel(f"{target} keV 的水平偏移，批次内 (%)"); q.set_ylabel("谱线窗/连续谱 的变化 (%)")
        q.set_title(f"{title}\nr = {c['r']:+.2f} ± {c['error']:.2f}", fontsize=10, loc="left")
        q.grid(color="#E5E7EB", lw=0.6); q.set_axisbelow(True)
        for side in ("top", "right"):
            q.spines[side].set_visible(False)
    fig.savefig(a.out / "level_activation_lines.png", dpi=170, bbox_inches="tight"); plt.close(fig)
    print("written", a.out / "readings.json")


if __name__ == "__main__":
    main()
