"""Does the orientation of the satellite in the local frame explain the level offset (line L9, a diagnosis: no card).

    python -I scripts/physics_study/level_attitude.py [--run D:/NeuBacH/runs/0052-unified-against-trees]
            [--reduced D:/NeuBacH/reduced3] [--out out/harness/level_attitude]

What is known (level_offset.py, level_spaceweather.py, level_per_detector.py): the level of an observation on blank sky
is off as one factor over the spectrum, constant over the good time of an observation, with a memory of hours to days;
the same sky field at another time has another offset; no monitor, activation state or housekeeping quantity explains
it, space weather does not, and when it occurs all 17 science detectors and the blind one keep their proportions.

A mechanism that fits all of that and that no input of the model carries: the particles that make the background do not
arrive isotropically (the Earth fills the lower hemisphere and shines in albedo; primaries prefer the west at a given
cutoff; trapped and albedo particles are ordered about the field line), and the mass of the satellite around the 18
detectors is not isotropic either. An observation holds the satellite in an inertial attitude, so the zenith, the
magnetic east and the field line trace a path in the body frame that is the observation's own; it changes when the
target changes and, for one field, with the precession of the orbit over days. The model has the elevation of the
boresight above the limb and nothing else of the attitude.

Read from the housekeeping of the reduced data (inertial position and velocity, the attitude quaternion; its convention
was fixed on the pointing before this script was written: the boresight is body +X), per second of the stretches of
good time, in the body frame: the zenith z, the magnetic east e and the field direction b of a centred dipole, the
velocity v. Their means over a stretch and over an observation, and the second moments of z and b. Groups:

  zenith in the body frame            z (3) and z z (6)
  magnetic east and field line        e (3), b (3) and b b (6)
  velocity                            v (3)
  the boresight alone (no roll)       cosine of the boresight to the orbit normal, to the zenith, to the east, to the field
  all

Two readings, both out of fold by batch (cv_share of level_offset.py):
  between observations   the amplitude a(obs) of the first direction of the direct output, and the level of 26-100 keV
                         of the default product, on the means of the observation
  inside an observation  the amplitude of a stretch minus that of its observation, on the means of the stretch minus
                         those of the observation (the offset inside an observation is small, 0.46 % against 0.89 %
                         between; if the body-frame geometry drives the background it should show here as well)

Thresholds, written before the script was run on the data (as in level_offset.py and level_spaceweather.py):
  PROMISING    a group is a handle worth a card at an out-of-fold share of 0.30 or more
  CONTRIBUTES  at 0.10 or more that is also 3 of its errors from zero
  below both   the orientation in the local frame, as these means give it, is not the cause

Not covered: the Sun (no ephemeris here; the Sun angle of the boresight was read before and does not correlate), and
anything that needs the true field instead of a dipole.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import level_offset as L  # noqa: E402

PROMISING, CONTRIBUTES, SIGMAS = 0.30, 0.10, 3.0
COLS = ["time", "EHK.X", "EHK.Y", "EHK.Z", "Orbit.Vx", "Orbit.Vy", "Orbit.Vz", "Att.ATT_Quater.Q1", "Att.ATT_Quater.Q2", "Att.ATT_Quater.Q3", "EHK.SAT_LON"]
POLE = (np.radians(80.7), np.radians(-72.7))            # the north geomagnetic pole of the centred dipole (2020), latitude and longitude
NAMES = ([f"z{i}" for i in "xyz"] + [f"e{i}" for i in "xyz"] + [f"b{i}" for i in "xyz"] + [f"v{i}" for i in "xyz"]
         + [f"zz{i}" for i in ("xx", "yy", "zz", "xy", "xz", "yz")] + [f"bb{i}" for i in ("xx", "yy", "zz", "xy", "xz", "yz")] + ["x_normal"])
GROUPS = {"zenith in the body frame": ["zx", "zy", "zz", "zzxx", "zzyy", "zzzz", "zzxy", "zzxz", "zzyz"],
          "magnetic east and field line in the body frame": ["ex", "ey", "ez", "bx", "by", "bz", "bbxx", "bbyy", "bbzz", "bbxy", "bbxz", "bbyz"],
          "velocity in the body frame": ["vx", "vy", "vz"],
          "the boresight alone (to the orbit normal, zenith, east, field)": ["x_normal", "zx", "ex", "bx"]}
GROUPS["all"] = sorted({c for v in GROUPS.values() for c in v})


def to_body(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Inertial vectors in the body frame. q: the three stored components; the scalar is taken positive and the rotation
    is the inverse one (checked: this takes the pointing of EHK.RA, EHK.DEC to body +X within 2e-4)."""
    q0 = np.sqrt(np.clip(1 - (q ** 2).sum(1), 0, None))
    t = 2 * np.cross(-q, v)
    return v + q0[:, None] * t + np.cross(-q, t)


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def features(t) -> np.ndarray:
    r, v, q = t[["EHK.X", "EHK.Y", "EHK.Z"]].to_numpy(float), t[["Orbit.Vx", "Orbit.Vy", "Orbit.Vz"]].to_numpy(float), t[COLS[7:10]].to_numpy(float)
    rh = unit(r)
    gst = np.arctan2(r[:, 1], r[:, 0]) - np.radians(t["EHK.SAT_LON"].to_numpy(float))           # Earth-fixed to inertial
    m = np.c_[np.cos(POLE[0]) * np.cos(POLE[1] + gst), np.cos(POLE[0]) * np.sin(POLE[1] + gst), np.full(len(r), np.sin(POLE[0]))]
    b = unit(3 * (m * rh).sum(1, keepdims=True) * rh - m)
    e = unit(np.cross(m, rh))
    z, eb, bb, vb, nb = to_body(q, rh), to_body(q, e), to_body(q, b), to_body(q, unit(v)), to_body(q, unit(np.cross(r, v)))
    sec = lambda a: np.c_[a[:, 0] ** 2, a[:, 1] ** 2, a[:, 2] ** 2, a[:, 0] * a[:, 1], a[:, 0] * a[:, 2], a[:, 1] * a[:, 2]]  # noqa: E731
    return np.c_[z, eb, bb, vb, sec(z), sec(bb), nb[:, 0]]


def shares(X: dict, y: np.ndarray, groups: np.ndarray) -> dict:
    out = {}
    for gn, cols in GROUPS.items():
        s = L.cv_share(np.stack([X[c] for c in cols], 1), y, groups)
        if s["share"] is not None:
            s["promising"] = bool(s["share"] >= PROMISING)
            s["contributes"] = bool(s["share"] >= CONTRIBUTES and s["share"] >= SIGMAS * s["error"])
        out[gn] = s
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, default=Path("D:/NeuBacH/runs/0052-unified-against-trees"))
    ap.add_argument("--reduced", type=Path, default=Path("D:/NeuBacH/reduced3"))
    ap.add_argument("--stretches", type=Path, default=Path("out/harness/level_offset/stretches.npz"), help="the cache of level_offset.py")
    ap.add_argument("--out", type=Path, default=Path("out/harness/level_attitude"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    ids, card = L.observations(a.run)
    r = dict(np.load(a.stretches, allow_pickle=False))
    n_obs, ob, ns = len(ids), r["obs"], len(r["obs"])

    cache = a.out / "features.npz"
    if cache.exists():
        z = np.load(cache); FS, NS = z["sum"], z["n"]
    else:
        FS, NS = np.zeros((ns, len(NAMES))), np.zeros(ns)
        for o in np.unique(ob):
            files = sorted((a.reduced / ids[o]).glob("*_hk.parquet"))
            if not files:
                continue
            import pandas as pd
            t = pd.concat([pq.read_table(f, columns=COLS).to_pandas() for f in files])
            t = t[np.isfinite(t[COLS].to_numpy(float)).all(1)]
            tt = t["time"].to_numpy(float)
            F = features(t)
            for k in np.flatnonzero(ob == o):
                m = (tt >= r["start"][k]) & (tt <= r["end"][k])
                FS[k], NS[k] = F[m].sum(0), m.sum()
        np.savez_compressed(cache, sum=FS, n=NS)
    covered = NS >= 0.8 * r["seconds"]

    # ------------------------------------------------------------ per observation, as level_offset.py makes the amplitude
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
    fo, no, co = np.stack([np.bincount(ob, FS[:, j], n_obs) for j in range(len(NAMES))], 1), np.bincount(ob, NS, n_obs), np.bincount(ob, NS, n_obs) >= 0.8 * sec
    Xo = {c: np.where(co[oi], fo[oi, j] / np.maximum(no[oi], 1), np.nan) for j, c in enumerate(NAMES)}
    out = {"thresholds": {"promising": PROMISING, "contributes": CONTRIBUTES, "sigmas": SIGMAS},
           "sample": {"observations": int(len(oi)), "with_attitude": int(co[oi].sum()), "batches": int(batch.max() + 1), "amplitude_sd": float(amp.std(ddof=1)),
                      "stretches_covered": int(covered.sum()), "stretches": int(ns)},
           "features_over_the_observations": {c: {"mean": float(np.nanmean(v)), "sd": float(np.nanstd(v))} for c, v in Xo.items()}}
    out["between_observations"] = {"amplitude of the first direction, direct output": shares(Xo, amp, batch), "level of 26-100 keV, default product": shares(Xo, prod, batch)}
    out["correlations_amplitude"] = {c: L.corr(Xo[c], amp, batch) for c in NAMES}

    # ------------------------------------------------------------ inside an observation
    pos = np.full(n_obs, -1); pos[oi] = np.arange(len(oi))
    sk = (r["seconds"] >= L.MIN_STRETCH) & (pos[ob] >= 0) & (r["p"] > 0).all(1) & covered
    Fs, Vs = 100 * (r["s"][sk] / r["p"][sk] - 1), 1e4 * r["s"][sk] / r["p"][sk] ** 2
    a_s, _ = L.project(Fs, Vs, u)
    j = pos[ob[sk]]
    many = np.bincount(j, minlength=len(oi))[j] >= 2
    Xs = {c: (FS[sk, k] / np.maximum(NS[sk], 1) - Xo[c][j])[many] for k, c in enumerate(NAMES)}
    out["inside_an_observation"] = {"stretches": int(many.sum()), "amplitude_sd": float(np.std((a_s - amp[j])[many], ddof=1)),
                                    "features_sd": {c: float(np.nanstd(v)) for c, v in Xs.items()}, "groups": shares(Xs, (a_s - amp[j])[many], batch[j][many])}
    allg = [s for g in out["between_observations"].values() for s in g.values()] + list(out["inside_an_observation"]["groups"].values())
    out["verdict"] = {"largest_share": max((s["share"] for s in allg if s["share"] is not None), default=None), "promising": any(s.get("promising") for s in allg),
                      "contributes": any(s.get("contributes") for s in allg)}
    for k in ("between_observations",):
        for tn, g in out[k].items():
            print(tn, {gn: (round(s["share"], 3), round(s["error"], 3)) for gn, s in g.items() if s["share"] is not None})
    print("inside", {gn: (round(s["share"], 3), round(s["error"], 3)) for gn, s in out["inside_an_observation"]["groups"].items() if s["share"] is not None})
    print("verdict", out["verdict"], out["sample"])
    (a.out / "readings.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    BLUE, ORANGE, GREEN, GREY = "#0B5CAD", "#D97706", "#15803D", "#6B7280"
    short = {"zenith in the body frame": "天顶在本体系里的方向", "magnetic east and field line in the body frame": "磁东向与磁力线在本体系里的方向",
             "velocity in the body frame": "速度方向在本体系里", "the boresight alone (to the orbit normal, zenith, east, field)": "只用视轴（对轨道法向、天顶、磁东、磁力线）", "all": "以上全部"}
    fig, q = plt.subplots(figsize=(9.6, 4.4))
    ks = list(short); y = np.arange(len(ks))[::-1]
    rows = (("模型直接输出，观测之间", out["between_observations"]["amplitude of the first direction, direct output"], BLUE),
            ("默认产品 26–100 keV，观测之间", out["between_observations"]["level of 26-100 keV, default product"], ORANGE),
            ("直接输出，一次观测之内各段", out["inside_an_observation"]["groups"], GREEN))
    for dy, (lab, e, col) in zip((0.26, 0.0, -0.26), rows):
        q.barh(y + dy, [100 * (e[k]["share"] or 0) for k in ks], xerr=[100 * (e[k]["error"] or 0) for k in ks], height=0.24, color=col, label=lab, error_kw={"lw": 1, "ecolor": "#1F2937"})
    q.axvline(100 * PROMISING, color="#DC2626", lw=1, ls="--"); q.axvline(100 * CONTRIBUTES, color="#DC2626", lw=1, ls=":"); q.axvline(0, color=GREY, lw=0.8)
    q.set_yticks(y, [short[k] for k in ks], fontsize=9.5); q.set_xlabel("交叉验证下能解释的方差份额 (%)")
    q.set_title(f"卫星在当地坐标系里的朝向能解释多少水平偏移（{int(co[oi].sum())} 次空天区观测；虚线：10% 有贡献，30% 值得立卡）", fontsize=10.5, loc="left")
    q.legend(fontsize=8.5, loc="lower right"); q.grid(axis="x", color="#E5E7EB", lw=0.6); q.set_axisbelow(True)
    for side in ("top", "right"):
        q.spines[side].set_visible(False)
    fig.savefig(a.out / "level_attitude.png", dpi=170, bbox_inches="tight"); plt.close(fig)
    print("written", a.out / "readings.json")


if __name__ == "__main__":
    main()
