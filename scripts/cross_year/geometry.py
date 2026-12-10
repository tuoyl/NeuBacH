"""Attitude relative to the Earth and to the geomagnetic field as inputs.

    python -I scripts/cross_year/geometry.py extract <root> <id lists...>   -> <root>/geometry.parquet
    python    scripts/cross_year/geometry.py analyse

The spectrum model knows where the satellite is, but of its attitude only the elevation
of the pointing above the Earth limb. Charged particles arrive unevenly (east-west effect,
pitch angle to the field line), and the mass around every detector is different, so the
background of a detector can depend on how the satellite is turned in the local frame.
Per second: the three body axes (X is the pointing) in the local frame up / east / north,
and their cosines to the field line of a centred dipole.
"""

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

REDUCED = Path("D:/NeuBacH/reduced2")
POLE_LAT, POLE_LON = np.radians(80.65), np.radians(-72.68)      # geomagnetic north pole of the dipole, 2020
NAMES = [f"{a}_{c}" for a in ("px", "py", "pz") for c in ("up", "east", "north", "b")]


def log(s=""):
    print(s, flush=True)


def _one(path):
    cols = ["time", "EHK.X", "EHK.Y", "EHK.Z", "EHK.SAT_LAT", "EHK.SAT_LON", "Att.ATT_Quater.Q1", "Att.ATT_Quater.Q2", "Att.ATT_Quater.Q3"]
    h = pd.read_parquet(path, columns=cols)
    r = h[["EHK.X", "EHK.Y", "EHK.Z"]].to_numpy(float)
    up = r / np.linalg.norm(r, axis=1, keepdims=True)
    east = np.cross([0.0, 0.0, 1.0], up)
    east /= np.linalg.norm(east, axis=1, keepdims=True)
    north = np.cross(up, east)
    x, y, z = (h[f"Att.ATT_Quater.Q{i}"].to_numpy(float) for i in (1, 2, 3))
    w = np.sqrt(np.clip(1 - x * x - y * y - z * z, 0, None))
    # columns of the rotation matrix: the body axes in the inertial frame (X checked against RA, Dec of the pointing)
    axes = {"px": np.stack([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)], axis=1),
            "py": np.stack([2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)], axis=1),
            "pz": np.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], axis=1)}
    # field line of a centred dipole in the local frame
    lat, lon = np.radians(h["EHK.SAT_LAT"].to_numpy(float)), np.radians(h["EHK.SAT_LON"].to_numpy(float))
    m = np.array([np.cos(POLE_LAT) * np.cos(POLE_LON), np.cos(POLE_LAT) * np.sin(POLE_LON), np.sin(POLE_LAT)])
    u_e = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=1)
    e_e = np.stack([-np.sin(lon), np.cos(lon), np.zeros_like(lon)], axis=1)
    n_e = np.stack([-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)], axis=1)
    b = np.stack([-2 * (u_e @ m), e_e @ m, n_e @ m], axis=1)       # up, east, north
    b /= np.linalg.norm(b, axis=1, keepdims=True)
    out = {"time": h["time"].to_numpy()}
    for name, a in axes.items():
        loc = np.stack([(a * up).sum(1), (a * east).sum(1), (a * north).sum(1)], axis=1)
        for k, c in enumerate(("up", "east", "north")):
            out[f"{name}_{c}"] = loc[:, k].astype(np.float32)
        out[f"{name}_b"] = (loc * b).sum(1).astype(np.float32)
    return pd.DataFrame(out)


def extract(root, id_lists):
    ids = [i for f in id_lists for i in Path(f).read_text().split()]
    files = [p for i in ids if (REDUCED / i / "DONE").exists() for p in sorted((REDUCED / i).glob("*_hk.parquet"))]
    with Pool(8) as pool:
        parts = pool.map(_one, files, chunksize=1)
    df = pd.concat(parts, ignore_index=True).sort_values("time", kind="stable").drop_duplicates("time", keep="first").reset_index(drop=True)
    df.to_parquet(root / "geometry.parquet", index=False)
    log(f"{len(files)} exposures, {len(df)} s -> {root / 'geometry.parquet'}")


def analyse():
    from scipy import stats

    sys.path.insert(0, str(Path(__file__).parent))
    from run import ROOT, make_split

    from neubach.data import dataset as D
    from neubach.eval.systematics import background_systematics, intrinsic_dispersion
    from neubach.models import baseline as B
    from neubach.models import spectrum as SP

    df = pd.read_parquet(ROOT / "table.parquet")
    geo = pd.read_parquet(ROOT / "geometry.parquet")
    assert (geo.time.to_numpy() == df.time.to_numpy()).all()
    for c in NAMES:
        df[c] = geo[c].to_numpy()
    split = make_split(df, "cross")
    kev = D.pi_to_kev(D.SPEC_EDGES)
    base = SP.features(df)
    sets = {"current inputs": base,
            "+ pointing in the local frame and to the field": base + [c for c in NAMES if c.startswith("px")],
            "+ all three body axes": base + NAMES}
    good = df.mask_good.to_numpy()
    oid = df.obsid.to_numpy()
    live = df.live.to_numpy(float)
    out = {}
    for p in ("valid", "test"):
        rows = good & (split == p).to_numpy()
        expo = pd.Series(live[rows]).groupby(oid[rows]).sum()
        out[p] = (rows, expo.index[expo >= 300])
    resid = {}
    for band, m in (("26-100 keV", kev[1:] <= 102.5), ("100-250 keV", kev[:-1] >= 102.5)):
        df["t_band"] = df[[f"s_{i:02d}" for i in np.flatnonzero(m)]].sum(axis=1)
        y = df.t_band.to_numpy(float)
        log(f"\n{band}")
        for name, feats in sets.items():
            booster, pred = B.fit_band(df, split, None, feats, target="t_band")
            line = f"   {name:48s} trees {booster.best_iteration:4d} |"
            for p, (rows, keep) in out.items():
                o = pd.Series(y[rows]).groupby(oid[rows]).sum().loc[keep].to_numpy()
                q = pd.Series(pred[rows]).groupby(oid[rows]).sum().loc[keep].to_numpy()
                r = intrinsic_dispersion((o - q) / q, 1 / np.sqrt(q))
                order = np.argsort(df.time.to_numpy()[rows])
                k1 = background_systematics(y[rows][order], pred[rows][order], live[rows][order], 1000)
                line += f" {p}: bias {100 * r.bias:+.2f}% sys/obs {100 * r.sigma_sys:.2f}% 1 ks {100 * k1.sigma_sys:.2f}% |"
                if p == "test":
                    resid[(band, name)] = pd.Series((o - q) / q, index=keep)
            log(line)
            if name != "current inputs":
                gain = pd.Series(booster.feature_importance("gain"), index=feats)
                new = gain[[c for c in feats if c in NAMES]].sort_values(ascending=False)
                log(f"      share of the gain of the trees in the new inputs: {100 * new.sum() / gain.sum():.1f}%; largest: "
                    + ", ".join(f"{c} {100 * v / gain.sum():.1f}%" for c, v in new.head(4).items()))
    # what the residual of the current inputs follows, per observation
    rows, keep = out["test"]
    r0 = resid[("26-100 keV", "current inputs")]
    means = df.loc[rows, NAMES].groupby(oid[rows]).mean().loc[keep]
    spread = df.loc[rows, NAMES].groupby(oid[rows]).std().loc[keep]
    log("\nresidual of an observation (26-100 keV, current inputs) against the mean attitude over its good time: rank correlation (chance probability)")
    log("   " + "  ".join(f"{c} {stats.spearmanr(means[c], r0)[0]:+.2f} ({stats.spearmanr(means[c], r0)[1]:.2f})" for c in NAMES))
    log("   scatter of the attitude inside an observation (median over observations): " + "  ".join(f"{c} {spread[c].median():.2f}" for c in NAMES))
    pd.DataFrame({f"{b} | {n}": v for (b, n), v in resid.items()}).to_csv(ROOT / "geometry_residuals.csv")


if __name__ == "__main__":
    if sys.argv[1] == "extract":
        extract(Path(sys.argv[2]), sys.argv[3:])
    else:
        analyse()
