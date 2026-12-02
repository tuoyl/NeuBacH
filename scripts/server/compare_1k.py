"""Compare an observation rebuilt from the continuous data with its reduction from level 1, second by second.

    python3 compare_1k.py <level-1 reduced dir>/<ObsID> <rebuilt dir>/<ObsID> [...pairs] [--json <file>]

Both must cover the same seconds (the rebuilt one is made with the TSTART and TSTOP of the level-1 exposure). Printed
per pair: whether the count cubes and the rate arrays are equal, the masks of the screening (seconds that differ), the
live time, and for every column of the housekeeping table the number of seconds that differ and the largest difference.
Columns present on one side only are listed. Nothing is written but the optional summary.
"""

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

LOOSE = {"EHK.ELV": 0.2, "EHK.DYE_ELV": 0.3, "EHK.NTE_ELV": 0.3, "EHK.COR": 0.05, "EHK.RA": 0.02, "EHK.DEC": 0.02, "EHK.ANG_DIST": 0.01,
         "EHK.T_SAA": 5, "EHK.TN_SAA": 5, "EHK.SUN_ANG": 3.0, "EHK.SAT_ALT": 1.0, "EHK.SAT_LON": 1e-4, "EHK.SAT_LAT": 1e-4,
         "EHK.X": 3e4, "EHK.Y": 3e4, "EHK.Z": 3e4, "Orbit.X": 3e4, "Orbit.Y": 3e4, "Orbit.Z": 3e4, "Orbit.Vx": 30, "Orbit.Vy": 30, "Orbit.Vz": 30,
         "Orbit.Lon": 0.2, "Orbit.Lat": 0.2, "Orbit.Alt": 300}


def one(ref_dir: Path, new_dir: Path) -> dict:
    out = {"obsid": ref_dir.name}
    refs, news = sorted(ref_dir.glob("*_he.h5")), sorted(new_dir.glob("*_he.h5"))
    if len(refs) != 1 or len(news) != 1:
        return out | {"status": f"{len(refs)} level-1 exposures, {len(news)} rebuilt: not compared"}
    with h5py.File(refs[0]) as a, h5py.File(news[0]) as b:
        ta, tb = a["time"][:], b["time"][:]
        out["seconds"] = [int(len(ta)), int(len(tb))]
        if not np.array_equal(ta, tb):
            return out | {"status": "different seconds"}
        out["events"] = [int(a.attrs["n_events"]), int(b.attrs["n_events"])]
        cubes = {}
        for k in a["counts"]:
            x, y = a[f"counts/{k}"], b[f"counts/{k}"]
            differ, total = 0, [0, 0]
            for i in range(0, len(ta), 2048):
                u, v = x[i:i + 2048], y[i:i + 2048]
                differ += int((u != v).sum())
                total[0] += int(u.sum(dtype=np.int64))
                total[1] += int(v.sum(dtype=np.int64))
            cubes[k] = {"cells_differ": differ, "counts": total}
        out["cubes"] = cubes
        out["rates"] = {k: int((a[f"rates/{k}"][:] != b[f"rates/{k}"][:]).sum()) for k in a["rates"]}
        out["pulse_width_equal"] = bool(np.array_equal(a["pulse_width"][:], b["pulse_width"][:]))
        g = {}
        for k in a["gti"]:
            u, v = a[f"gti/{k}"][:], b[f"gti/{k}"][:]
            g[k] = {"differ": int((u != v).sum()), "of": int(u.size)}
            if k == "evt":
                g[k]["full_differ"] = int(((u >= 1) != (v >= 1)).sum())
                g[k]["largest"] = float(np.abs(u - v).max())
            if k == "good":
                g[k]["level1"], g[k]["rebuilt"] = int(u[:, 0].sum()), int(v[:, 0].sum())
        out["gti"] = g
        la, lb = a["live"][:], b["live"][:]
        out["live"] = {"nan_differ": int((np.isnan(la) != np.isnan(lb)).sum()), "largest": float(np.nanmax(np.abs(la - lb)))}
    ha, hb = pd.read_parquet(str(refs[0]).replace("_he.h5", "_hk.parquet")), pd.read_parquet(str(news[0]).replace("_he.h5", "_hk.parquet"))
    out["columns"] = {"level1": int(ha.shape[1]), "rebuilt": int(hb.shape[1]), "only_level1": sorted(set(ha) - set(hb)), "only_rebuilt": sorted(set(hb) - set(ha))}
    cols, exact = {}, 0
    for c in ha.columns:
        if c not in hb or c == "time":
            continue
        u, v = ha[c].to_numpy(float), hb[c].to_numpy(float)
        if c == "EHK.SAT_LON" or c == "EHK.RA":
            d = np.abs((u - v + 180.0) % 360.0 - 180.0)
        else:
            d = np.abs(u - v)
        nan = int((np.isnan(u) != np.isnan(v)).sum())
        tol = LOOSE.get(c, 0.0)
        n = int(np.nansum(d > tol))
        if n == 0 and nan == 0 and tol == 0:
            exact += 1
            continue
        cols[c] = {"differ": n, "nan_differ": nan, "largest": float(np.nanmax(d)) if np.isfinite(d).any() else None, "tolerance": tol,
                   "median": float(np.nanmedian(d)) if np.isfinite(d).any() else None}
    out["columns"]["equal"] = exact
    out["columns"]["not_equal"] = cols
    for name, ok in (("ELV>10", lambda h: h["EHK.ELV"] > 10), ("COR>8", lambda h: h["EHK.COR"] > 8), ("SAA_FLAG", lambda h: h["EHK.SAA_FLAG"] == 0),
                     ("T_SAA>300", lambda h: h["EHK.T_SAA"] > 300), ("TN_SAA>300", lambda h: h["EHK.TN_SAA"] > 300), ("ANG_DIST<=0.04", lambda h: h["EHK.ANG_DIST"] <= 0.04),
                     ("SUNSHINE", lambda h: h["EHK.SUNSHINE"])):
        out.setdefault("selections_differ", {})[name] = int((ok(ha).to_numpy() != ok(hb).to_numpy()).sum())
    out["status"] = "compared"
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+", type=Path)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    if len(args.dirs) % 2:
        sys.exit("pairs of directories")
    rows = [one(a, b) for a, b in zip(args.dirs[::2], args.dirs[1::2])]
    for r in rows:
        print(json.dumps(r))
    if args.json:
        args.json.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
