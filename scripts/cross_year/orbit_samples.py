"""Position and velocity of the satellite every 10 s of the recorded time, with osculating elements.

    python -I scripts/cross_year/orbit_samples.py <root> <id lists...>   -> <root>/orbit_samples.parquet
"""

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

REDUCED = Path("D:/NeuBacH/reduced2")
STEP = 10


def _one(path):
    cols = ["time", "Orbit.X", "Orbit.Y", "Orbit.Z", "Orbit.Vx", "Orbit.Vy", "Orbit.Vz", "EHK.SAT_LAT", "EHK.SAT_LON", "EHK.SAT_ALT"]
    h = pd.read_parquet(path, columns=cols).iloc[::STEP]
    r = h[["Orbit.X", "Orbit.Y", "Orbit.Z"]].to_numpy(float)
    v = h[["Orbit.Vx", "Orbit.Vy", "Orbit.Vz"]].to_numpy(float)
    ok = np.isfinite(r).all(1) & np.isfinite(v).all(1) & (np.linalg.norm(r, axis=1) > 6.0e6)
    h, r, v = h[ok], r[ok], v[ok]
    ang = np.cross(r, v)
    hn = np.linalg.norm(ang, axis=1)
    inc = np.arccos(ang[:, 2] / hn)
    node = np.arctan2(ang[:, 0], -ang[:, 1])
    rn = np.linalg.norm(r, axis=1)
    u = np.arctan2(r[:, 2] / np.sin(inc), r[:, 0] * np.cos(node) + r[:, 1] * np.sin(node))
    return pd.DataFrame({"time": h["time"].to_numpy(float), "exp_id": Path(path).name.split("_hk")[0], "r": rn, "inc": np.degrees(inc), "node": np.degrees(node) % 360,
                         "u": np.degrees(u) % 360, "ra": np.degrees(np.arctan2(r[:, 1], r[:, 0])) % 360, "lat_gc": np.degrees(np.arcsin(r[:, 2] / rn)),
                         "lat": h["EHK.SAT_LAT"].to_numpy(float), "lon": h["EHK.SAT_LON"].to_numpy(float), "alt": h["EHK.SAT_ALT"].to_numpy(float)})


if __name__ == "__main__":
    root = Path(sys.argv[1])
    ids = [i for f in sys.argv[2:] for i in Path(f).read_text().split()]
    files = [p for i in ids if (REDUCED / i / "DONE").exists() for p in sorted((REDUCED / i).glob("*_hk.parquet"))]
    with Pool(8) as pool:
        parts = pool.map(_one, files, chunksize=1)
    df = pd.concat(parts, ignore_index=True).sort_values("time", kind="stable").drop_duplicates("time", keep="first").reset_index(drop=True)
    df.to_parquet(root / "orbit_samples.parquet", index=False)
    print(f"{len(files)} exposures, {len(df)} samples -> {root / 'orbit_samples.parquet'}", flush=True)
