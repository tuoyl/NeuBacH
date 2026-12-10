"""The SAA region of the level-1 SAA flag, measured from reduced level-1 observations.

    python -I scripts/server/saa_region.py <reduced dir> [<reduced dir> ...] --out src/neubach/data/saa_region.csv

Every change of ``EHK.SAA_FLAG`` between two consecutive seconds gives a point of the boundary (half-way between the
two positions). The points near the region (the flag is also set in short high-latitude intervals on storm days, far
from it) are ordered around an inner point, outliers are dropped, and the mean of every five neighbours is a vertex.
The orbit does not reach south of -43.2 degrees: the two ends of the chain are continued to -60 as straight lines with
the slope of the lowest part of each side.
Longitude is unwrapped to 150..510 so that the region (265..391) does not cross the seam.
"""

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter

CENTRE = (325.0, -25.0)      # a point inside
KX = 0.6                     # weight of longitude against latitude when ordering by angle
GROUP = 5
SOUTH = -42.0                # points south of this are at the turning point of the orbit and not used


def crossings(files) -> pd.DataFrame:
    rows = []
    for f in files:
        try:
            h = pd.read_parquet(f, columns=["time", "EHK.SAT_LON", "EHK.SAT_LAT", "EHK.SAA_FLAG"]).astype("f8")
        except Exception as e:                                                   # a table without these columns
            print("skipped", f, type(e).__name__)
            continue
        t, lon, lat, s = (h[c].to_numpy() for c in h.columns)
        for k in np.flatnonzero((np.diff(s) != 0) & (np.diff(t) == 1)):
            step = (lon[k + 1] - lon[k] + 180) % 360 - 180
            rows.append((t[k], (lon[k] + step / 2) % 360, (lat[k] + lat[k + 1]) / 2))
    c = pd.DataFrame(rows, columns=["t", "lon", "lat"])
    c["u"] = np.where(c.lon < 150, c.lon + 360, c.lon)
    return c


def polygon(c: pd.DataFrame) -> np.ndarray:
    m = c[(c.u > 255) & (c.u < 400) & (c.lat < 8) & (c.lat > SOUTH)].copy()
    m["th"] = np.arctan2(m.lat - CENTRE[1], (m.u - CENTRE[0]) * KX)
    m["r"] = np.hypot(m.lat - CENTRE[1], (m.u - CENTRE[0]) * KX)
    m = m.sort_values("th").reset_index(drop=True)
    m = m[np.abs(m.r - median_filter(m.r.to_numpy(), 11, mode="nearest")) < 0.6].reset_index(drop=True)
    g = m.groupby(m.index // GROUP).agg(u=("u", "mean"), lat=("lat", "mean"), th=("th", "mean"))
    v, th = g[["u", "lat"]].to_numpy(), g.th.to_numpy()
    k = int(np.argmax(np.diff(np.concatenate([th, [th[0] + 2 * np.pi]]))))       # the opening in the south
    v = np.roll(v, -(k + 1), axis=0)
    # continue the two sides to -60 with the slope of the lowest 8 degrees of each side (all crossings there, clipped twice)
    def slope(side):
        e = c[(c.lat < SOUTH + 7) & (c.lat > -43.3) & (np.abs(c.u - side[0] - (c.lat - side[1]) * 0.65 * np.sign(325 - side[0]) * -1) < 2.5)]
        keep = np.ones(len(e), bool)
        for _ in range(3):
            b, a = np.polyfit(e.lat[keep], e.u[keep], 1)
            keep = np.abs(e.u - (a + b * e.lat)) < 0.3
        return b, int(keep.sum())
    ends = []
    for side in (v[-1], v[0]):
        b, n = slope(side)
        print(f"side ending at {side.round(2)}: {n} crossings, {b:+.3f} degrees of longitude per degree of latitude")
        ends.append([side[0] + b * (-60 - side[1]), -60.0])
    return np.vstack([v, ends])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("reduced", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    files = sorted(f for d in args.reduced for f in glob.glob(str(d / "*" / "*_hk.parquet")))
    c = crossings(files)
    p = polygon(c)
    head = (f"SAA region of the level-1 SAA flag: longitude (unwrapped to 150..510), latitude; {len(p)} vertices\n"
            f"measured by scripts/server/saa_region.py from {len(c)} changes of the flag in {len(files)} exposures, "
            f"{pd.Timestamp('2012-01-01') + pd.Timedelta(seconds=float(c.t.min())):%Y-%m} to {pd.Timestamp('2012-01-01') + pd.Timedelta(seconds=float(c.t.max())):%Y-%m}")
    np.savetxt(args.out, p, fmt="%.3f", delimiter=",", header=head)
    print(f"{len(files)} exposures, {len(c)} changes of the flag, {len(p)} vertices -> {args.out}")


if __name__ == "__main__":
    main()
