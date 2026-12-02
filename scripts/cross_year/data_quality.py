"""How much of the good time three oddities of the level-1 data touch (docs/backlog.md items 8, 9 and 11).

    python -I scripts/cross_year/data_quality.py <reduced directory> [...] --out <json> [--processes 8]

Per exposure, from the reduced files only:

  frozen     seconds in which EHK.SAT_LON and EHK.SAT_LAT stand still (the navigation receiver repeats its last fix)
             although the inertial position EHK.X moves; how many of them are good time, and how far the frozen
             longitude and latitude are from those of the inertial position (neubach.data.ehk);
  empty      detector-seconds inside the good time in which a science detector has no event at all (level-1 event
             intervals bridge gaps of up to a minute), and the live fraction written for them;
  ang_dist   seconds that the level-1 pointing offset (root of the squared differences of right ascension and
             declination, no cosine of the declination) puts beyond 0.04 degrees while the angle on the sky is within.
Observations rebuilt from the continuous data (attribute source_level "1K") are left out: they have none of the three.
"""

import argparse
import glob
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from neubach.data import ehk as E  # noqa: E402

SCIENCE = [d for d in range(18) if d != 16]
COLS = ["time", "EHK.X", "EHK.Y", "EHK.Z", "EHK.SAT_LON", "EHK.SAT_LAT", "EHK.RA", "EHK.DEC", "EHK.DLT_RA", "EHK.DLT_DEC", "EHK.ANG_DIST", "EHK.ELV"]


def one(h5_path: str) -> dict | None:
    with h5py.File(h5_path) as f:
        if f.attrs.get("source_level", "") == "1K":
            return None
        good = f["gti/good"][:].astype(bool)[:, SCIENCE]
        has = f["rates/all"][:][:, SCIENCE] > 0
        live = f["live"][:][:, SCIENCE]
        exp_id = str(f.attrs["exp_id"])
    hk = pd.read_parquet(h5_path.replace("_he.h5", "_hk.parquet"), columns=COLS)
    g = lambda c: hk[c].to_numpy(float)                                          # noqa: E731
    t = g("time")
    all_good = good.all(axis=1)
    out = {"exp_id": exp_id, "start": float(t[0]), "seconds": int(len(t)), "good": int(all_good.sum())}
    # 8: the position on the ground stands still while the satellite moves
    lon, lat = g("EHK.SAT_LON"), g("EHK.SAT_LAT")
    pos = np.stack([g("EHK.X"), g("EHK.Y"), g("EHK.Z")], -1)
    still = np.concatenate(([False], (np.diff(lon) == 0) & (np.diff(lat) == 0) & (np.linalg.norm(np.diff(pos, axis=0), axis=1) > 1000)))
    out["frozen"], out["frozen_good"] = int(still.sum()), int((still & all_good).sum())
    if still.any():
        ok = np.isfinite(pos).all(axis=1) & still
        lo, la, _ = E.geodetic(E.to_earth_fixed(pos[ok], E.mjd_utc(t[ok])))
        out["frozen_lon_off"] = float(np.nanmax(np.abs((lo - lon[ok] + 180) % 360 - 180)))
        out["frozen_lat_off"] = float(np.nanmax(np.abs(la - lat[ok])))
    # 9: good detector-seconds without a single event
    empty = good & ~has
    out["empty_det_seconds"] = int(empty.sum())
    out["empty_seconds_any"] = int(empty.any(axis=1).sum())
    out["empty_live"] = float(np.nanmedian(live[empty])) if empty.any() else None
    out["good_det_seconds"] = int(good.sum())
    # 11: pointing offset without the cosine of the declination
    ra0 = np.nanmedian(g("EHK.RA") - g("EHK.DLT_RA"))
    dec0 = np.nanmedian(g("EHK.DEC") - g("EHK.DLT_DEC"))
    sky = E.separation(E.direction(g("EHK.RA"), g("EHK.DEC")), E.direction([ra0], [dec0]))
    flat = g("EHK.ANG_DIST")
    out["dec"] = float(dec0)
    out["pointed_level1"] = int((flat <= 0.04).sum())
    out["pointed_sky"] = int((sky <= 0.04).sum())
    out["pointed_gained_above_limb"] = int(((sky <= 0.04) & (flat > 0.04) & (g("EHK.ELV") > 10)).sum())
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("reduced", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--processes", type=int, default=8)
    args = ap.parse_args()
    files = sorted(f for d in args.reduced for f in glob.glob(str(d / "*" / "*_he.h5")))
    with Pool(args.processes) as pool:
        rows = [r for r in pool.imap_unordered(one, files, chunksize=4) if r is not None]
    df = pd.DataFrame(rows).sort_values("start")
    args.out.write_text(json.dumps(df.to_dict("records"), indent=1))
    n, good = len(df), df.good.sum()
    print(f"{n} exposures, {df.seconds.sum()} s, good time {good} s")
    f = df[df.frozen > 10]
    print(f"frozen position: {len(f)} exposures with more than 10 s, {int(df.frozen.sum())} s in all, {int(df.frozen_good.sum())} s of good time ({df.frozen_good.sum() / good:.2%}); "
          f"largest offset {f.frozen_lon_off.max():.1f} deg in longitude, {f.frozen_lat_off.max():.1f} deg in latitude")
    e = df[df.empty_det_seconds > 0]
    print(f"good detector-seconds without an event: {int(df.empty_det_seconds.sum())} of {int(df.good_det_seconds.sum())} ({df.empty_det_seconds.sum() / df.good_det_seconds.sum():.3%}) in {len(e)} exposures; "
          f"seconds with at least one such detector {int(df.empty_seconds_any.sum())} ({df.empty_seconds_any.sum() / good:.3%} of the good time); median live fraction written there {e.empty_live.median():.3f}")
    gain = df.pointed_sky.sum() - df.pointed_level1.sum()
    print(f"pointing offset: {int(df.pointed_level1.sum())} s within 0.04 deg by level 1, {int(df.pointed_sky.sum())} s by the angle on the sky (+{gain / df.pointed_level1.sum():.2%}); "
          f"of the gain {int(df.pointed_gained_above_limb.sum())} s are above the limb")
    for lo, hi in ((0, 30), (30, 50), (50, 60), (60, 90)):
        m = (df.dec.abs() >= lo) & (df.dec.abs() < hi)
        if m.any():
            print(f"   |dec| {lo}-{hi}: {int(m.sum())} exposures, pointed seconds +{(df.pointed_sky[m].sum() / df.pointed_level1[m].sum() - 1):.2%}")


if __name__ == "__main__":
    main()
