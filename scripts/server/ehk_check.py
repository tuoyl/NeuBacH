"""Compare the recomputed EHK columns (neubach.data.ehk) with those of reduced level-1 observations.

    python -I scripts/server/ehk_check.py <reduced dir> [...] [--every 5] [--out <csv>]

The level-1 table holds the inertial position (EHK.X/Y/Z), the position on the ground (EHK.SAT_*) and the pointing
(Att.ATT_Pointing); the first is turned into the Earth-fixed frame so that the module is fed what the continuous
data give it. One line per exposure: the largest and the typical difference of every column, and the number of
seconds on which the selections of the reduction (ELV > 10, COR > 8, SAA flag, the two timers) come out differently.
The timers are compared after the first passage inside the exposure (before it the level-1 value looks back beyond the file).
"""

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from neubach.data import ehk as E  # noqa: E402

COLS = ["time"] + ["EHK." + c for c in "X Y Z SAT_ALT SAT_LON SAT_LAT ELV DYE_ELV NTE_ELV RA DEC ANG_DIST COR SAA_FLAG T_SAA TN_SAA SUN_ANG SUNSHINE".split()] \
    + ["Att.ATT_Pointing." + c for c in ("Ra", "Dec", "Delta")]


def one(f, every):
    hk = pd.read_parquet(f, columns=COLS).dropna().reset_index(drop=True)
    t = hk["time"].to_numpy(float)
    g = lambda c: hk[c].to_numpy(float)                                          # noqa: E731
    still = int((np.abs(np.diff(g("EHK.SAT_LAT"))) + np.abs(np.diff(g("EHK.SAT_LON"))) == 0).sum())
    if still > 10:              # the position on the ground stands still in this level-1 file: nothing to compare with
        return {"exposure": Path(f).name.split("_hk")[0], "frozen": still}
    fixed = E.to_earth_fixed(np.stack([g("EHK.X"), g("EHK.Y"), g("EHK.Z")], -1), E.mjd_utc(t))
    orbit = {"Time": t, "X": fixed[:, 0], "Y": fixed[:, 1], "Z": fixed[:, 2], "Lon": g("EHK.SAT_LON"), "Lat": g("EHK.SAT_LAT"), "Alt": g("EHK.SAT_ALT")}
    att = {"Time": t, "Ra": g("Att.ATT_Pointing.Ra"), "Dec": g("Att.ATT_Pointing.Dec"), "Delta": g("Att.ATT_Pointing.Delta")}
    grid = t[::every]
    new = E.ehk_columns(grid, orbit, att)
    ref = {c: g(c)[::every] for c in COLS[1:19]}
    row = {"exposure": Path(f).name.split("_hk")[0], "date": str(pd.Timestamp("2012-01-01") + pd.Timedelta(seconds=float(t[0])))[:10], "seconds": len(grid)}
    for c in ("ELV", "COR", "SUN_ANG"):
        d = new[f"EHK.{c}"] - ref[f"EHK.{c}"]
        row[f"{c}_max"], row[f"{c}_p99"] = np.nanmax(np.abs(d)), np.nanpercentile(np.abs(d), 99)
    for c in ("DYE_ELV", "NTE_ELV"):
        a, b = new[f"EHK.{c}"], ref[f"EHK.{c}"]
        both = (a < 199) & (b < 199)
        row[f"{c}_flag_differs"] = int(((a >= 199) != (b >= 199)).sum())
        row[f"{c}_off_by_0.3"] = int((np.abs(a - b)[both] > 0.3).sum())
        row[f"{c}_p99"] = np.percentile(np.abs(a - b)[both], 99) if both.any() else 0.0
    row["SUNSHINE_differs"] = int((new["EHK.SUNSHINE"] != ref["EHK.SUNSHINE"]).sum())
    row["SAA_differs"] = int((new["EHK.SAA_FLAG"] != ref["EHK.SAA_FLAG"]).sum())
    s = g("EHK.SAA_FLAG")
    first = np.flatnonzero(s == 1)
    after = grid > t[first[0]] if len(first) else np.zeros(len(grid), bool)
    before = grid < t[first[-1]] if len(first) else np.zeros(len(grid), bool)
    dt, dn = (new["EHK.T_SAA"] - ref["EHK.T_SAA"])[after], (new["EHK.TN_SAA"] - ref["EHK.TN_SAA"])[before]
    row["T_SAA_off_by_5s"], row["TN_SAA_off_by_5s"] = int((np.abs(dt) > 5).sum()), int((np.abs(dn) > 5).sum())
    row["T_SAA_p99"] = np.nanpercentile(np.abs(dt), 99) if len(dt) else 0.0
    sel = lambda v: (v["EHK.ELV"] > 10) & (v["EHK.COR"] > 8) & (v["EHK.SAA_FLAG"] == 0)   # noqa: E731
    row["selection_differs"] = int((sel(new) != sel(ref)).sum())
    row["selected"] = int(sel(ref).sum())
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("reduced", nargs="+", type=Path)
    ap.add_argument("--every", type=int, default=5, help="take every n-th second")
    ap.add_argument("--step", type=int, default=1, help="take every n-th exposure")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    files = sorted(f for d in args.reduced for f in glob.glob(str(d / "*" / "*_hk.parquet")))[::args.step]
    rows = []
    for f in files:
        try:
            rows.append(one(f, args.every))
        except Exception as e:
            print("failed", f, type(e).__name__, e)
    df = pd.DataFrame(rows)
    if "frozen" in df:
        print(f"{int(df.frozen.notna().sum())} exposures left out, their level-1 position on the ground stands still: {df[df.frozen.notna()].exposure.tolist()}")
        df = df[df.frozen.isna()].drop(columns="frozen")
    if args.out:
        df.to_csv(args.out, index=False)
    n = df.seconds.sum()
    print(f"{len(df)} exposures, {n} seconds compared (every {args.every})")
    for c in ("ELV", "COR", "SUN_ANG"):
        print(f"  {c}: largest difference {df[c + '_max'].max():.4f}, median of the per-exposure 99% {df[c + '_p99'].median():.4f}")
    for c in ("DYE_ELV", "NTE_ELV"):
        print(f"  {c}: in-view flag differs on {df[c + '_flag_differs'].sum()} s ({df[c + '_flag_differs'].sum() / n:.2%}), off by > 0.3 deg on {df[c + '_off_by_0.3'].sum()} s ({df[c + '_off_by_0.3'].sum() / n:.2%})")
    for c in ("SUNSHINE_differs", "SAA_differs", "T_SAA_off_by_5s", "TN_SAA_off_by_5s", "selection_differs"):
        print(f"  {c}: {df[c].sum()} s ({df[c].sum() / n:.3%}); exposures with any: {(df[c] > 0).sum()}")
    print(f"  seconds passing ELV > 10, COR > 8, no SAA in level 1: {df.selected.sum()}")


if __name__ == "__main__":
    main()
