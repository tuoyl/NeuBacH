"""Compact continuous housekeeping of one day, for the dose history (neubach.physics.history): the particle monitor,
the position and the SAA flag in steps of 10 s. No detector counts are read, so nothing about a source (and nothing
about sealed or unpublished observations) goes into the table; only the charged-particle environment and the orbit do.

    python3 housekeeping_day.py <yyyymmdd> [...] --work ~/tuoyl     writes <work>/hk/<yyyymmdd>.parquet

Input is the daily continuous product (1T: HE-PM, Orbit, SAA-Info) when all three are there and readable, otherwise
the hourly 1K (HE-PM, Orbit; it has no SAA-Info, the flag is then NaN). The newest version of each file is used. The
archive is only read. 1T ``HE-PM`` is per second; the three counters are summed over 10 s, ``pm_n`` is the number of
seconds with data in the bin (so the rate is pm/pm_n; a bin with pm_n = 0 has no data and is left out).
"""

import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits

T1 = Path("/hxmtfs/data/Archive/1T")
K1 = Path("/hxmtfs/data/Archive_tmp/1K")
VER = re.compile(r"_V(\d+)_")
STEP = 10


def newest(files):
    best = {}
    for p in files:
        m = VER.search(p.name)
        key, v = VER.sub("_V*_", p.name), int(m[1]) if m else 0
        if key not in best or v > best[key][0]:
            best[key] = (v, p)
    return sorted(p for _, p in best.values())


def read(files, columns, hdu=1):
    out = []
    for p in files:
        with fits.open(p, memmap=False) as h:
            t = h[hdu].data
            out.append(pd.DataFrame({c: np.asarray(t[c]).astype("f8") for c in columns}))
    return pd.concat(out, ignore_index=True).drop_duplicates("Time").sort_values("Time").reset_index(drop=True)


def one_t(day: str):
    base = T1 / f"Y{day[:4]}"
    dirs = sorted(base.glob(f"{day}-*"))
    if not dirs:
        return None
    f = list(dirs[0].iterdir())
    get = lambda kind: newest([p for p in f if f"_{kind}_" in p.name])           # noqa: E731
    pm, orb, saa = get("HE-PM"), get("Orbit"), get("SAA-Info")
    if not (pm and orb):
        return None
    out = [read(pm, ["Time", "Cnt_PM_0", "Cnt_PM_1", "Cnt_PM_2"]), read(orb, ["Time", "Lon", "Lat", "Alt"])]
    return out + [read(saa, ["Time", "SAA"]) if saa else None, "1T"]


def one_k(day: str):
    base = K1 / f"Y{day[:6]}"
    dirs = sorted(base.glob(f"{day}-*"))
    if not dirs:
        return None
    f = list(dirs[0].iterdir())
    pm = newest([p for p in f if "_HE-PM_" in p.name])
    orb = newest([p for p in f if "_Orbit_" in p.name])
    if not (pm and orb):
        return None
    return [read(pm, ["Time", "Cnt_PM_0", "Cnt_PM_1", "Cnt_PM_2"]), read(orb, ["Time", "Lon", "Lat", "Alt"]), None, "1K"]


def build(day: str) -> tuple[pd.DataFrame, str] | None:
    got = None
    for reader in (one_t, one_k):
        try:
            got = reader(day)
        except (OSError, KeyError, TypeError, ValueError) as e:
            print(f"  {day} {reader.__name__}: {type(e).__name__} {str(e)[:80]}", flush=True)
        if got is not None:
            break
    if got is None:
        return None
    pm, orb, saa, source = got
    pm = pm[(pm.iloc[:, 1:] >= 0).all(axis=1) & np.isfinite(pm.Time)]               # negative counts are bad records
    bin0 = (pm.Time // STEP).astype("int64")
    g = pm.groupby(bin0)
    tab = pd.DataFrame({"t": g.Time.size().index * STEP, "pm0": g.Cnt_PM_0.sum(), "pm1": g.Cnt_PM_1.sum(), "pm2": g.Cnt_PM_2.sum(),
                        "pm_n": g.Time.size()}).reset_index(drop=True)
    o = orb.drop_duplicates("Time")
    mid = tab.t + STEP / 2
    for c in ("Lon", "Lat", "Alt"):
        tab[c.lower()] = np.interp(mid, o.Time, np.unwrap(o[c], period=360) if c == "Lon" else o[c], left=np.nan, right=np.nan).astype("f4")
    tab["lon"] = (tab.lon + 180) % 360 - 180
    tab["saa"] = np.interp(mid, saa.Time, saa.SAA.clip(0, 1), left=np.nan, right=np.nan).astype("f4") if saa is not None else np.float32("nan")
    for c in ("pm0", "pm1", "pm2"):
        tab[c] = tab[c].astype("u4")
    tab["pm_n"] = tab.pm_n.astype("u1")
    return tab, source


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("day", nargs="+")
    ap.add_argument("--work", type=Path, required=True)
    args = ap.parse_args()
    out = args.work / "hk"
    out.mkdir(exist_ok=True)
    for day in args.day:
        t = time.perf_counter()
        f = out / f"{day}.parquet"
        if f.exists():
            print(day, "skipped", flush=True)
            continue
        got = build(day)
        if got is None:
            print(day, "no data", flush=True)
            continue
        tab, source = got
        tab.attrs = {}
        part = out / f".{day}.part"
        tab.to_parquet(part, index=False)
        part.rename(f)
        print(day, source, f"{len(tab)} bins, {int(tab.pm_n.sum())} s, PM mean {(tab.pm0.sum() + tab.pm1.sum() + tab.pm2.sum()) / max(1, tab.pm_n.sum()) / 3:.2f}/s,"
              f" SAA {np.nanmean(tab.saa) if tab.saa.notna().any() else float('nan'):.3f}, {time.perf_counter() - t:.1f} s", flush=True)
    sys.exit(0)


if __name__ == "__main__":
    main()
