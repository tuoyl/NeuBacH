"""The particle monitor of the time before the continuous housekeeping is readable (2017-06 to 2018-12), from the
per-exposure level-1 files (1L: <exposure>/HE/*_HE-PM_*; the continuous 1T and 1K of those years are not readable for
this account). Only the monitor, the clock and the orbit are read: no detector counts, so nothing about a source.

    python3 pm_exposures.py <list of HE-PM paths> <first yyyymm> <last yyyymm> --work ~/tuoyl

The list is the output of ``find <1L>/A01 -mindepth 5 -maxdepth 5 -name '*HE-PM*' -printf '%M %s %p\\n'`` (permission,
size, path); files this account cannot read are skipped, of several versions of an exposure the newest is taken.
Writes <work>/hk_1l/<yyyymm>.parquet, one table per month in the layout of housekeeping_day.py (10 s steps: t, pm0,
pm1, pm2, pm_n, lon, lat, alt; saa is NaN, the exposures carry no SAA-Info) plus ``exposure`` (index into
<work>/hk_1l/exposures.txt). Exposures overlap by a few seconds at most; a step that two exposures share keeps the one
with more seconds.
"""
import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits

STEP = 10
VER = re.compile(r"_V(\d+)_")
EPOCH = pd.Timestamp("2012-01-01")


def table(path: Path):
    with fits.open(path, memmap=False) as h:
        d = h[1].data
        pm = pd.DataFrame({c: np.asarray(d[c]).astype("f8") for c in ("Time", "Cnt_PM_0", "Cnt_PM_1", "Cnt_PM_2")})
    pm = pm.drop_duplicates("Time")
    pm = pm[(pm.iloc[:, 1:] >= 0).all(axis=1) & np.isfinite(pm.Time)]
    if pm.empty:
        return None
    g = pm.groupby((pm.Time // STEP).astype("int64"))
    tab = pd.DataFrame({"t": g.Time.size().index * STEP, "pm0": g.Cnt_PM_0.sum(), "pm1": g.Cnt_PM_1.sum(), "pm2": g.Cnt_PM_2.sum(),
                        "pm_n": g.Time.size()}).reset_index(drop=True)
    for c in ("lon", "lat", "alt"):
        tab[c] = np.float32("nan")
    orbit = sorted(path.parent.parent.glob("ACS/*_Orbit_*"))
    if orbit:
        try:
            with fits.open(orbit[-1], memmap=False) as h:
                d = h[1].data
                o = pd.DataFrame({c: np.asarray(d[c]).astype("f8") for c in ("Time", "Lon", "Lat", "Alt")}).drop_duplicates("Time").sort_values("Time")
            mid = tab.t + STEP / 2
            for c in ("Lon", "Lat", "Alt"):
                tab[c.lower()] = np.interp(mid, o.Time, np.unwrap(o[c], period=360) if c == "Lon" else o[c], left=np.nan, right=np.nan).astype("f4")
            tab["lon"] = (tab.lon + 180) % 360 - 180
        except (OSError, KeyError, TypeError, ValueError):
            pass
    return tab


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("list", type=Path)
    ap.add_argument("first")
    ap.add_argument("last")
    ap.add_argument("--work", type=Path, required=True)
    a = ap.parse_args()
    out = a.work / "hk_1l"
    out.mkdir(exist_ok=True)
    best = {}
    for line in a.list.read_text().splitlines():
        perm, _, path = line.split(" ", 2)
        p = Path(path)
        month = p.parent.parent.name.split("-")[1][:6]                   # <exposure>-<yyyymmdd>-..
        if perm[4] != "r" or not a.first <= month <= a.last:             # group may not read
            continue
        m = VER.search(p.name)
        key, v = VER.sub("_V*_", p.name), int(m[1]) if m else 0
        if key not in best or v > best[key][0]:
            best[key] = (v, p)
    files = sorted(p for _, p in best.values())
    print(f"{len(files)} exposures to read", flush=True)
    parts, names, t0 = [], [], time.perf_counter()
    for n, p in enumerate(files):
        try:
            tab = table(p)
        except (OSError, KeyError, TypeError, ValueError) as e:
            print(f"  {p.name}: {type(e).__name__} {str(e)[:80]}", flush=True)
            continue
        if tab is None:
            continue
        tab["exposure"] = np.int32(len(names))
        names.append(p.parent.parent.name)
        parts.append(tab)
        if n % 200 == 0:
            print(f"  {n} read, {time.perf_counter() - t0:.0f} s", flush=True)
    d = pd.concat(parts, ignore_index=True).sort_values(["t", "pm_n"]).drop_duplicates("t", keep="last").reset_index(drop=True)
    for c in ("pm0", "pm1", "pm2"):
        d[c] = d[c].astype("u4")
    d["pm_n"] = d.pm_n.astype("u1")
    d["saa"] = np.float32("nan")
    (out / "exposures.txt").write_text("\n".join(names) + "\n")
    month = (EPOCH + pd.to_timedelta(d.t, unit="s")).dt.strftime("%Y%m")
    for m, g in d.groupby(month):
        g.to_parquet(out / f"{m}.parquet", index=False)
        days = pd.Period(m, "M").days_in_month
        print(m, f"{len(g)} steps, {int(g.pm_n.sum())} s ({100 * g.pm_n.sum() / (days * 86400):.1f}% of the month), "
              f"PM mean {(g.pm0.sum() + g.pm1.sum() + g.pm2.sum()) / max(1, g.pm_n.sum()) / 3:.2f}/s", flush=True)
    sys.exit(0)


if __name__ == "__main__":
    main()
