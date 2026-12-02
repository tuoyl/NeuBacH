"""Reduce a stretch of the continuous data (1K) to the same cube and table as a level-1 exposure.

The continuous archive holds one directory per day, ``Y<yyyymm>/<yyyymmdd>-<nnnn>``, with one file per hour (UTC)
and kind: ``HXMT_<yyyymmdd>T<hh>_<kind>_FFFFFF_V<n>_1K.FITS``. The event list and the housekeeping tables have the
layout of level 1; what differs, and what this module makes up for:

* there is no EHK and no SAA-Info file: the EHK columns are recomputed (``neubach.data.ehk``);
* the orbit is Earth-fixed (the level-1 orbit is J2000, from another orbit solution): the table gets the J2000
  position and velocity computed from it, under the level-1 names;
* four temperature extensions, the large-event and the status extension have other names, the CsI counter is a
  second extension called ``HE_Cnt_PM``: they are renamed to the level-1 names; ``HE_Error_Code`` is left out;
* the event file has no ``GTI_<det>`` extensions: the intervals are taken from the events themselves, a detector's
  interval ending where it has no event for more than 60 s (level-1 intervals were found to contain stretches of up
  to 57 s without events and to be split by stretches of 74 s and more).

* the pointing offsets of the attitude file do not refer to the target of the observation: they are computed from the
  target coordinates of the archive listing, the way level 1 does.

Level 1 cuts an observation into exposures at its own times; here the caller chooses the pieces.
"""

from __future__ import annotations

import re
import time as _time
from pathlib import Path

import numpy as np

from neubach.data import ehk as E
from neubach.data import hxmt_he as H
from neubach.data import reduce as R

HK_KINDS = ("HE-HV", "HE-DTime", "HE-PM", "HE-TH", "HE-Cnts", "HE-InsStat", "Att", "Orbit")
RENAME = {"HE_TH_PHODet": "TH_HE_PHODet", "HE_TH_OOCDet": "TH_HE_OOCDet", "HE_TH_PM": "TH_HE_PM",
          "HE_TH_VetoDet": "TH_HE_VetoDet", "HE_Cnt_LargeEvent": "HE_Cnt_LarEvt", "HE_Status": "HE_Ins_Stat"}
LEFT_OUT = {"HE_Error_Code"}
EVENT_GAP = 60.0          # s without an event of a detector that ends its interval
ORBIT_MARGIN = 14 * 3600  # s of orbit read before and after, for the time since and until the SAA
VERSION = re.compile(r"_V(\d+)_")
EPOCH = np.datetime64("2012-01-01T00:00:00")


def utc(met: float) -> np.datetime64:
    """UTC of a mission time (to the second)."""
    return EPOCH + np.timedelta64(int(round((float(E.mjd_utc(met)) - E.MJD0) * 86400.0)), "s")


def met(utc_time) -> float:
    """Mission time of a UTC time (string or datetime64)."""
    naive = float((np.datetime64(utc_time, "s") - EPOCH) / np.timedelta64(1, "s"))
    mjd = E.MJD0 + naive / 86400.0
    return naive + sum(1 for first, _ in E.LEAP if mjd >= first)


def hour_files(root: Path, kind: str, t0: float, t1: float) -> tuple[list[Path], list[str]]:
    """Newest version of the files of ``kind`` for every UTC hour touching [t0, t1], and the hours without a file."""
    first, last = utc(t0).astype("datetime64[h]"), utc(t1).astype("datetime64[h]")
    files, missing = [], []
    for hour in np.arange(first, last + np.timedelta64(1, "h"), np.timedelta64(1, "h")):
        stamp = str(hour).replace("-", "")                       # yyyymmddThh
        day = stamp[:8]
        found = [p for d in sorted((root / f"Y{day[:6]}").glob(f"{day}-*")) for p in d.glob(f"HXMT_{stamp}_{kind}_*_1K.FITS")]
        if not found:
            missing.append(f"{stamp} {kind}")
            continue
        files.append(max(found, key=lambda p: int(VERSION.search(p.name)[1]) if VERSION.search(p.name) else 0))
    return files, missing


class EventChain:
    """Slices of several memory-mapped event tables, read as one table (``len`` and ``[a:b]`` are all the reduction uses)."""

    def __init__(self, parts: list[np.ndarray]):
        self.parts = [p for p in parts if len(p)]
        self.start = np.concatenate(([0], np.cumsum([len(p) for p in self.parts]))).astype(np.int64)

    def __len__(self) -> int:
        return int(self.start[-1])

    def __getitem__(self, key: slice) -> np.ndarray:
        a, b, step = key.indices(len(self))
        if step != 1:
            raise IndexError("only contiguous slices")
        out = [np.asarray(p[max(a - o, 0):b - o]) for p, o in zip(self.parts, self.start[:-1]) if a < o + len(p) and b > o]
        return np.concatenate(out) if out else np.empty(0, R.EVT_DTYPE)


def open_window(files: list[Path], t0: float, t1: float) -> EventChain:
    """The events with t0 <= Time < t1 of the hourly files, in order."""
    parts, last = [], -np.inf
    for p in files:
        ev, _ = R.open_events(p)
        if len(ev) == 0:
            continue
        t = ev["Time"]
        a, b = np.searchsorted(t, [t0, t1])
        if b > a:
            if float(t[a]) < last:
                raise ValueError(f"{p.name} starts before the end of the file of the hour before")
            last = float(t[b - 1])
            parts.append(ev[a:b])
    return EventChain(parts)


def event_intervals(ev, gap: float = EVENT_GAP, chunk: int = 20_000_000) -> tuple[list[np.ndarray], list[np.ndarray], bool]:
    """Per detector the start and stop times of the stretches with events; and whether the times never go backwards."""
    starts, stops = [[] for _ in range(R.N_DET)], [[] for _ in range(R.N_DET)]
    last = np.full(R.N_DET, np.nan)
    ordered, prev = True, -np.inf
    for a in range(0, len(ev), chunk):
        e = ev[a:a + chunk]
        t, det = e["Time"].astype(float), e["Det_ID"]
        ordered &= bool(len(t) == 0 or (t[0] >= prev and np.all(np.diff(t) >= 0)))
        prev = float(t[-1]) if len(t) else prev
        for d in range(R.N_DET):
            td = t[det == d]
            if len(td) == 0:
                continue
            if np.isnan(last[d]) or td[0] - last[d] > gap:
                if not np.isnan(last[d]):
                    stops[d].append(last[d])
                starts[d].append(td[0])
            k = np.flatnonzero(np.diff(td) > gap)
            stops[d].extend(td[k].tolist())
            starts[d].extend(td[k + 1].tolist())
            last[d] = td[-1]
    for d in range(R.N_DET):
        if not np.isnan(last[d]):
            stops[d].append(last[d])
    return [np.array(s) for s in starts], [np.array(s) for s in stops], ordered


def event_coverage(ev, grid: np.ndarray) -> tuple[np.ndarray, bool]:
    """[second, detector]: fraction of each second inside the detector's intervals (what ``read_event_gti`` gives for level 1)."""
    starts, stops, ordered = event_intervals(ev)
    out = np.zeros((len(grid), R.N_DET), np.float32)
    for d in range(R.N_DET):
        out[:, d] = H.interval_coverage(starts[d], stops[d], grid)
    return out, ordered


def read_tables(paths: list[Path], max_vector: int = 32) -> dict[str, tuple[np.ndarray, dict[str, np.ndarray]]]:
    """The table extensions of the hourly files of one kind, joined in time: level-1 extension name -> (Time, columns)."""
    from astropy.io import fits

    parts: dict[str, list] = {}
    for p in paths:
        with fits.open(p, memmap=False) as hdul:
            for hdu in hdul[1:]:
                if not isinstance(hdu, fits.BinTableHDU) or hdu.data is None or len(hdu.data) == 0:
                    continue
                tcol, cols = R.numeric_columns(hdu, max_vector)
                if tcol is None or hdu.name in LEFT_OUT:
                    continue
                name = "HE_Cnt_CsI" if any(c.startswith("Cnt_CsI") for c in cols) else RENAME.get(hdu.name, hdu.name)
                parts.setdefault(name, []).append((np.asarray(hdu.data[tcol], float), cols))
    out = {}
    for name, rows in parts.items():
        names = list(rows[0][1])
        if any(list(c) != names for _, c in rows):
            raise ValueError(f"columns of {name} change between the hours")
        out[name] = (np.concatenate([t for t, _ in rows]), {n: np.concatenate([c[n] for _, c in rows]) for n in names})
    return out


def hk_table(root: Path, grid: np.ndarray, target: tuple[float, float], region: np.ndarray | None = None):
    """The housekeeping table of a level-1 exposure, from the continuous files: (table, missing hours, notes).
    ``target``: right ascension and declination of the target of the observation (degrees)."""
    import pandas as pd

    t0, t1 = float(grid[0]), float(grid[-1]) + 1.0
    cols: dict[str, np.ndarray] = {"time": grid}
    missing, notes = [], {}
    tables = {}
    for kind in HK_KINDS:
        files, gone = hour_files(root, kind, t0, t1)
        missing += gone
        if kind == "Orbit":                      # a longer stretch; an hour missing there only shortens the look for the SAA
            files, wide = hour_files(root, kind, t0 - ORBIT_MARGIN, t1 + ORBIT_MARGIN)
            notes["orbit_hours_missing_in_margin"] = len(wide) - len(gone)
        tables[kind] = read_tables(files) if files else {}
    stem = lambda kind: R._clean(kind)                                           # noqa: E731
    for kind in HK_KINDS:
        if kind == "Orbit":
            continue
        for ext, (t, c) in tables[kind].items():
            prefix = R.column_prefix(stem(kind), ext)
            for n, v in R.align_table(t, c, grid).items():
                cols[f"{prefix}.{R._clean(n)}"] = v
    if "Orbit" not in tables["Orbit"] or "ATT_Pointing" not in tables.get("Att", {}):
        raise ValueError("no orbit or no attitude in the continuous files")
    ot, oc = tables["Orbit"]["Orbit"]
    keep_t, moving = E.moving_orbit({"Time": ot, **oc})
    notes["orbit_samples"] = int(len(ot))
    notes["orbit_samples_not_moving"] = int(len(ot) - len(keep_t))
    at, ac = tables["Att"]["ATT_Pointing"]
    cols.update(E.ehk_columns(grid, {"Time": ot, **oc}, {"Time": at, "Ra": ac["Ra"], "Dec": ac["Dec"]}, region, target))
    # the offsets of the attitude file do not refer to the target in the continuous data: put those of level 1 in their place
    offsets = E.pointing_offset(cols["Att.ATT_Pointing.Ra"], cols["Att.ATT_Pointing.Dec"], target)
    for name, v in zip(("Delta_Ra", "Delta_Dec", "Delta"), offsets):
        cols[f"Att.ATT_Pointing.{name}"] = v
    # the orbit under its level-1 names: J2000 position and velocity, longitude in -180..180
    order = np.argsort(ot, kind="stable")
    fixed = np.stack([np.asarray(oc[k], float)[order] for k in ("X", "Y", "Z")], -1)
    speed = np.stack([np.asarray(oc[k], float)[order] for k in ("Vx", "Vy", "Vz")], -1)
    pos, vel = E.to_inertial(fixed, E.mjd_utc(ot[order]), speed)
    inertial = {"X": pos[:, 0], "Y": pos[:, 1], "Z": pos[:, 2], "Vx": vel[:, 0], "Vy": vel[:, 1], "Vz": vel[:, 2],
                "Lon": (np.asarray(oc["Lon"], float)[order] + 180.0) % 360.0 - 180.0, "Lat": np.asarray(oc["Lat"], float)[order],
                "Alt": np.asarray(oc["Alt"], float)[order]}
    for n, v in R.align_table(ot[order], inertial, grid).items():
        cols[f"Orbit.{n}"] = v
    return pd.DataFrame(cols), missing, notes


def reduce_window(root: Path, obsid: str, tstart: int, tstop: int, target: tuple[float, float], out_dir: Path,
                  cal: dict | None = None, region: np.ndarray | None = None, exposure: int = 1) -> dict:
    """Reduce [tstart, tstop] (mission time, whole seconds, both ends included as in a level-1 exposure) of the
    continuous data below ``root`` into ``out_dir`` as exposure number ``exposure`` of the observation; ``target`` is
    the right ascension and declination of its target. Returns the entry of exposures.json; raises when an hour is missing."""
    cal = cal or {"chan2pi": None, "satpos": None}
    began = _time.perf_counter()
    t0, n_sec = int(tstart), int(tstop) + 1 - int(tstart)
    files, missing = hour_files(root, "HE-Evt", t0, t0 + n_sec - 1)
    grid = np.arange(t0, t0 + n_sec, dtype=np.int64)
    table, gone, notes = hk_table(root, grid, target, region)
    if missing or gone:
        raise FileNotFoundError("hours without a file: " + ", ".join(missing + gone))
    ev = open_window(files, t0, t0 + n_sec)
    red = R.reduce_events(ev, t0, n_sec, chan2pi=cal["chan2pi"])
    coverage, ordered = event_coverage(ev, red.time)
    if not ordered:
        raise ValueError("event times go backwards")
    red.quality = H.quality(table, coverage, cal["satpos"])
    day = str(utc(t0))[:10].replace("-", "")
    exp_id = f"{obsid}{exposure:02d}-{day}-01-01"
    out_dir.mkdir(parents=True, exist_ok=True)
    pq = out_dir / f"{exp_id}_hk.parquet"
    table.to_parquet(pq, index=False)
    h5 = out_dir / f"{exp_id}_he.h5"
    R.write_h5(red, h5, extra_attrs={
        "exp_id": exp_id, "source_file": f"1K continuous data, {len(files)} hourly files from {files[0].name}",
        "source_level": "1K", "ehk": "recomputed (neubach.data.ehk)", "satpos_map_applied": cal["satpos"] is not None,
        "target_ra": float(target[0]), "target_dec": float(target[1]),
        "TSTART": t0, "TSTOP": t0 + n_sec - 1, "DATE-OBS": str(utc(t0)), "DATE-END": str(utc(t0 + n_sec - 1))})
    good = red.quality["good"]
    return {
        "exp_id": exp_id, "source_level": "1K", "seconds": int(n_sec), "events": red.attrs["n_events"],
        "evt_bytes": int(sum(p.stat().st_size for p in files)), "h5_bytes": h5.stat().st_size,
        "parquet_bytes": pq.stat().st_size, "hk_columns": table.shape[1],
        "hk_all_nan": [c for c in table.columns if table[c].isna().all()],
        "ehk_nan_seconds": int(table["EHK.ELV"].isna().sum()), **notes,
        "spectral_axis": red.attrs["spectral_axis"],
        "good_seconds_per_det": [int(x) for x in good.sum(axis=0)],
        "glitch_events": int(red.rates["glitch"].sum()),
        "reduce_s": round(_time.perf_counter() - began, 1),
    }
