"""Reduce one HE exposure of level-1 data to a 1 s count cube and a 1 s parameter table.

Inputs, per exposure directory of an extracted level-1 package:

* ``HE/*_HE-Evt_*``: raw event list, 16 bytes per event, about 14 000 events/s.
  Columns: Time (f8), Det_ID, Channel, Pulse_Width (u1), ACD (18 bits), Event_Type, Flag (u1).
* every other FITS file with a ``Time`` column (HE housekeeping, EHK, orbit, attitude).

Outputs:

* ``<ExpID>_he.h5``
  - ``counts/<class>``: uint16 [second, detector, PI] for the NaI classes and
    [second, detector, Channel] for the CsI classes (HXMTDAS and the CALDB have
    no Channel -> PI conversion for CsI events; hepical discards them);
  - ``rates/<class>``: uint32 [second, detector] totals for the other classes;
  - ``gti/<name>`` and ``live``: the HXMTDAS screening conditions and the live
    fraction per second (see ``neubach.data.hxmt_he``);
  - ``pulse_width``: uint64 [detector, pulse width] histogram over the exposure,
    for checking the NaI window afterwards;
  - ``time``: int64 start of each 1 s bin (mission elapsed time).
* ``<ExpID>_hk.parquet``: one row per second, every scalar column of every
  housekeeping table, aligned to the same bins and prefixed with its extension.

The event selection follows hepical and hescreen (spike removal, Channel -> PI,
pulse width, event type, anticoincidence). No second is dropped: the GTI
conditions are stored as masks so that training can choose its own selection.
Without a Channel -> PI table the spectral axis is the raw Channel.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from neubach.data import hxmt_he as H

N_DET = 18
N_CHAN = 256
N_PW = 256

# NaI events have pulse widths 54-70 (hepical and hescreen defaults).
NAI_PW = H.PULSE_WIDTH
# events read on each side of a chunk so that spikes at its edges are seen whole
GLITCH_OVERLAP = 100_000

EVT_DTYPE = np.dtype([
    ("Time", ">f8"), ("Det_ID", "u1"), ("Channel", "u1"), ("Pulse_Width", "u1"),
    ("ACD", "u1", (3,)), ("Event_Type", "u1"), ("Flag", "u1"),
])
assert EVT_DTYPE.itemsize == 16


@dataclass
class Reduced:
    time: np.ndarray
    counts: dict[str, np.ndarray]
    rates: dict[str, np.ndarray]
    pulse_width: np.ndarray
    attrs: dict = field(default_factory=dict)
    quality: dict[str, np.ndarray] = field(default_factory=dict)


def _classify(ev: np.ndarray, glitch: np.ndarray, has_pi: np.ndarray) -> dict[str, np.ndarray]:
    """Boolean masks for each event class. Spectral classes come first.

    ``nai`` is what hepical + hescreen keep (before the GTI); ``nai_acd`` is the
    same selection for events vetoed by the anticoincidence shield. ``csi`` and
    ``csi_acd`` are the events with a longer pulse width (energy deposited in the
    CsI layer of the phoswich), which no celestial X-ray source below a few
    hundred keV produces.
    """
    pw = ev["Pulse_Width"]
    nai = (pw >= NAI_PW[0]) & (pw <= NAI_PW[1])
    acd = ev["ACD"].any(axis=1)
    clean = (ev["Event_Type"] == 0) & ~glitch
    xray = clean & has_pi
    csi = (pw > NAI_PW[1]) & clean
    return {
        # spectral, PI axis
        "nai": nai & ~acd & xray,
        "nai_acd": nai & acd & xray,
        # spectral, raw Channel axis
        "csi": csi & ~acd,
        "csi_acd": csi & acd,
        # per-second totals only
        "all": np.ones(len(ev), bool),
        "csi_all": pw > NAI_PW[1],
        "short_pw": pw < NAI_PW[0],
        "event_type1": ev["Event_Type"] != 0,
        "flagged": ev["Flag"] != 0,
        "glitch": glitch,
        "no_pi": nai & (ev["Event_Type"] == 0) & ~glitch & ~has_pi,
    }


CUBE_CLASSES = ("nai", "nai_acd", "csi", "csi_acd")
CHANNEL_CLASSES = ("csi", "csi_acd")  # cubes kept in raw Channel


def open_events(path: Path) -> tuple[np.ndarray, dict]:
    """Memory-map the event table of an HE-Evt file without loading it."""
    from astropy.io import fits

    with fits.open(path, memmap=True) as hdul:
        hdu = hdul["Events"]
        h = hdu.header
        names = [h[f"TTYPE{i}"] for i in range(1, h["TFIELDS"] + 1)]
        if names != list(EVT_DTYPE.names) or h["NAXIS1"] != EVT_DTYPE.itemsize:
            raise ValueError(f"unexpected HE-Evt layout in {path}: {names}, NAXIS1={h['NAXIS1']}")
        offset = hdu._data_offset
        nrow = h["NAXIS2"]
        meta = {k: h.get(k) for k in ("TSTART", "TSTOP", "DATE-OBS", "DATE-END")}
    ev = np.memmap(path, dtype=EVT_DTYPE, mode="r", offset=offset, shape=(nrow,))
    return ev, meta


def reduce_events(ev: np.ndarray, t0: int, n_sec: int, chunk: int = 20_000_000,
                  chan2pi: H.Chan2Pi | None = None, seed: int = 0,
                  overlap: int = GLITCH_OVERLAP) -> Reduced:
    """Bin events into 1 s bins starting at integer time ``t0``.

    Events are read in chunks; events outside [t0, t0 + n_sec) are dropped and counted.
    With ``chan2pi`` the spectral axis is PI, otherwise the raw Channel.
    """
    counts = {c: np.zeros((n_sec, N_DET, N_CHAN), np.uint32) for c in CUBE_CLASSES}
    rates = {}
    pw_hist = np.zeros((N_DET, N_PW), np.uint64)
    rng = np.random.default_rng(seed)
    n_out = 0
    for start in range(0, len(ev), chunk):
        a, b = max(0, start - overlap), min(len(ev), start + chunk + overlap)
        ext = np.asarray(ev[a:b])
        ext_ok = ext["Det_ID"] < N_DET
        glitch = H.flag_glitches(ext["Time"].astype(float), np.where(ext_ok, ext["Det_ID"], 0),
                                 ext_ok & (ext["Event_Type"] != 1))
        core = slice(start - a, start - a + min(chunk, len(ev) - start))
        e, glitch = ext[core], glitch[core]
        del ext
        sec = np.floor(e["Time"]).astype(np.int64) - t0
        inside = (sec >= 0) & (sec < n_sec) & (e["Det_ID"] < N_DET)
        n_out += int((~inside).sum())
        e, sec, glitch = e[inside], sec[inside], glitch[inside]
        det = e["Det_ID"].astype(np.int64)
        pw_hist += np.bincount(det * N_PW + e["Pulse_Width"], minlength=N_DET * N_PW).reshape(N_DET, N_PW).astype(np.uint64)
        if len(e) == 0:
            continue
        if chan2pi is not None:
            spec = H.chan_to_pi(det, e["Channel"].astype(np.int64), chan2pi, rng).astype(np.int64)
        else:
            spec = e["Channel"].astype(np.int64)
        has_pi = (spec >= 0) & (spec < N_CHAN)
        chan = e["Channel"].astype(np.int64)
        lo, hi = int(sec.min()), int(sec.max()) + 1
        span = hi - lo
        for name, mask in _classify(e, glitch, has_pi).items():
            s, d = sec[mask] - lo, det[mask]
            if name in counts:
                idx = (s * N_DET + d) * N_CHAN + (chan if name in CHANNEL_CLASSES else spec)[mask]
                counts[name][lo:hi] += np.bincount(idx, minlength=span * N_DET * N_CHAN).reshape(span, N_DET, N_CHAN).astype(np.uint32)
            else:
                r = rates.setdefault(name, np.zeros((n_sec, N_DET), np.uint32))
                r[lo:hi] += np.bincount(s * N_DET + d, minlength=span * N_DET).reshape(span, N_DET).astype(np.uint32)
    if max(c.max(initial=0) for c in counts.values()) > np.iinfo(np.uint16).max:
        raise OverflowError("count per second, detector and channel exceeds uint16")
    return Reduced(
        time=np.arange(t0, t0 + n_sec, dtype=np.int64),
        counts={k: v.astype(np.uint16) for k, v in counts.items()},
        rates=rates,
        pulse_width=pw_hist,
        attrs={"n_events": int(len(ev)), "n_outside_grid": n_out,
               "nai_pulse_width": list(NAI_PW),
               "spectral_axis": "PI" if chan2pi is not None else "Channel",
               "chan2pi": chan2pi.source if chan2pi is not None else "", "pi_seed": seed},
    )


def write_h5(red: Reduced, path: Path, extra_attrs: dict | None = None) -> None:
    import h5py

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    with h5py.File(tmp, "w") as f:
        f.create_dataset("time", data=red.time)
        for k, v in red.counts.items():
            f.create_dataset(f"counts/{k}", data=v, chunks=(min(256, len(v)), N_DET, N_CHAN),
                             compression="gzip", compression_opts=4, shuffle=True)
        for k, v in red.rates.items():
            f.create_dataset(f"rates/{k}", data=v, compression="gzip", shuffle=True)
        f.create_dataset("pulse_width", data=red.pulse_width)
        for k, v in red.quality.items():
            name = "live" if k == "live" else f"gti/{k}"
            f.create_dataset(name, data=v.astype(np.uint8) if v.dtype == bool else v,
                             compression="gzip", shuffle=True)
        if red.quality:
            f["gti"].attrs.update({"ehk_expr": H.EHK_EXPR, "hv_range": list(H.HV_RANGE),
                                   "satpos_max_rate": H.SATPOS_MAX_RATE,
                                   "min_good_seconds": H.MIN_GTI_SECONDS})
        for k in red.counts:
            axis = "Channel" if k in CHANNEL_CLASSES else red.attrs.get("spectral_axis", "Channel")
            f[f"counts/{k}"].attrs["axes"] = f"second, detector, {axis}"
        for k, v in {**red.attrs, **(extra_attrs or {})}.items():
            f.attrs[k] = v if v is not None else ""
    tmp.replace(path)


# ----------------------------------------------------------------------------
# Housekeeping tables
# ----------------------------------------------------------------------------

def _clean(name: str) -> str:
    return name.strip().replace(" ", "").replace("-", "_")


def align_table(times: np.ndarray, columns: dict[str, np.ndarray], grid: np.ndarray,
                max_gap: float = 2.0) -> dict[str, np.ndarray]:
    """Sample ``columns`` at each grid second using the latest row at or before it.

    Grid points with no row within ``max_gap`` seconds before them get NaN.
    """
    order = np.argsort(times, kind="stable")
    t = np.asarray(times, float)[order]
    i = np.searchsorted(t, grid, side="right") - 1
    ok = i >= 0
    ok[ok] = (grid[ok] - t[i[ok]]) <= max_gap
    i = np.clip(i, 0, len(t) - 1)
    out = {}
    for name, v in columns.items():
        col = np.asarray(v)[order][i].astype(float)
        col[~ok] = np.nan
        out[name] = col
    return out


REPAIRED_TIME: list[str] = []  # files whose Time column was rebuilt, reported by the caller
PADDED_S = 60                  # seconds some tables extend beyond TSTART and TSTOP on either side


def table_time(hdu, tcol: str) -> np.ndarray:
    """The table's Time column, rebuilt from TSTART when it is unusable.

    Some SAA-Info files declare Time as 'D' but do not hold valid doubles
    (values near 1e-232). When the values fall outside [TSTART, TSTOP] and the
    table has one row per second of that span, the times are rebuilt as
    TSTART + row index.
    """
    t = np.asarray(hdu.data[tcol], float)
    h = hdu.header
    t0, t1 = h.get("TSTART"), h.get("TSTOP")
    if t0 is None or t1 is None:
        return t
    inside = np.isfinite(t) & (t >= t0 - 1000) & (t <= t1 + 1000)
    if inside.mean() > 0.5:
        return t
    n = len(t)
    if n in (int(t1 - t0), int(t1 - t0) + 1):
        REPAIRED_TIME.append(f"{h.get('EXTNAME')}")
        return float(t0) + np.arange(n, dtype=float)
    # packages of processing version 1.10: the table starts 60 s before TSTART and ends 60 s
    # after TSTOP (checked against the SAA flag of the EHK file, which changes in the same seconds)
    if n == int(t1 - t0) + 1 + 2 * PADDED_S:
        REPAIRED_TIME.append(f"{h.get('EXTNAME')}")
        return float(t0) - PADDED_S + np.arange(n, dtype=float)
    raise ValueError(f"unusable Time column in {h.get('EXTNAME')}")


def numeric_columns(hdu, max_vector: int = 32) -> tuple[str | None, dict[str, np.ndarray]]:
    """Name of the Time column of a table extension (None if it has none) and its numeric columns, vectors of up to
    ``max_vector`` elements split into ``<name>_<k>``."""
    names = hdu.columns.names
    tcol = next((n for n in names if n.lower() == "time"), None)
    cols = {}
    if tcol is None:
        return None, cols
    data = hdu.data
    for n in names:
        if n == tcol:
            continue
        v = np.asarray(data[n])
        if v.dtype.kind not in "biuf":
            continue
        if v.ndim == 1:
            cols[n] = v
        elif v.ndim == 2 and v.shape[1] <= max_vector:
            for k in range(v.shape[1]):
                cols[f"{n}_{k}"] = v[:, k]
    return tcol, cols


def column_prefix(stem: str, extension: str) -> str:
    """Prefix of the columns of an extension in the table: the file kind, followed by the extension name unless it repeats the kind."""
    return stem if _clean(extension) in (stem, stem.replace("_", "")) else f"{stem}.{_clean(extension)}"


def read_hk_file(path: Path, grid: np.ndarray, max_vector: int = 32) -> dict[str, np.ndarray]:
    """All numeric columns of every table extension with a Time column, aligned to ``grid``."""
    from astropy.io import fits

    out = {}
    stem = _clean(path.name.split("_")[2])  # e.g. HE-HV, EHK, Orbit
    with fits.open(path, memmap=False) as hdul:
        for hdu in hdul[1:]:
            if not isinstance(hdu, fits.BinTableHDU) or hdu.data is None or len(hdu.data) == 0:
                continue
            tcol, cols = numeric_columns(hdu, max_vector)
            if tcol is None:
                continue
            prefix = column_prefix(stem, hdu.name)
            for n, v in align_table(table_time(hdu, tcol), cols, grid).items():
                out[f"{prefix}.{_clean(n)}"] = v
    return out


def build_hk_table(files: list[Path], grid: np.ndarray):
    import pandas as pd

    cols = {"time": grid}
    for p in files:
        cols.update(read_hk_file(p, grid))
    return pd.DataFrame(cols)
