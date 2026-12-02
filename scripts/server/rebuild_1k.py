"""Rebuild observations whose level-1 files this account cannot read from the continuous data (1K) on the HXMT server.

    source /cvmfs/sft.cern.ch/lcg/views/LCG_107/x86_64-el9-gcc11-opt/setup.sh
    PYTHONPATH=<code>/src python3 rebuild_1k.py --work ~/tuoyl --caldb <dir> --hxmtsoft <dir> \
        --sealed <file of sealed ObsIDs> --sealed-windows <file of their times> [--out reduced_1k] <ObsID>:<TSTART>:<TSTOP>:<RA>:<DEC> [...]

Every item is reduced from TSTART to TSTOP (mission time, whole seconds; RA and DEC of the target in degrees) with
neubach.data.continuous.reduce_window into <work>/<out>/<ObsID>, in equal pieces of at most 24000 s that become its
exposures 01, 02, ... (the memory grows with the length), written below <work>/part first and renamed when complete.
UTC hours for which the archive lacks a file of any kind are left out; the stretches of at least 1800 s between them
are reduced, and the missing hours are named in the output line. The continuous archive is only read, and only the hours of the window (the orbit 14 h more on either side).

The continuous data hold every observation, the sealed ones too. An item is refused when its ObsID is on the sealed
list, or when its window touches the window of a sealed observation (the second file: one "start,stop" per line, no
names). The windows come from the list made by scripts/server/rebuild_list.py out of the public catalogue: nothing
outside a published training observation is cut.
"""

import argparse
import json
import os
import socket
import sys
import time
from pathlib import Path

import numpy as np

from neubach.data import continuous as C
from neubach.data import prepare as P

ARCHIVE = Path("/hxmtfs/data/Archive_tmp/1K")
OUTS = ("reduced_1k", "reduced_crab_1k", "check_1k", "check_1k_v2")
KEPT = ("seconds", "events", "ehk_nan_seconds", "orbit_samples_not_moving", "orbit_hours_missing_in_margin")
PIECE = 24000
SHORTEST = 1800


def stretches(archive: Path, t0: int, t1: int) -> tuple[list[tuple[int, int]], list[str]]:
    """[t0, t1] without the UTC hours for which a file of any kind is missing: the stretches of at least SHORTEST
    seconds that remain (first and last second), and the missing hours. An hour without the attitude or the events
    cannot be reduced; the rest of the observation can."""
    gone = sorted({m.split()[0] for kind in ("HE-Evt",) + C.HK_KINDS for m in C.hour_files(archive, kind, t0, t1)[1]})
    edges = [t0]
    for h in gone:
        a = int(C.met(f"{h[:4]}-{h[4:6]}-{h[6:8]}T{h[9:11]}:00:00"))
        edges += [a - 1, a + 3600]
    edges.append(t1)
    kept = [(max(a, t0), min(b, t1)) for a, b in zip(edges[::2], edges[1::2])]
    return [(a, b) for a, b in kept if b - a + 1 >= SHORTEST], gone


def cut(a: int, b: int) -> list[tuple[int, int]]:
    """[a, b] in equal pieces of at most PIECE seconds: first and last second of each."""
    e = np.linspace(a, b + 1, -(-(b + 1 - a) // PIECE) + 1).astype(np.int64)
    return [(int(lo), int(hi) - 1) for lo, hi in zip(e[:-1], e[1:])]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("item", nargs="+", help="ObsID:TSTART:TSTOP:RA:DEC")
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--caldb", type=Path, required=True)
    ap.add_argument("--hxmtsoft", type=Path, required=True)
    ap.add_argument("--sealed", type=Path, required=True, help="ObsIDs of the sealed test set, one per line")
    ap.add_argument("--sealed-windows", type=Path, required=True, help="start,stop (mission time) of every sealed observation")
    ap.add_argument("--out", default="reduced_1k", choices=OUTS)
    ap.add_argument("--archive", type=Path, default=ARCHIVE)
    args = ap.parse_args()
    sealed = set(args.sealed.read_text().split())
    windows = np.loadtxt(args.sealed_windows, delimiter=",", ndmin=2)
    if len(sealed) == 0 or len(windows) == 0:
        sys.exit("empty sealed list")
    cal = P.load_calibration(args.caldb, args.hxmtsoft)
    failed = 0
    for item in args.item:
        obsid, a, b, ra, dec = item.strip().split(":")
        t0, t1, target = int(a), int(b), (float(ra), float(dec))
        row, began = {"obsid": obsid, "tstart": t0, "tstop": t1}, time.perf_counter()
        out = args.work / args.out / obsid
        if obsid in sealed:
            row["status"] = "refused: sealed"
        elif bool(np.any((windows[:, 0] <= t1) & (windows[:, 1] >= t0))):
            row["status"] = "refused: touches the time of a sealed observation"
        elif not (0 < t1 - t0 <= 400_000 and 0 <= target[0] < 360 and -90 <= target[1] <= 90):
            row["status"] = "refused: odd window or target"
        elif (out / "DONE").exists():
            row["status"] = "skipped"
        else:
            part = args.work / "part" / args.out / f"{obsid}-{socket.gethostname()}-{os.getpid()}"
            kept, gone = stretches(args.archive, t0, t1)
            pieces = [p for a, b in kept for p in cut(a, b)]
            row["hours_missing"] = gone
            try:
                if not pieces:
                    raise FileNotFoundError("no stretch of %d s without a missing hour: %s" % (SHORTEST, ", ".join(gone)))
                exps = [C.reduce_window(args.archive, obsid, int(lo), int(hi), target, part, cal, exposure=k + 1)
                        for k, (lo, hi) in enumerate(pieces)]
            except (FileNotFoundError, PermissionError, ValueError, OSError) as e:
                row["status"] = f"failed: {type(e).__name__}: {str(e)[:300]}"
                for f in (part.glob("*") if part.is_dir() else []):          # only what this job wrote
                    f.unlink()
                if part.is_dir():
                    part.rmdir()
            else:
                (part / "exposures.json").write_text(json.dumps(exps, indent=1))
                (part / "DONE").write_text("ok\n")
                out.parent.mkdir(exist_ok=True)
                try:
                    part.rename(out)
                    row["status"] = "done"
                except OSError:
                    row["status"] = "done: duplicate" if (out / "DONE").exists() else "failed: cannot rename"
                row |= {k: int(sum(e[k] for e in exps)) for k in KEPT}
                row["exposures"] = len(exps)
                row["good_seconds"] = int(sum(np.median(e["good_seconds_per_det"]) for e in exps))
        row["took_s"] = round(time.perf_counter() - began, 1)
        failed += not row["status"].startswith(("done", "skipped"))
        print(json.dumps(row), flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
