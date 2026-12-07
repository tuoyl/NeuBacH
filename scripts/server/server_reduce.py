"""Reduction on the HXMT server, straight from its unpacked 1L archive (no download of packages).

    source /cvmfs/sft.cern.ch/lcg/views/LCG_107/x86_64-el9-gcc11-opt/setup.sh
    PYTHONPATH=<code>/src python3 server_reduce.py --work ~/tuoyl --caldb <dir> --hxmtsoft <dir> \
        --sealed <file of sealed ObsIDs> <ObsID> [<ObsID> ...]

For every observation a directory of links <work>/l1/<ObsID>/<program>/<ObsID>/... is made to the archive's files
that the reduction needs (neubach.io.archive.HE_MEMBERS), the newest version of each file, and reduced with
neubach.data.prepare.reduce_obsid, the same code as on the local machine, into <work>/reduced/<ObsID>.

The archive is only read. When the newest version of a needed file cannot be read by this account, or a needed
kind of file is missing, the observation is refused and the files are named: nothing is worked around and no older
version is taken silently. ObsIDs of the sealed test set (harness/split_v1.csv) are refused.
A reduction is written to a directory of its own below <work>/part and renamed when complete: a killed job leaves no
half-written result under the final name, and two jobs on the same observation do not write into each other.

With --only-sealed it is the other way round: only sealed ObsIDs are accepted and they go to <work>/sealed/<ObsID>,
apart from the rest; nothing about their content is printed.
"""

import argparse
import json
import os
import re
import socket
import sys
import time
from pathlib import Path

from neubach.data import prepare as P
from neubach.io import archive as A

ARCHIVE = Path("/hxmtfs/data/Archive/1L")
NEEDED = ("HE-Evt", "HE-HV", "HE-DTime", "HE-PM", "HE-TH", "Att", "Orbit", "EHK")
VERSION = re.compile(r"_V(\d+)_")


def newest(files: list[Path]) -> list[Path]:
    """The newest version of every file (same directory, same name but for the version)."""
    best: dict = {}
    for p in files:
        m = VERSION.search(p.name)
        key, v = (p.parent, VERSION.sub("_V*_", p.name)), int(m[1]) if m else 0
        if key not in best or v > best[key][0]:
            best[key] = (v, p)
    return sorted(p for _, p in best.values())


def link(obsid: str, l1: Path, archive: Path = ARCHIVE) -> list[str]:
    """Links to the files of an observation below ``l1``; returns what stands in the way (empty: ready)."""
    src = archive / f"A{obsid[1:3]}" / obsid[:8] / obsid
    if not src.is_dir():
        return [f"{src} is not there"]
    top = f"{obsid[:8]}/{obsid}"
    files = [p for p in src.rglob("*") if p.is_file() and A.wanted(f"{top}/{p.relative_to(src).as_posix()}") and "ShltEvt" not in p.name and "RadEvt" not in p.name]
    files = newest(files)
    problems = [f"not readable: {p.relative_to(src)}" for p in files if not os.access(p, os.R_OK)]
    kinds = {p.name.split("_")[2] for p in files if p.name.startswith("HXMT_")}
    problems += [f"no {k} file" for k in NEEDED if k not in kinds]
    if problems:
        return problems
    for p in files:
        t = l1 / top / p.relative_to(src)
        t.parent.mkdir(parents=True, exist_ok=True)
        if t.is_symlink():
            t.unlink()
        t.symlink_to(p)
    return []


def unlink(l1: Path) -> None:
    """Remove the links of an observation (the account's file count is limited and shared); refuses to touch real files."""
    if not l1.is_dir():
        return
    entries = list(l1.rglob("*"))
    links = [p for p in entries if p.is_symlink()]
    dirs = [p for p in entries if not p.is_symlink() and p.is_dir()]
    if len(links) + len(dirs) != len(entries):
        print(f"{l1} holds real files, left alone", flush=True)
        return
    for p in links:
        p.unlink()
    for d in sorted(dirs, key=lambda p: len(p.parts), reverse=True):
        d.rmdir()
    l1.rmdir()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("obsid", nargs="+")
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--caldb", type=Path, required=True)
    ap.add_argument("--hxmtsoft", type=Path, required=True)
    ap.add_argument("--sealed", type=Path, required=True, help="ObsIDs of the sealed test set, one per line")
    ap.add_argument("--out", default="reduced", choices=["reduced", "reduced_crab", "reduced_src"], help="directory of the results below the work directory")
    ap.add_argument("--only-sealed", action="store_true", help="reduce sealed ObsIDs, and only those, into <work>/sealed")
    args = ap.parse_args()
    sealed = set(args.sealed.read_text().split())
    cal = P.load_calibration(args.caldb, args.hxmtsoft)
    failed = 0
    for obsid in args.obsid:
        row, t = {"obsid": obsid}, time.perf_counter()
        out = args.work / ("sealed" if args.only_sealed else args.out) / obsid
        if (obsid in sealed) != args.only_sealed:
            row["status"] = "refused: not sealed" if args.only_sealed else "refused: sealed"
        elif (out / "DONE").exists():
            row["status"] = "skipped"
        else:
            l1 = args.work / "l1" / obsid
            problems = link(obsid, l1)
            if problems:
                row |= {"status": "refused", "problems": problems}
            else:
                part = args.work / "part" / out.parent.name / f"{obsid}-{socket.gethostname()}-{os.getpid()}"
                exps = P.reduce_obsid(l1, part, cal)
                (part / "exposures.json").write_text(json.dumps(exps, indent=1))
                (part / "DONE").write_text("ok\n")
                out.parent.mkdir(exist_ok=True)
                try:
                    part.rename(out)
                    row["status"] = "done"
                except OSError:                     # another job has finished the same observation meanwhile
                    row["status"] = "done: duplicate" if (out / "DONE").exists() else "failed: cannot rename"
                if not args.only_sealed:
                    row |= {"exposures": len(exps), "seconds": sum(e["seconds"] for e in exps)}
        unlink(args.work / "l1" / obsid)
        row["took_s"] = round(time.perf_counter() - t, 1)
        failed += not row["status"].startswith(("done", "skipped"))
        print(json.dumps(row), flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
