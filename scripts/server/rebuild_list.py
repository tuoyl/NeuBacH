"""Lists for scripts/server/rebuild_1k.py, from the split of the harness and the listings of the public archive.

    python -I scripts/server/rebuild_list.py harness/split_v1.csv <out dir> --archive data/archive_blank.json data/archive_crab.json
        [--unreadable data/server_unreadable.csv] [--from 2020-10-02] [--check <reduced directory> <ObsID> ...]

Writes
  rebuild_blank.txt     ObsID:TSTART:TSTOP:RA:DEC of the blank-sky training observations to rebuild (those of the
                        list of unreadable level-1 observations, or all not on disk when no list is given), from the
                        first day the continuous data can be read;
  rebuild_crab.txt      the same for the Crab observations of the development set;
  sealed_windows.csv    start,stop of every sealed observation, without names, 60 s wider on either side;
  sealed_ids.txt        their ObsIDs;
  check.txt             with --check: level-1 exposures already reduced, with the first and last second of their own
                        tables, to rebuild and compare (scripts/server/compare_1k.py).
The roles come from the split, the times and the target coordinates from the listings of the archive: TSTART and
TSTOP of a level-1 header are 3 s after ``tstart`` and ``tsop`` of the listing (found in 133 of 143 observations
reduced from level 1; the others differ by seconds to minutes at one end).
"""

import argparse
import csv
import json
from pathlib import Path

MARGIN = 60
LISTING_EARLY = 3
SHORTEST = 3000


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("split", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--archive", nargs="+", type=Path, required=True)
    ap.add_argument("--unreadable", type=Path)
    ap.add_argument("--from", dest="first", default="2020-10-02")
    ap.add_argument("--check", nargs="+", help="reduced directory, then ObsIDs")
    args = ap.parse_args()
    rows = list(csv.DictReader(open(args.split, encoding="utf-8")))
    listing = {r["obs_id"]: r for f in args.archive for r in json.load(open(f, encoding="utf-8"))["data"]["list"]}
    only = {r["obs_id"] for r in csv.DictReader(open(args.unreadable, encoding="utf-8"))} if args.unreadable else None
    sealed = [r for r in rows if r["role"].startswith("sealed")]
    lost = [r["obs_id"] for r in sealed if r["obs_id"] not in listing]
    if lost:
        raise SystemExit(f"sealed observations without an entry in the listings: {lost[:5]}")

    def window(obsid):
        a = listing[obsid]
        return int(a["tstart"]) + LISTING_EARLY, int(a["tsop"]) + LISTING_EARLY

    closed = sorted((window(r["obs_id"])[0] - MARGIN, window(r["obs_id"])[1] + MARGIN) for r in sealed)

    def outside(t0, t1):
        """The longest part of [t0, t1] that touches no sealed observation (consecutive observations overlap by the
        slew, a few hundred seconds), or None when less than SHORTEST remains."""
        parts, a = [], t0
        for lo, hi in closed:
            if hi < a or lo > t1:
                continue
            if lo - 1 >= a:
                parts.append((a, lo - 1))
            a = max(a, hi + 1)
        if a <= t1:
            parts.append((a, t1))
        best = max(parts, key=lambda p: p[1] - p[0], default=None)
        return best if best and best[1] - best[0] + 1 >= SHORTEST else None

    def item(obsid, t0=None, t1=None):
        a = listing[obsid]
        w = outside(*window(obsid)) if t0 is None else (t0, t1)
        return "" if w is None else "%s:%d:%d:%.4f:%.4f\n" % (obsid, *w, float(a["ra"]), float(a["dec"]))

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "sealed_ids.txt").write_text("".join(r["obs_id"] + "\n" for r in sealed), newline="\n")
    (args.out / "sealed_windows.csv").write_text("".join("%d,%d\n" % (window(r["obs_id"])[0] - MARGIN, window(r["obs_id"])[1] + MARGIN) for r in sealed), newline="\n")
    sealed_ids = {r["obs_id"] for r in sealed}
    for kind, role, name in (("blank", "train", "rebuild_blank.txt"), ("crab", "dev", "rebuild_crab.txt")):
        pick = [r for r in rows if r["kind"] == kind and r["role"] == role and r["on_disk"] == "False" and r["start_utc"][:10] >= args.first
                and r["obs_id"] not in sealed_ids and r["obs_id"] in listing and (only is None or kind != "blank" or r["obs_id"] in only)]
        pick.sort(key=lambda r: window(r["obs_id"])[0])
        (args.out / name).write_text("".join(item(r["obs_id"]) for r in pick), newline="\n")
        whole = [window(r["obs_id"]) for r in pick]
        cut = [outside(*w) for w in whole]
        seconds = [c[1] - c[0] for c in cut if c]
        print(name, len(pick), "observations,", round(sum(seconds) / 1e6, 2), "Ms, longest", max(seconds, default=0), "s;",
              pick[0]["start_utc"][:10] if pick else "", "to", pick[-1]["start_utc"][:10] if pick else "",
              "| shortened next to a sealed observation:", sum(1 for w, c in zip(whole, cut) if c and c != w),
              "by", sum((w[1] - w[0]) - (c[1] - c[0]) for w, c in zip(whole, cut) if c), "s; left out:", [r["obs_id"] for r, c in zip(pick, cut) if c is None])
    print("sealed", len(sealed))
    if args.check:
        import h5py

        lines = []
        for obsid in args.check[1:]:
            if obsid in sealed_ids:
                raise SystemExit(f"{obsid} is sealed")
            files = sorted((Path(args.check[0]) / obsid).glob("*_he.h5"))
            if len(files) != 1:
                raise SystemExit(f"{obsid}: {len(files)} exposures, one wanted")
            with h5py.File(files[0]) as h:
                lines.append(item(obsid, int(h["time"][0]), int(h["time"][-1])))
        (args.out / "check.txt").write_text("".join(lines), newline="\n")
        print("check.txt", len(lines))


if __name__ == "__main__":
    main()
