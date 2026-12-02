"""One reduced directory out of several (the sources stay as they are).

    python -I scripts/cross_year/union.py <new directory> <reduced directory> [<reduced directory> ...] [--ids <file>]

The scripts of this directory read one reduced directory. Observations reduced at different times live in several
(`reduced2`: downloaded level 1, `reduced_server`: reduced on the HXMT server from level 1, `reduced_1k`: rebuilt
there from the continuous data). Every finished observation (with DONE) of the sources gets a directory in the new
one, by hard links where the file system has them and by copies where it has not (exFAT); an ObsID found in two
sources is taken from the first and reported. Nothing is written into a source. DONE is written last, so a run that
was interrupted is completed by running it again. With --ids only the listed ObsIDs are taken.
Writes <new directory>/sources.csv (ObsID, source, exposures). The sealed directory is refused as a source.
"""

import argparse
import csv
import os
import shutil
from pathlib import Path


def place(src: Path, dest: Path) -> str:
    try:
        os.link(src, dest)
        return "link"
    except OSError:
        shutil.copy2(src, dest)
        return "copy"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("sources", nargs="+", type=Path)
    ap.add_argument("--ids", type=Path)
    args = ap.parse_args()
    if any("sealed" in p.name.lower() for p in args.sources):
        raise SystemExit("a sealed directory is not a source")
    only = set(args.ids.read_text().split()) if args.ids else None
    args.out.mkdir(parents=True, exist_ok=True)
    listing = args.out / "sources.csv"
    known = {r["obsid"]: r for r in csv.DictReader(open(listing, encoding="utf-8"))} if listing.exists() else {}
    new, twice, how = 0, [], {"link": 0, "copy": 0}
    for src in args.sources:
        for d in sorted(p for p in src.iterdir() if p.is_dir() and (p / "DONE").exists()):
            if only is not None and d.name not in only:
                continue
            dest = args.out / d.name
            if (dest / "DONE").exists():
                if known.get(d.name, {}).get("source") != str(src):
                    twice.append((d.name, str(src)))
                continue
            dest.mkdir(exist_ok=True)
            n = 0
            for f in sorted(d.iterdir()):
                if f.is_file() and f.name != "DONE":
                    if not (dest / f.name).exists() or (dest / f.name).stat().st_size != f.stat().st_size:
                        how[place(f, dest / f.name)] += 1
                    n += f.name.endswith("_he.h5")
            place(d / "DONE", dest / "DONE")
            known[d.name] = {"obsid": d.name, "source": str(src), "exposures": n}
            new += 1
    with open(listing, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["obsid", "source", "exposures"])
        w.writeheader()
        w.writerows(known[k] for k in sorted(known))
    print(f"{new} observations put into {args.out} ({len(known)} there now; files linked {how['link']}, copied {how['copy']}); "
          f"found again in another source and left: {len(twice)} {twice[:5]}")


if __name__ == "__main__":
    main()
