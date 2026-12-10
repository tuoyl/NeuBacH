"""Level-1 packages of a few Crab observations, fetched again for the comparison with hebkgmap.

    python -I scripts/report/crab_raw.py <urls_crab.txt> <destination> <ObsID> [<ObsID> ...]

The packages were deleted after the reduction; the official background model works on raw
channels, which the reduced cubes do not hold (scripts/cross_year/official_pha.py).
"""

import sys
import time
from pathlib import Path

from neubach.io import archive as A


def main():
    urls, dest = Path(sys.argv[1]), Path(sys.argv[2])
    packages = {p.obsid: p for p in A.parse_wget_list(urls.read_text(encoding="utf-8"))}
    for obsid in sys.argv[3:]:
        t = time.time()
        try:
            path = A.download(packages[obsid], dest)
            print(f"{obsid} {path.stat().st_size / 1e9:.1f} GB in {(time.time() - t) / 60:.0f} min", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"{obsid} failed {exc!r}", flush=True)


if __name__ == "__main__":
    main()
