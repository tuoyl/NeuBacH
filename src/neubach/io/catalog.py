"""Catalogue level-1 packages without downloading them.

``ExpoList.XML`` is the first file in every package, so the first few tens of
kilobytes are enough to learn the target, pointing, dates and exposures. The
package size comes from a HEAD request.

Usage::

    python -m neubach.io.catalog urls.txt --out data/catalog.csv
"""

from __future__ import annotations

import argparse
import csv
import io
import re
import subprocess
import tarfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from neubach.io import archive as A

FIELDS = ["obsid", "target", "ra", "dec", "date_obs", "date_end", "tstart", "tstop",
          "n_exposures", "package", "bytes", "error"]


def expolist_from_head(head: bytes) -> str:
    """ExpoList.XML text from the leading bytes of a .taz package."""
    raw = zlib.decompressobj(31).decompress(head)  # tolerates a truncated stream
    try:
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r|") as tar:
            for m in tar:
                if m.name.endswith("ExpoList.XML"):
                    return tar.extractfile(m).read().decode("utf-8", "replace")
    except tarfile.ReadError:
        pass
    raise ValueError("ExpoList.XML not found in the leading bytes")


def parse_expolist(xml: str) -> dict:
    def tag(name):
        m = re.search(rf"<{name}[^>]*>([^<]*)</{name}>", xml)
        return m.group(1).strip() if m else ""

    return {
        "target": tag("Target"), "ra": tag("Ra_pnt"), "dec": tag("Dec_pnt"),
        "date_obs": tag("DATE-OBS"), "date_end": tag("DATE-END"),
        "tstart": tag("Tstart"), "tstop": tag("Tstop"),
        "n_exposures": tag("Exposure_Number"),
    }


def parse_fits_cards(head: bytes) -> dict:
    """Fallback when ExpoList.XML is not near the start: read header cards of the first FITS files.

    The member order inside a package varies. Dates then come from one exposure
    rather than the whole ObsID, and the number of exposures is unknown.
    """
    text = zlib.decompressobj(31).decompress(head).decode("latin-1")

    def card(key, quoted):
        pat = rf"{key:<8}= '([^']*)'" if quoted else rf"{key:<8}=\s*([-+0-9.Ee]+)"
        m = re.search(pat, text)
        return m.group(1).strip() if m else ""

    out = {"target": card("OBJECT", True), "ra": card("RA_PNT", False), "dec": card("DEC_PNT", False),
           "date_obs": card("DATE-OBS", True), "date_end": card("DATE-END", True),
           "tstart": card("TSTART", False), "tstop": card("TSTOP", False), "n_exposures": ""}
    if not out["date_obs"]:
        raise ValueError("no ExpoList.XML and no DATE-OBS card in the leading bytes")
    return out


def describe(pkg: A.Package, head_bytes: int = 65536) -> dict:
    row = {"obsid": pkg.obsid, "package": pkg.filename}
    try:
        row["bytes"] = A.remote_size(pkg.url)
        r = subprocess.run(["curl", "-sL", "--max-time", "120", "--retry", "3",
                            "-r", f"0-{head_bytes - 1}", pkg.url], capture_output=True, check=True)
        try:
            row.update(parse_expolist(expolist_from_head(r.stdout)))
        except ValueError:
            row.update(parse_fits_cards(r.stdout))
    except Exception as exc:
        row["error"] = repr(exc)
    return row


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("url_list", type=Path)
    ap.add_argument("--out", type=Path, default=Path("data/catalog.csv"))
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)
    pkgs = A.parse_wget_list(args.url_list.read_text(encoding="utf-8"))
    with ThreadPoolExecutor(args.workers) as pool:
        rows = list(pool.map(describe, pkgs))
    rows.sort(key=lambda r: r.get("date_obs") or "9")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} packages, {sum(1 for r in rows if r.get('error'))} errors -> {args.out}")


if __name__ == "__main__":
    main()
