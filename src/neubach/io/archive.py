"""Fetch Insight-HXMT level-1 archives and keep only the members we use.

A level-1 package (``HXMT_<ObsID>_L1_<ver>.taz``) is a gzip-compressed tar of
3-8 GB holding every telescope's data. The HE stage of this project needs only
the HE files and the orbit, attitude and EHK files, so a package is downloaded,
the needed members are extracted, and the package is deleted.
"""

from __future__ import annotations

import re
import subprocess
import tarfile
from dataclasses import dataclass
from fnmatch import fnmatch
from pathlib import Path

# Members kept for the HE stage, as glob patterns on the path inside the tar.
# The top-level ACS/ and AUX/ copies cover the whole ObsID; each exposure
# directory (<ObsID><nn>-<date>-...) carries its own ACS/ copy and the HE files.
HE_MEMBERS = (
    "*/ExpoList.XML",
    "*/FileList.FITS",
    "*/AUX/*_EHK_*",
    "*/AUX/*_SAA-Info_*",
    "*/ACS/*_Att_*",
    "*/ACS/*_Orbit_*",
    "*/HE/*",
)

_WGET_LINE = re.compile(r"-O\s+(?P<name>HXMT_(?P<obsid>P\d{10})_L1_\S+?\.taz)\s+(?P<url>https?://\S+)")


@dataclass(frozen=True)
class Package:
    obsid: str
    filename: str
    url: str


def parse_wget_list(text: str) -> list[Package]:
    """Parse the ``wget -c -t 0 -O <file> <url>`` lines the HXMT archive hands out."""
    packages = []
    for line in text.splitlines():
        m = _WGET_LINE.search(line)
        if m:
            packages.append(Package(m["obsid"], m["name"], m["url"]))
    return packages


def download(pkg: Package, dest_dir: Path, retries: int = 20) -> Path:
    """Download with resume; returns the local path. Uses curl, which ships with Windows and Git Bash."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    out = dest_dir / pkg.filename
    if out.exists() and out.stat().st_size == remote_size(pkg.url):
        return out
    cmd = [
        "curl", "-sS", "-L", "--fail",
        "--retry", str(retries), "--retry-all-errors",
        # a silent connection is dropped and resumed instead of hanging for ever
        "--speed-limit", "1024", "--speed-time", "60", "--connect-timeout", "30",
        "-C", "-", "-o", str(out), pkg.url,
    ]
    subprocess.run(cmd, check=True)
    return out


def remote_size(url: str) -> int | None:
    """Content-Length after redirects, or None if the server does not say."""
    r = subprocess.run(["curl", "-sIL", "--max-time", "60", url], capture_output=True, text=True)
    sizes = re.findall(r"(?im)^content-length:\s*(\d+)", r.stdout)
    return int(sizes[-1]) if sizes else None


def wanted(member: str, patterns: tuple[str, ...] = HE_MEMBERS) -> bool:
    return any(fnmatch(member, p) for p in patterns)


def extract(archive: Path, dest_dir: Path, patterns: tuple[str, ...] = HE_MEMBERS) -> list[Path]:
    """Extract the regular files matching ``patterns`` in one streaming pass.

    Paths are checked so that nothing is written outside ``dest_dir``.
    """
    dest_dir = dest_dir.resolve()
    written = []
    with tarfile.open(archive, mode="r|gz") as tar:
        for member in tar:
            if not member.isfile() or not wanted(member.name, patterns):
                continue
            target = (dest_dir / member.name).resolve()
            if dest_dir not in target.parents:
                raise ValueError(f"unsafe path in archive: {member.name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            src = tar.extractfile(member)
            with open(target, "wb") as f:
                while chunk := src.read(16 << 20):
                    f.write(chunk)
            written.append(target)
    return written
