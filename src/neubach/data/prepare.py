"""Download level-1 packages one at a time, keep only the HE products, and delete the rest.

Usage::

    python -m neubach.data.prepare urls.txt --root data [--only P0202041146 ...]
           [--keep-archive] [--keep-l1]

``urls.txt`` holds the ``wget -c -t 0 -O <file> <url>`` lines from the HXMT archive.
Per ObsID the steps are: download (resumable) -> extract HE, orbit, attitude and
EHK files -> reduce each exposure -> delete the package and the extracted event
files. A finished ObsID leaves ``reduced/<ObsID>/DONE`` and is skipped on rerun.
Sizes and timings go to ``<root>/prepare_log.csv``.

``--caldb`` (the ``CALDB*`` directory holding ``data/hxmt``) gives the Channel -> PI
table; ``--hxmtsoft`` (the ``hxmtsoft*`` source directory) gives the geographic
high-background maps used by hegtigen. Without them the cube stays in raw
Channel and the map condition is left True; both are recorded in the output.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import time
from pathlib import Path

from neubach.data import hxmt_he as H
from neubach.data import reduce as R
from neubach.io import archive as A


def load_calibration(caldb: Path | None, hxmtsoft: Path | None) -> dict:
    """Channel -> PI table from CALDB and satellite-position maps from the HXMTSOFT refdata."""
    cal = {"chan2pi": None, "satpos": None}
    if caldb is not None:
        files = sorted((caldb / "data/hxmt/he/bcf").glob("hxmt_he_e2p_*.fits"))
        if not files:
            raise FileNotFoundError(f"no hxmt_he_e2p_*.fits under {caldb}")
        cal["chan2pi"] = H.load_chan2pi(files[-1])  # one file so far; the name carries its date
    if hxmtsoft is not None:
        cal["satpos"] = H.load_satpos_maps(hxmtsoft / "hxmt/HE/refdata")
    return cal


def _du(paths) -> int:
    return sum(p.stat().st_size for p in paths if p.is_file())


def reduce_obsid(l1_dir: Path, out_dir: Path, cal: dict | None = None) -> list[dict]:
    """Reduce every exposure found under an extracted ObsID directory."""
    cal = cal or {"chan2pi": None, "satpos": None}
    # <program>/<ObsID>/{ACS,AUX}/*.FITS cover the whole ObsID
    obs_level = sorted([*l1_dir.glob("*/*/ACS/*.FITS"), *l1_dir.glob("*/*/AUX/*.FITS")])
    results = []
    for evt in sorted(l1_dir.glob("**/HE/*_HE-Evt_*.FITS")):
        exp_dir = evt.parent.parent
        exp_id = exp_dir.name
        t = time.perf_counter()
        ev, meta = R.open_events(evt)
        t0 = int(meta["TSTART"]) if meta["TSTART"] is not None else int(ev["Time"][0])
        t1 = int(meta["TSTOP"]) + 1 if meta["TSTOP"] is not None else int(ev["Time"][-1]) + 1
        red = R.reduce_events(ev, t0, t1 - t0, chan2pi=cal["chan2pi"])
        del ev
        # event lists (HE-Evt, HE-ShltEvt) are not housekeeping
        hk_files = [p for p in (exp_dir / "HE").glob("*.FITS") if "Evt_" not in p.name]
        # exposure-level orbit/attitude/EHK override the ObsID-level copies of the same kind
        exp_acs = [*(exp_dir / "ACS").glob("*.FITS"), *(exp_dir / "AUX").glob("*.FITS")]
        kinds = {p.name.split("_")[2] for p in exp_acs}
        hk_files += exp_acs + [p for p in obs_level if p.name.split("_")[2] not in kinds]
        R.REPAIRED_TIME.clear()
        table = R.build_hk_table(hk_files, red.time)
        repaired = list(R.REPAIRED_TIME)
        out_dir.mkdir(parents=True, exist_ok=True)
        pq = out_dir / f"{exp_id}_hk.parquet"
        table.to_parquet(pq, index=False)
        red.quality = H.quality(table, H.read_event_gti(evt, red.time), cal["satpos"])
        h5 = out_dir / f"{exp_id}_he.h5"
        R.write_h5(red, h5, extra_attrs={"exp_id": exp_id, "source_file": evt.name,
                                         "satpos_map_applied": cal["satpos"] is not None,
                                         **{k: v for k, v in meta.items()}})
        good = red.quality["good"]
        results.append({
            "exp_id": exp_id, "seconds": int(len(red.time)), "events": red.attrs["n_events"],
            "evt_bytes": evt.stat().st_size, "h5_bytes": h5.stat().st_size,
            "parquet_bytes": pq.stat().st_size, "hk_columns": table.shape[1],
            "hk_all_nan": [c for c in table.columns if table[c].isna().all()],
            "time_rebuilt_from_tstart": repaired,
            "spectral_axis": red.attrs["spectral_axis"],
            "good_seconds_per_det": [int(x) for x in good.sum(axis=0)],
            "glitch_events": int(red.rates["glitch"].sum()),
            "reduce_s": round(time.perf_counter() - t, 1),
        })
    return results


def process(pkg: A.Package, root: Path, keep_archive: bool, keep_l1: bool, cal: dict | None = None,
            reduced: str = "reduced") -> dict:
    out_dir = root / reduced / pkg.obsid
    if (out_dir / "DONE").exists():
        return {"obsid": pkg.obsid, "status": "skipped"}
    row = {"obsid": pkg.obsid, "package": pkg.filename}

    t = time.perf_counter()
    arc = A.download(pkg, root / "raw")
    row["download_s"] = round(time.perf_counter() - t, 1)
    row["archive_bytes"] = arc.stat().st_size

    t = time.perf_counter()
    l1_dir = root / "l1" / pkg.obsid
    files = A.extract(arc, l1_dir)
    row["extract_s"] = round(time.perf_counter() - t, 1)
    row["extracted_bytes"] = _du(files)

    exps = reduce_obsid(l1_dir, out_dir, cal)
    row["exposures"] = len(exps)
    row["reduce_s"] = round(sum(e["reduce_s"] for e in exps), 1)
    row["reduced_bytes"] = _du(out_dir.glob("*"))
    (out_dir / "exposures.json").write_text(json.dumps(exps, indent=1))

    if not keep_archive:
        arc.unlink()
    if not keep_l1:
        for evt in l1_dir.glob("**/HE/*Evt_*.FITS"):
            evt.unlink()
    row["kept_l1_bytes"] = _du(l1_dir.glob("**/*")) if l1_dir.exists() else 0
    (out_dir / "DONE").write_text("ok\n")
    row["status"] = "done"
    return row


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("url_list", type=Path)
    ap.add_argument("--root", type=Path, default=Path("data"))
    ap.add_argument("--only", nargs="*", help="ObsIDs to process (default: all in the list)")
    ap.add_argument("--keep-archive", action="store_true")
    ap.add_argument("--keep-l1", action="store_true", help="also keep the extracted HE event files")
    ap.add_argument("--caldb", type=Path, help="CALDB directory (holds data/hxmt/he/bcf)")
    ap.add_argument("--hxmtsoft", type=Path, help="HXMTSOFT source directory (holds hxmt/HE/refdata)")
    ap.add_argument("--reduced", default="reduced",
                    help="name of the output directory under <root>; a new name reprocesses everything")
    ap.add_argument("--download-only", action="store_true",
                    help="fetch the packages into <root>/raw and stop; nothing is extracted or deleted")
    args = ap.parse_args(argv)

    pkgs = A.parse_wget_list(args.url_list.read_text(encoding="utf-8"))
    if args.only:
        pkgs = [p for p in pkgs if p.obsid in set(args.only)]
    if args.download_only:
        for i, pkg in enumerate(pkgs, 1):
            t = time.perf_counter()
            try:
                arc = A.download(pkg, args.root / "raw")
                print(f"[{i}/{len(pkgs)}] {pkg.obsid} {arc.stat().st_size / 1e9:.2f} GB "
                      f"{time.perf_counter() - t:.0f} s", flush=True)
            except Exception as exc:  # resumable: rerun to retry
                print(f"[{i}/{len(pkgs)}] {pkg.obsid} FAILED {exc!r}", flush=True)
        return
    cal = load_calibration(args.caldb, args.hxmtsoft)
    log = args.root / "prepare_log.csv"
    fields = ["obsid", "package", "status", "download_s", "archive_bytes", "extract_s",
              "extracted_bytes", "exposures", "reduce_s", "reduced_bytes", "kept_l1_bytes", "error"]
    for pkg in pkgs:
        try:
            row = process(pkg, args.root, args.keep_archive, args.keep_l1, cal, args.reduced)
        except Exception as exc:  # keep going; the failure is logged and the ObsID retried next run
            row = {"obsid": pkg.obsid, "package": pkg.filename, "status": "failed", "error": repr(exc)}
        print(json.dumps(row), flush=True)
        if row["status"] == "skipped":
            continue
        new = not log.exists()
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            if new:
                w.writeheader()
            w.writerow(row)


if __name__ == "__main__":
    main()
