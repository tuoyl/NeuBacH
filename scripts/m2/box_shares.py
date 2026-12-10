"""The table of box sums by exposure: what each of the three boxes of detectors contributes to the CsI monitors.

    python -I scripts/m2/box_shares.py <csi_gain.parquet> <out box_shares.parquet> <reduced dir> [<reduced dir> ...] [--processes 3]

When a box of six detectors delivers its NaI events but no CsI events (2024-08-29/30; experiment 0029) the CsI
monitors, sums over the science detectors, are completed from the boxes that work, divided by their share
(neubach.data.dataset.fill_silent). The share is taken from the exposures before the one at hand
(shares_before: the last five of this table that start earlier), so the table is made once and stored with a model
root; load_exposure, build_table and the reader of the products (neubach.products.background.table) read it.

One row per exposure that gives shares (box_sums_row): at least 1000 s with all detectors on and the boxes alike, no
silent box, no box that delivers every event twice. Columns: exp_id, start (first second), seconds (summed, at most
3000 evenly spread), self_csi_<box>, csi_<box>_<band>, csia_<box>_<band> (counts). Exposures without a row in the
gain table are left out (the Crab observations have their own gains; a Crab exposure takes its shares from the blank
sky before it). Printed: how many exposures give shares and why the others do not, and the spread of the shares.
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from neubach.data import dataset as D

GAIN = None


def _init(gain_path):
    global GAIN
    GAIN = pd.read_parquet(gain_path)


def _row(path):
    row, reason = D.box_sums_row(Path(path), GAIN)
    return Path(path).name.split("_he.h5")[0], reason, row


def main():
    args = sys.argv[1:]
    processes = 3
    if "--processes" in args:
        processes = int(args[args.index("--processes") + 1])
        del args[args.index("--processes"):args.index("--processes") + 2]
    gain, out = args[0], Path(args[1])
    if out.exists():
        raise SystemExit(f"{out} exists")
    files = [str(p) for root in args[2:] for p in sorted(Path(root).glob("*/*_he.h5"))]
    rows, why = [], {}
    with Pool(processes, initializer=_init, initargs=(gain,)) as pool:
        for i, (exp_id, reason, row) in enumerate(pool.imap(_row, files, chunksize=4)):
            if row is None:
                why.setdefault(reason.split(" in ")[0].split(":")[0], []).append(exp_id)
                print(f"   {exp_id}: {reason}", flush=True)
            else:
                rows.append(row)
            if (i + 1) % 100 == 0:
                print(f"{i + 1} of {len(files)}", flush=True)
    table = pd.DataFrame(rows).sort_values("start").reset_index(drop=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out, index=False)
    print(f"{out}: {len(table)} of {len(files)} exposures give shares; not: " + "; ".join(f"{k} {len(v)}" for k, v in why.items()))
    box = table[[f"self_csi_{b}" for b in range(D.N_BOX)]].to_numpy()
    share = box / box.sum(axis=1, keepdims=True)
    print("share of each box in the CsI total, per exposure: mean " + " ".join(f"{v:.4f}" for v in share.mean(axis=0))
          + "; standard deviation " + " ".join(f"{v:.4f}" for v in share.std(axis=0)))
    five = np.array([D.shares_before(table, s)["self_csi"] for s in table.start.to_numpy()[D.SHARES_FROM:]])
    print(f"from the {D.SHARES_FROM} exposures before each: standard deviation " + " ".join(f"{v:.4f}" for v in five.std(axis=0))
          + "; largest step between consecutive exposures " + " ".join(f"{v:.4f}" for v in np.abs(np.diff(five, axis=0)).max(axis=0)))


if __name__ == "__main__":
    main()
