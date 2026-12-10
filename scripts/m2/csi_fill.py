"""The CsI inputs of the seconds in which a box of detectors delivered no CsI events, completed from the other boxes.

    python -I scripts/m2/csi_fill.py <csi_gain.parquet> <out.parquet> <reduced dir> [<reduced dir> ...] [--previous 5]

The CsI monitors of the model are sums over the 17 science detectors. A box of six has been seen to deliver its NaI
events but no CsI events (2024-08-29/30 for 19 hours; docs/experiments/0027-csi-step-coherent.md): the sums read a
third low and the model takes it for a quieter particle environment (background 15% under-predicted). Here the
exposures are searched for such seconds (csi_silent_boxes of neubach.data.dataset, from the event rates alone), and
for each exposure that has them the CsI columns are rebuilt with the silent box completed by its share
(load_exposure with shares): the share it had, band by band, in the --previous exposures before it in which every
box worked (same directory, by start time; causal, so a new observation can be treated the same way).

Written: one row per second whose CsI inputs change, with time, exp_id, obsid, csi_silent and the 38 CsI inputs of
the model (self_csi_s*, csi_b*_s*, csia_b*_s*) as they should have been. predict.py --csi-fill puts them in place of
those of the cache; a table built with shares would hold them from the start. Printed: every exposure with silent
seconds, which box, how many seconds (of them with all detectors on), and the shares used.
"""
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from neubach.data import dataset as D

COLUMNS = ([f"self_csi_s{w}" for w in D.SMOOTH] + [f"{n}_b{k}_s{w}" for n in ("csi", "csia") for k in range(D.N_CSI) for w in D.SMOOTH])


def scan(root: Path) -> pd.DataFrame:
    """Every exposure of a directory: start, seconds with all detectors on, of them with a silent box, which box."""
    rows = []
    for p in sorted(root.glob("*/*_he.h5")):
        with h5py.File(p) as f:
            on = f["gti/hv"][:].astype(bool) & (f["gti/evt"][:] >= 1)
            rate = f["rates/csi_all" if "csi_all" in f["rates"] else "rates/csi"][:]
            other = f["rates/all"][:].astype(float) - rate
            start = float(f["time"][0])
        silent = D.csi_silent_boxes(rate, other, on)
        all_on = on.all(axis=1)
        rows.append({"path": str(p), "exp_id": p.name.replace("_he.h5", ""), "start": start, "on": int(all_on.sum()),
                     "silent": int((silent.any(axis=1) & all_on).sum()), "boxes": "".join(str(b) for b in range(D.N_BOX) if silent[all_on, b].any())})
    return pd.DataFrame(rows).sort_values("start").reset_index(drop=True)


def shares_before(exposures: pd.DataFrame, i: int, gain: pd.DataFrame, previous: int) -> tuple[dict, list[str]]:
    """Shares of the boxes from the ``previous`` exposures before row i in which every box worked."""
    total, used = None, []
    for j in range(i - 1, -1, -1):
        e = exposures.iloc[j]
        if e.silent or e.on < 1000:
            continue
        sums = D.exposure_box_sums(Path(e.path), gain)
        if sums is None or sums["silent"] or sums["seconds"] < 1000:
            continue
        total = {k: sums[k] + (0 if total is None else total[k]) for k in ("self_csi", "csi", "csia")}
        used.append(e.exp_id)
        if len(used) == previous:
            break
    if len(used) < previous:
        raise SystemExit(f"{exposures.iloc[i].exp_id}: only {len(used)} exposures before it in which every box works")
    return {k: v / v.sum(axis=0, keepdims=True) for k, v in total.items()}, used


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    previous = int(sys.argv[sys.argv.index("--previous") + 1]) if "--previous" in sys.argv else 5
    if "--previous" in sys.argv:
        args.remove(str(previous))
    gain, out, roots = pd.read_parquet(args[0]), Path(args[1]), [Path(a) for a in args[2:]]
    if out.exists():
        raise SystemExit(f"{out} exists")
    parts = []
    for root in roots:
        exposures = scan(root)
        hit = exposures[exposures.silent > 0]
        print(f"{root}: {len(exposures)} exposures, {len(hit)} with a box that delivers no CsI events", flush=True)
        for i, e in hit.iterrows():
            shares, used = shares_before(exposures, i, gain, previous)
            plain, filled = D.load_exposure(Path(e.path), gain), D.load_exposure(Path(e.path), gain, shares)
            if "csi_b0" not in plain:
                print(f"   {e.exp_id}: no CsI gains or spectra, left as it is", flush=True)
                continue
            a, b = plain[COLUMNS].to_numpy(float), filled[COLUMNS].to_numpy(float)
            changed = ~((a == b) | (np.isnan(a) & np.isnan(b))).all(axis=1)
            part = filled.loc[changed, ["time", "exp_id", "obsid", "csi_silent", "mask_good", "mask_wide"] + COLUMNS]
            parts.append(part)
            ratio = np.nanmedian(b[filled.csi_silent.to_numpy() & filled.all_on.to_numpy(), 1] / a[filled.csi_silent.to_numpy() & filled.all_on.to_numpy(), 1])
            print(f"   {e.exp_id}: box {e.boxes} silent in {e.silent} of {e.on} s with all detectors on; {int(changed.sum())} s rewritten "
                  f"({int((changed & filled.mask_wide.to_numpy()).sum())} usable, {int((changed & filled.mask_good.to_numpy()).sum())} good); "
                  f"total CsI rate x {ratio:.3f}; shares of the box: total {shares['self_csi'][int(e.boxes[0])]:.4f}, bands "
                  + " ".join(f"{v:.3f}" for v in shares["csi"][int(e.boxes[0])]) + f"; from {used[-1]} .. {used[0]}", flush=True)
    if not parts:
        raise SystemExit("nothing to rewrite")
    table = pd.concat(parts, ignore_index=True).sort_values("time", kind="stable").drop_duplicates("time", keep="first").reset_index(drop=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out, index=False)
    print(f"{out}: {len(table)} s of {table.exp_id.nunique()} exposures ({table.obsid.nunique()} observations)")


if __name__ == "__main__":
    main()
