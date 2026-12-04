"""The expectation of the CsI rates that the step detector of predict.py --csi-step compares an observation with.

    python -I scripts/m2/csi_step.py <cache dir of the blank sky, made with --all> <cut, mission seconds> <out.npz> [threshold, default 0.1]
    python -I scripts/m2/csi_step.py <cache dir, made with --all> --apply <existing .npz>

Fits the expected logarithm of the total CsI rate and of its nine bands (neubach.models.structured.csi_step_fit) on every
7th usable second before the cut, as fit.py --csi-scale did, and writes the coefficients, the threshold and the cut.
Prints the scale of every observation of the cache the detector acts on, before and after the cut, and how near the
ordinary observations come to the threshold: an observation it acts on inside the training period is a reason to stop
and look (0025: the detector on the total rate alone acted on P0202041079, which is another instrumental state, and
every fit changed).
--apply: nothing is fitted or written; the same list for another cache (the Crab, the blank sky from the launch on)
with the coefficients of an existing file.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from neubach.models import structured as M2


def main():
    cache = Path(sys.argv[1])
    names = json.load(open(cache / "names.json"))["features"]
    meta = pd.read_parquet(cache / "meta.parquet", columns=["time", "obsid", "mask_wide"])
    x = np.load(cache / "x.npy", mmap_mode="r")
    t, wide, obsid = meta.time.to_numpy(), meta.mask_wide.to_numpy(bool), meta.obsid.astype(str).to_numpy()
    if sys.argv[2] == "--apply":
        z = np.load(sys.argv[3])
        coef, threshold, cut, out = z["coef"], float(z["threshold"]), float(z["cut"]), sys.argv[3]
        print(f"{cache} with the expectation of {out}")
    else:
        cut, out = float(sys.argv[2]), Path(sys.argv[3])
        threshold = float(sys.argv[4]) if len(sys.argv) > 4 else 0.1
        if out.exists():
            raise SystemExit(f"{out} exists")
        seventh = np.zeros(len(t), bool)
        seventh[::7] = True
        rows = wide & (t < cut) & seventh
        coef = M2.csi_step_fit(x, names, rows)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, coef=coef, threshold=threshold, cut=cut, columns=np.array([M2.CSI_TOTAL, *M2.CSI_BANDS]))
        print(f"{out}: fitted on {int(rows.sum())} s before the cut")
    _, fired, per = M2.csi_step_scale(x, names, obsid, coef, wide, threshold, table=True)
    start = pd.Series(t).groupby(obsid).min().reindex(per.index)
    inside = (start < cut).to_numpy()
    bands = per[list(M2.CSI_BANDS)]
    least = bands.abs().min(axis=1) * np.where((bands > 0).all(axis=1) | (bands < 0).all(axis=1), 1.0, 0.0)     # 0 unless all nine agree in sign
    print(f"  {len(per)} observations with usable seconds, {int(inside.sum())} before the cut; threshold {threshold}")
    for label, m in (("before the cut", inside), ("after the cut", ~inside)):
        m = m & ~per.index.isin(list(fired))
        if m.any():
            print(f"  {label}, not acted on: total, robust sd {100 * 1.4826 * (per.total[m] - per.total[m].median()).abs().median():.1f}%, median {per.total[m].median():+.3f}; "
                  f"smallest band deviation where all nine agree in sign, largest {least[m].max():.3f} ({least[m].idxmax()})")
    for o, s in fired.items():
        print(f"  acts on {o} ({'before' if start[o] < cut else 'after'} the cut, {2012 + start[o] / 31557600:.2f}): scale {np.exp(s):.3f}; bands {bands.loc[o].min():+.3f} to {bands.loc[o].max():+.3f}")
    if not fired:
        print("  acts on no observation")
    if any(start[o] < cut for o in fired):
        print("  WARNING: the detector acts inside the training period; the fits did not see scaled inputs for these observations")


if __name__ == "__main__":
    main()
