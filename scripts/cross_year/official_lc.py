"""Background light curves of hebkgmap next to ours, second by second.

    python -I scripts/cross_year/official_lc.py <predictions> <table.parquet or -> <reduced directory>
           <raw-channel spectra> <CALDB>/data/hxmt/bkg/hebkg <output .npz> [mask column]

For every observation of the predictions the seconds of the mask (``mask_good``, or the column
named) are given to the light-curve branch of hebkgmap as re-implemented in official_bkg.py,
one observation at a time. Written per second: observed counts, our prediction and the official
rate in three bands, the statistical error of the official rate (blind detector and high
channels drawn again) and whether the second lies in a 16 s bin for which hebkgmap has a model.

The table is only read for the exposure of each second when the predictions do not carry it.
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import official_bkg as O  # noqa: E402

from neubach.data import dataset as D  # noqa: E402

warnings.simplefilter("ignore", pd.errors.PerformanceWarning)
kev = D.pi_to_kev(D.SPEC_EDGES)
BANDS = {"26-100": (0, int(np.flatnonzero(kev <= 102.5)[-1])), "100-150": (int(np.flatnonzero(kev >= 102.5)[0]), int(np.flatnonzero(kev <= 154)[-1])),
         "150-258": (int(np.flatnonzero(kev >= 150)[0]), D.N_SPEC)}
DRAWS = 20


def main():
    pred_file, table, reduced, pha_dir, refdir, out = (Path(a) for a in sys.argv[1:7])
    mask = sys.argv[7] if len(sys.argv) > 7 else "mask_good"
    have = {f.stem for f in pha_dir.glob("*.npz")}
    pred = pd.read_parquet(pred_file)
    if "exp_id" not in pred:
        pred = pred.merge(pd.read_parquet(table, columns=["time", "exp_id"]), on="time", how="left")
    pred = pred[pred[mask] & pred.exp_id.isin(have)].sort_values("time").reset_index(drop=True)
    ref = O.Reference(refdir)
    rng = np.random.default_rng(11)
    pi = [(int(D.SPEC_EDGES[a]), int(D.SPEC_EDGES[b])) for a, b in BANDS.values()]
    res = {k: [] for k in ("time", "live", "good", "covered", "obs", "ours", "official", "official_err", "obsid")}
    for obsid, g in pred.groupby("obsid", sort=False):
        t, pha = O.gather(obsid, g, reduced, pha_dir, O.S + O.P + ["mask_good"])
        if t is None or len(t) < 300:
            continue
        r = O.official_lc(ref, t.time.to_numpy(float), t.lon.to_numpy(), t.lat.to_numpy(), t.dead.to_numpy(), pha, pi, rng, DRAWS)
        if r is None:
            continue
        curve, covered = r
        s, p = t[O.S].to_numpy(float), t[O.P].to_numpy(float)
        res["time"].append(t.time.to_numpy(float))
        res["live"].append(t.live.to_numpy(float))
        res["good"].append(t.mask_good.to_numpy(bool))
        res["covered"].append(covered)
        res["obs"].append(np.stack([s[:, a:b].sum(1) for a, b in BANDS.values()], axis=1))
        res["ours"].append(np.stack([p[:, a:b].sum(1) for a, b in BANDS.values()], axis=1))
        res["official"].append(curve[0].T)
        res["official_err"].append(curve[1:].std(axis=0).T)
        res["obsid"].append(np.full(len(t), obsid))
        c = covered
        O.log(f"{obsid}: {len(t)} s, {int(c.sum())} with an official model; 26-100 keV observed / ours / official: "
              f"{res['obs'][-1][c, 0].sum() / c.sum():.1f} / {res['ours'][-1][c, 0].sum() / c.sum():.1f} / {res['official'][-1][c, 0].sum() / c.sum():.1f} per second")
    np.savez_compressed(out, bands=np.array(list(BANDS)), **{k: np.concatenate(v) for k, v in res.items()})


if __name__ == "__main__":
    main()
