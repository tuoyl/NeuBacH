"""Background spectra of Crab observations: ours and hebkgmap (re-implemented) in the official good time.

    python -I scripts/cross_year/crab_official.py <Crab predictions> <reduced Crab directory> <raw-channel spectra>
           <CALDB>/data/hxmt/bkg/hebkg <output .npz>

Per observation with raw-channel spectra: observed counts, our background and the official background
in the 39 bins, the official background with its inputs drawn again (its statistical error), and the exposure. Light curves:
official_lc.py with the same predictions.
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import official_bkg as O  # noqa: E402

warnings.simplefilter("ignore", pd.errors.PerformanceWarning)


def main():
    pred_file, reduced, pha_dir, refdir, out = (Path(a) for a in sys.argv[1:6])
    have = {f.stem for f in pha_dir.glob("*.npz")}
    pred = pd.read_parquet(pred_file)
    pred = pred[pred.mask_good & pred.exp_id.isin(have)].sort_values("time").reset_index(drop=True)
    ref = O.Reference(refdir)
    rng = np.random.default_rng(3)
    rows = []
    for obsid, g in pred.groupby("obsid", sort=False):
        t, pha = O.gather(obsid, g, reduced, pha_dir, O.S + O.P)
        if t is None:
            continue
        _, empty = ref.model(float(t.time.mean()))
        cell, kind = O.cells(t.lon.to_numpy(), t.lat.to_numpy(), t.desc.to_numpy())
        keep = ~empty[kind, cell]
        t, pha = t[keep].reset_index(drop=True), pha[keep]
        b = O.rebin(O.official(ref, t.time.to_numpy(), t.lon.to_numpy(), t.lat.to_numpy(), t.desc.to_numpy(), t.dead.to_numpy(), pha, rng, O.DRAWS))
        rows.append({"obsid": obsid, "start": float(t.time.min()), "exposure": float(t.live.sum()), "obs": t[O.S].to_numpy(float).sum(0),
                     "ours": t[O.P].to_numpy(float).sum(0), "official": b[0], "official_var": b[1:].var(axis=0), "official_draws": b[1:]})
        lo = O.kev[1:] <= 102.5
        r = rows[-1]
        O.log(f"{obsid}: {r['exposure'] / 1e3:.1f} ks ({int((~keep).sum())} s without a map); 26-100 keV per second: observed {r['obs'][lo].sum() / r['exposure']:.1f}, "
              f"background ours {r['ours'][lo].sum() / r['exposure']:.1f}, official {r['official'][lo].sum() / r['exposure']:.1f} "
              f"(+- {r['official_draws'][:, lo].sum(1).std() / r['exposure']:.1f}); official / ours: 26-100 {r['official'][lo].sum() / r['ours'][lo].sum():.3f}, "
              f"above {r['official'][~lo].sum() / r['ours'][~lo].sum():.3f}")
    np.savez(out, obsid=np.array([r["obsid"] for r in rows]), **{k: np.array([r[k] for r in rows]) for k in ("start", "exposure", "obs", "ours", "official", "official_var", "official_draws")})


if __name__ == "__main__":
    main()
