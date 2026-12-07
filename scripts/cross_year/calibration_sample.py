"""The observations a calibration leaves out: those the products mark with "blind detector off its prediction".

    python -I scripts/cross_year/calibration_sample.py <root (table.parquet, cross_live)> <models directory>

Reads reference.json of the models directory (product_reference.py) and the cross-predicted blank sky of the root on
its usable seconds, and writes into the models directory

    calibration_sample.json   the observations whose blind detector is off its prediction by the rule of the
                              products (neubach.products.background.blind_flagged), which tie_fit.py and
                              occult_fit.py then leave out
    error_model.npz           the error model of the good time (as product_reference.py builds it) without them

The products tell the user that the background of such an observation is not to be trusted; the error model is the
error of the others (docs/experiments/0006-product-sample.md).
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tie_fit as TF  # noqa: E402

from neubach.data import dataset as D  # noqa: E402
from neubach.data import frames as F  # noqa: E402
from neubach.models import nuisance as N  # noqa: E402
from neubach.models import spectrum as SP  # noqa: E402
from neubach.products import background as PB  # noqa: E402

BLOCKS = 8
NAME = "calibration_sample.json"


def main():
    root, models = Path(sys.argv[1]), Path(sys.argv[2])
    ref = json.load(open(models / "reference.json"))
    p = TF.load(root)
    flagged = PB.blind_flagged(p[["obsid", "time", "blind_on", "blind_lo", "blind_lo_pred", "blind_hi", "blind_hi_pred"]], ref)
    observations = int(p.obsid.nunique())
    del p
    json.dump({"left_out": flagged, "observations": observations,
               "rule": f"blind detector off its prediction by more than {PB.FLAG_SIGMA} sigma in one of its two bands over the usable seconds "
                       f"(neubach.products.background.blind_flagged, reference.json of this directory)"},
              open(models / NAME, "w"), indent=1)
    print(f"{len(flagged)} of {observations} observations left out of the calibrations: " + " ".join(flagged), flush=True)

    file = root / "cross_live" / "test_predictions.parquet"
    good = F.read(file, ["mask_good"]).mask_good.to_numpy()
    if "short_state" in F.columns(file):                              # the seconds of the short-pulse state are in no product (0041, 0045)
        good = good & ~F.read(file, ["short_state"]).short_state.to_numpy().astype(bool)
    info, obs, prd = SP.observation_counts(F.read(file, ["time", "obsid", "live", "mask_good"] + PB.S + PB.P, rows=good))
    keep = ~np.isin(info.index.to_numpy().astype(str), flagged)
    lo, hi = TF.window()
    if np.isfinite(lo) or np.isfinite(hi):                            # the error model of one era (experiment 0007)
        inside = ((info.start >= lo) & (info.start < hi)).to_numpy()
        print(f"observations that start in [{lo}, {hi}): {int(inside.sum())} of {len(inside)}", flush=True)
        info, obs, prd, keep = info[inside], obs[inside], prd[inside], keep[inside]
    kev = D.pi_to_kev(D.SPEC_EDGES)
    for name, k in (("all observations (as product_reference.py)", np.ones(len(keep), bool)), ("without the flagged", keep)):
        model = N.build(obs[k], prd[k], info.exposure.to_numpy()[k], kev, blocks=BLOCKS)
        sd = np.sqrt(np.diag(model.covariance))
        print(f"error model, {name}: {int(k.sum())} spectra, covariance x{model.inflation:.2f}; 1 sigma per bin: median {100 * np.median(sd):.2f}%, "
              f"remainder {100 * np.median(model.rest):.2f}%", flush=True)
    N.save(model, models / "error_model.npz", spectra=int(keep.sum()), source=f"{file}, without the observations of {NAME}", blocks=BLOCKS)
    print("amplitudes, 1 sigma: " + "; ".join(f"{n} {s:.3g}" for n, s in zip(model.names, np.sqrt(np.diag(model.C)))), flush=True)


if __name__ == "__main__":
    main()
