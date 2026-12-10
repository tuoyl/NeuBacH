"""What the products need besides the trees: the error model and the reference of the checks.

    python -I scripts/cross_year/product_reference.py <model root> <blank reduced directory> [<test predictions>]

Writes into <model root>/models_live:

    error_model.npz   error model of the background (neubach.models.nuisance), from the blank-sky
                      spectra of the test year (default <model root>/cross_live), scaled on blocks
                      of time left out
    reference.json    blind detector and Earth-hidden seconds on the blank sky of the test year
                      (neubach.products.background.reference)
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from crab_check import all_on, predict_blank  # noqa: E402

from neubach.data import dataset as D  # noqa: E402
from neubach.data import frames as F  # noqa: E402
from neubach.models import nuisance as N  # noqa: E402
from neubach.models import spectrum as SP  # noqa: E402
from neubach.products import background as PB  # noqa: E402

BLOCKS = 8


def main():
    root, reduced = Path(sys.argv[1]), Path(sys.argv[2])
    test = Path(sys.argv[3]) if len(sys.argv) > 3 else root / "cross_live"
    models = root / "models_live"
    kev = D.pi_to_kev(D.SPEC_EDGES)
    # the cross-predictions of a retrained root are several gigabytes: only the rows and columns used are read
    file = test / "test_predictions.parquet"
    good = F.read(file, ["mask_good"]).mask_good.to_numpy()
    if "short_state" in F.columns(file):                              # the seconds of the short-pulse state are in no product (0041, 0045)
        good = good & ~F.read(file, ["short_state"]).short_state.to_numpy().astype(bool)
    info, obs, prd = SP.observation_counts(F.read(file, ["time", "obsid", "live", "mask_good"] + PB.S + PB.P, rows=good))
    model = N.build(obs, prd, info.exposure.to_numpy(), kev, blocks=BLOCKS)
    N.save(model, models / "error_model.npz", spectra=len(obs), source=str(test), blocks=BLOCKS)
    sd = np.sqrt(np.diag(model.covariance))
    print(f"error model from {len(obs)} spectra, covariance x{model.inflation:.2f}; 1 sigma per bin: median {100 * np.median(sd):.2f}%, "
          f"remainder {100 * np.median(model.rest):.2f}%", flush=True)
    print("amplitudes, 1 sigma: " + "; ".join(f"{n} {s:.3g}" for n, s in zip(model.names, np.sqrt(np.diag(model.C)))), flush=True)

    cache = root / "predictions_any_elevation.parquet"
    # without the bins of the blind detector, which the reference does not use
    blank = F.read(cache, [c for c in F.columns(cache) if not c.startswith("sb_")]) if cache.exists() else predict_blank(root)
    if "all_on" not in blank:
        blank = F.attach(blank, all_on(reduced, blank.exp_id.unique()), ["time"])
        blank["all_on"] = blank.all_on.fillna(False).astype(bool)
    meta = json.load(open(models / "features.json"))
    train_from = float(pd.read_parquet(root / "table.parquet", columns=["time"]).time.min())
    ref = PB.reference(blank, train_from, meta["train_until"])
    json.dump(ref, open(models / "reference.json", "w"), indent=1)
    print(json.dumps(ref, indent=1), flush=True)


if __name__ == "__main__":
    main()
