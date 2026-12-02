"""Train the count-rate trees on the training period and keep them, to apply to other observations.

    python scripts/cross_year/train_save.py            -> <root>/models_live/

One model per spectral bin of the science detectors (inputs of neubach.models.spectrum),
and two for the blind detector (26-100 and 100-250 keV) with none of its own counts among
the inputs. The split follows NEUBACH_CROSS; features.json lists the inputs of each model.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from run import ROOT, make_split  # noqa: E402

from neubach.data import dataset as D  # noqa: E402
from neubach.models import baseline as B  # noqa: E402
from neubach.models import spectrum as SP  # noqa: E402


def main():
    out = ROOT / "models_live"
    out.mkdir(exist_ok=True)
    df = pd.read_parquet(ROOT / "table.parquet")
    split = make_split(df, "cross")
    feats = SP.features(df)
    no_blind = [f for f in feats if not f.startswith("blind_")]
    kev = D.pi_to_kev(D.SPEC_EDGES)
    bands = {"lo": np.flatnonzero(kev[1:] <= 102.5), "hi": np.flatnonzero(kev[:-1] >= 102.5)}
    json.dump({"science": feats, "blind": no_blind, "bands": {k: [int(i) for i in v] for k, v in bands.items()},
               "train_until": float(df.time[split == "valid"].max())}, open(out / "features.json", "w"), indent=1)
    on = df.blind_on.to_numpy()
    live_b = np.where(on, df.live_blind.to_numpy(float), 0.0)
    for band, bins in bands.items():
        df["t_blind"] = df[[f"sb_{i:02d}" for i in bins]].sum(axis=1)
        booster, _ = B.fit_band(df, split, None, no_blind, target="t_blind", expected=live_b, rows=on)
        booster.save_model(str(out / f"blind_{band}.txt"), num_iteration=booster.best_iteration)
        print(f"blind {band}: trees {booster.best_iteration}", flush=True)
    for i in range(D.N_SPEC):
        path = out / f"s_{i:02d}.txt"
        if path.exists():
            continue
        booster, _ = B.fit_band(df, split, None, feats, target=f"s_{i:02d}")
        booster.save_model(str(path), num_iteration=booster.best_iteration)
        print(f"bin {i:2d}: trees {booster.best_iteration}", flush=True)


if __name__ == "__main__":
    main()
