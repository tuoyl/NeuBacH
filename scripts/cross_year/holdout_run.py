"""The count-rate trees with blocks of first-year observations held out (official_split.py).

    NEUBACH_CROSS=3 python scripts/cross_year/holdout_run.py      -> <root>/holdout_live/

Trained on everything else in the three years, so the held-out observations lie inside the
period of the training, as they do for the official model, whose maps and long-term
component were derived from the blank-sky observations of the same period.
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from official_split import holdout_split  # noqa: E402
from run import ROOT  # noqa: E402

from neubach.models import spectrum as SP  # noqa: E402


def main():
    log = lambda s: print(s, flush=True)  # noqa: E731
    out = ROOT / "holdout_live"
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(ROOT / "table.parquet")
    split = holdout_split(df)
    log("holdout: " + ", ".join(f"{s} {df.obsid[split == s].nunique()}" for s in ("train", "valid", "test")))
    pred = SP.predict_test(df, split, SP.features(df), log)
    pred.to_parquet(out / "test_predictions.parquet", index=False)
    SP.write_products(pred, out, "blocks of the first year held out, count-rate trees", log)


if __name__ == "__main__":
    main()
