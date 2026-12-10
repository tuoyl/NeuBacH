"""The seconds of the exposures whose SAA flag missed a passage, with the timers counted again, for predict.py --rows.

    python -I scripts/m2/saa_rows.py <out.parquet> <reduced dir> <table or predictions.parquet> [<reduced dir> <parquet> ...]

An exposure of the parquet (columns time, exp_id, pm, t_saa) is taken when the particle monitor is above
``neubach.data.ehk.PM_SAA`` in ``MISSED_S`` seconds that the file counts as outside the SAA (t_saa > 0); its seconds are
read again with ``neubach.data.dataset.load_exposure``, which repairs them (``ehk.repair_saa``): saa_flag, t_saa,
tn_saa and the good time of the official selection (mask_good). The file holds every second of these exposures;
predict.py --rows puts t_saa and tn_saa in place of the inputs of the cache and these columns in place of those of
the template. Experiment 0042.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from neubach.data import dataset as D
from neubach.data import ehk as E

COLUMNS = ["time", "exp_id", "obsid", "saa_flag", "t_saa", "tn_saa", "mask_good"]


def main():
    out = Path(sys.argv[1])
    if out.exists():
        raise SystemExit(f"{out} exists")
    parts = []
    for reduced, source in zip(sys.argv[2::2], sys.argv[3::2]):
        t = pq.read_table(source, columns=["time", "exp_id", "pm", "t_saa", "mask_good"]).to_pandas().drop_duplicates("time")
        missed = ((t.pm > E.PM_SAA) & (t.t_saa != 0)).groupby(t.exp_id).sum()
        for e in missed.index[missed >= E.MISSED_S]:
            df = D.load_exposure(Path(reduced) / e[:11] / f"{e}_he.h5")
            old = t[t.exp_id == e].set_index("time").reindex(df.time.to_numpy())
            here = old.pm.notna().to_numpy()
            moved = here & ~np.isclose(old.t_saa.to_numpy(float), df.t_saa.to_numpy(float), equal_nan=True)
            print(f"{e}: {int(missed[e])} s above {E.PM_SAA:.0f}/s outside the flag; of {int(here.sum())} s of {source}: t_saa changed in {int(moved.sum())}, "
                  f"unknown in {int((here & df.t_saa.isna().to_numpy()).sum())}; good time {int(old.mask_good[here].sum())} -> {int(df.mask_good.to_numpy()[here].sum())} s", flush=True)
            parts.append(df[COLUMNS])
    if not parts:
        raise SystemExit("no exposure with a missed passage")
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(parts, ignore_index=True).to_parquet(out, index=False)
    print(f"{out}: {sum(len(p) for p in parts)} s of {len(parts)} exposures")


main()
