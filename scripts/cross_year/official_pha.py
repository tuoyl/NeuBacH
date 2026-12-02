"""Spectra in raw channels of the held-out observations, which hebkgmap needs.

    python -I scripts/cross_year/official_pha.py <table.parquet> <raw directory> <CALDB> <output directory> [processes]
                                                 [mask column] [holdout | all]

The reduced cubes are in PI; the official background model is defined per detector in
raw channels. For every held-out observation the HE event file is taken from the level-1
package again and binned with the same selection as the reduction (neubach.data.reduce:
spike removal, pulse width, event type, anticoincidence, a valid PI), on the raw Channel.
Only the seconds of the per-second table that pass the selection (``mask_good``, or the
column named) are kept: <output>/<exposure>.npz with time [n] and counts [n, detector, channel].
With ``all`` every observation of the table with a package in the raw directory is taken
(a table of source observations, e.g. the predictions of apply_source.py), not the hold-out.
"""

import shutil
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from official_split import holdout_split  # noqa: E402

from neubach.data import prepare as P  # noqa: E402
from neubach.data import reduce as R  # noqa: E402
from neubach.io import archive as A  # noqa: E402


def one(job):
    obsid, seconds, raw, caldb, out = job
    R.CHANNEL_CLASSES = ("nai", "nai_acd", "csi", "csi_acd")      # bin the NaI events on the raw Channel
    done = out / f"{obsid}.done"
    if done.exists():
        return obsid, "skipped"
    archives = sorted(raw.glob(f"HXMT_{obsid}_L1_*.taz"))
    if not archives:
        return obsid, "no archive"
    tmp = out / "tmp" / obsid
    try:
        files = A.extract(archives[-1], tmp, patterns=("*/HE/*_HE-Evt_*",))
        cal = P.load_calibration(caldb, None)
        for evt in files:
            exp_id = evt.parent.parent.name
            want = seconds.get(exp_id)
            if want is None or not len(want):
                continue
            ev, meta = R.open_events(evt)
            t0, t1 = int(meta["TSTART"]), int(meta["TSTOP"]) + 1
            red = R.reduce_events(ev, t0, t1 - t0, chan2pi=cal["chan2pi"])
            del ev
            rows = np.searchsorted(red.time, want)
            if not np.array_equal(red.time[rows], want):
                raise ValueError(f"time axis of {exp_id} does not hold the wanted seconds")
            np.savez_compressed(out / f"{exp_id}.npz", time=want, counts=red.counts["nai"][rows])
            del red
        done.write_text("ok\n")
        return obsid, "done"
    except Exception as exc:  # noqa: BLE001
        return obsid, f"failed {exc!r}"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    table, raw, caldb, out = (Path(a) for a in sys.argv[1:5])
    out.mkdir(parents=True, exist_ok=True)
    mask = sys.argv[6] if len(sys.argv) > 6 else "mask_good"
    df = pd.read_parquet(table, columns=["time", "exp_id", "obsid", mask])
    if len(sys.argv) > 7 and sys.argv[7] == "all":
        have = {a.name[5:16] for a in raw.glob("HXMT_*_L1_*.taz")}
        df = df[df.obsid.isin(have) & df[mask]]
    else:
        df = df[(holdout_split(df) == "test") & df[mask]]
    jobs = []
    for obsid, g in df.groupby("obsid"):
        seconds = {e: np.sort(x.time.to_numpy()) for e, x in g.groupby("exp_id")}
        jobs.append((obsid, seconds, raw, caldb, out))
    print(f"{len(jobs)} observations, {len(df)} seconds of {mask}", flush=True)
    with Pool(int(sys.argv[5]) if len(sys.argv) > 5 else 4) as pool:
        for obsid, status in pool.imap_unordered(one, jobs):
            print(obsid, status, flush=True)


if __name__ == "__main__":
    main()
