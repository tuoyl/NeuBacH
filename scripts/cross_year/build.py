"""CsI gain table and per-second table of the observations named in the id lists.

    python -I scripts/cross_year/build.py D:/NeuBacH/y12 D:/NeuBacH/year1_ids.txt D:/NeuBacH/year2_ids.txt [--reduced <directory>] [--peaks-only] [--processes 8]
                                          [--peaks-with <csi_peaks.parquet of another root>]

Unlike the command-line tools this takes the observations from lists, so that a
reduced directory that is still being filled can be used. The reduced directory is
D:/NeuBacH/reduced2 unless another is given (several put together: scripts/cross_year/union.py).

The CsI peaks are measured only for the exposures that csi_peaks.parquet of the output directory does not hold yet
(copy the file of an earlier root there to keep its measurements; --peaks-only stops after them). The table is
written in batches of exposures in order of time, so that its size is not limited by the memory: a second that two
exposures share is kept from the one that starts first, and the activation states are carried from batch to batch,
which gives the states of one pass over the whole timeline.

--peaks-with: the gain of an exposure is its own measurement weighed against the trend through the other exposures of
the detector (csi_gain.gain_table), and a measurement far from the trend is replaced by it. A list that is sparse in
time has no trend to speak of: of 26 observations spread over 2020-2025, six got the gains of 8 to 18 detectors
replaced by values 2 to 10 % off (docs/experiments/sealed-0003-dry-run.md). With this option the peaks of that file
(the exposures of the listed observations left out of it) give the trend together with the listed ones; the gain
table and the table of seconds are still written for the listed exposures only. The high-voltage coefficient is that
of the csi_gain.parquet next to the file, when there is one. A list that is still sparse with that file (exposures
after its end, months apart) is refused (csi_gain.sparse_exposures): its observations go one at a time. This is what the products do for an observation outside
the model root (neubach.products.background.table).
"""

import sys
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from neubach.data import csi_gain as CG
from neubach.data import dataset as D
from neubach.physics.activation import activation_states, log_spaced_taus

REDUCED = Path("D:/NeuBacH/reduced2")
BATCH = 24                     # exposures in memory at a time


def first_second(path: Path) -> int:
    with h5py.File(path) as f:
        return int(f["time"][0])


def measure_peaks(files, peaks_path: Path) -> pd.DataFrame:
    old = pd.read_parquet(peaks_path) if peaks_path.exists() else None
    have = set(old.exp_id) if old is not None else set()
    todo = [p for p in files if p.name.split("_he.h5")[0] not in have]
    print(f"CsI peaks: {len(files) - len(todo)} exposures on file, {len(todo)} to measure", flush=True)
    if not todo:
        return old
    rows = []
    with Pool(12) as pool:
        for i, r in enumerate(pool.imap_unordered(CG._measure_exposure_safe, todo)):
            rows += r
            if (i + 1) % 20 == 0:
                print(f"peaks {i + 1}/{len(todo)}", flush=True)
    peaks = pd.DataFrame(rows) if old is None else pd.concat([old, pd.DataFrame(rows)], ignore_index=True)
    peaks.to_parquet(peaks_path, index=False)
    return peaks


def write_table(files, gain: pd.DataFrame, path: Path, processes: int = 8) -> None:
    files = [p for _, p in sorted((first_second(p), p) for p in files)]
    taus = log_spaced_taus()
    state, last, schema, writer = None, None, None, None
    seconds = wide = good = 0
    obsids, missing = set(), []
    tmp = path.with_suffix(".parquet.part")
    with Pool(processes) as pool:
        for a in range(0, len(files), BATCH):
            batch = files[a:a + BATCH]
            parts = pool.map(D._load, [(p, gain) for p in batch], chunksize=1)
            missing += [str(p) for p, part in zip(batch, parts) if "csi_b0" not in part]
            parts = [p for p in parts if "csi_b0" in p]
            if not parts:
                continue
            df = pd.concat(parts, ignore_index=True)
            del parts
            df = df.sort_values("time", kind="stable").drop_duplicates("time", keep="first")
            if last is not None:
                df = df[df["time"] > last]
            df = df.reset_index(drop=True)
            if len(df) == 0:
                continue
            t, dose = df["time"].to_numpy(float), np.nan_to_num(df["pm"].to_numpy(float))
            if state is None:
                act = activation_states(t, dose, taus, max_dt=2.0)
            else:                                    # the last second of the batch before sets the starting point
                act = activation_states(np.concatenate(([last], t)), np.concatenate(([0.0], dose)), taus, max_dt=2.0, initial=state)[1:]
            state, last = act[-1].copy(), float(t[-1])
            df = pd.concat([df, pd.DataFrame({f"act_{k:02d}": act[:, k] / tau for k, tau in enumerate(taus)})], axis=1)
            table = pa.Table.from_pandas(df, preserve_index=False)
            if writer is None:
                schema = table.schema
                writer = pq.ParquetWriter(tmp, schema)
            writer.write_table(table.select(schema.names).cast(schema))
            seconds, wide, good = seconds + len(df), wide + int(df.mask_wide.sum()), good + int(df.mask_good.sum())
            obsids |= set(df.obsid.unique())
            print(f"table {min(a + BATCH, len(files))}/{len(files)} exposures, {seconds} s", flush=True)
    writer.close()
    tmp.replace(path)
    print(f"exposures without CsI bands: {len(missing)} {missing[:5]}", flush=True)
    print(f"table: {seconds} s, {len(obsids)} ObsIDs, wide {wide} s, good {good} s", flush=True)


def main():
    args = sys.argv[1:]
    reduced = REDUCED
    if "--reduced" in args:
        k = args.index("--reduced")
        reduced = Path(args[k + 1])
        del args[k:k + 2]
    processes = 8
    if "--processes" in args:                       # of the table: an exposure of 24000 s takes about 2 GB while it is read
        k = args.index("--processes")
        processes = int(args[k + 1])
        del args[k:k + 2]
    peaks_with = None
    if "--peaks-with" in args:
        k = args.index("--peaks-with")
        peaks_with = Path(args[k + 1])
        del args[k:k + 2]
    peaks_only = "--peaks-only" in args
    args = [a for a in args if a != "--peaks-only"]
    out = Path(args[0])
    out.mkdir(parents=True, exist_ok=True)
    ids = list(dict.fromkeys(i for f in args[1:] for i in Path(f).read_text().split()))
    files = [p for i in ids if (reduced / i / "DONE").exists() for p in sorted((reduced / i).glob("*_he.h5"))]
    print(f"{len(ids)} observations listed, {len(files)} exposures", flush=True)

    peaks = measure_peaks(files, out / "csi_peaks.parquet")
    if peaks_only:
        return
    listed = {p.name.split("_he.h5")[0] for p in files}
    peaks = peaks[peaks.exp_id.isin(listed)]
    other = None
    if peaks_with is not None:
        other = pd.read_parquet(peaks_with)
        other = other[~other.exp_id.isin(listed)]
    sparse = CG.sparse_exposures(peaks, other)
    if sparse:                  # refused, not warned: the gains of such a list were 6.8 % off (csi_gain.sparse_exposures)
        print(f"sparse list: {len(sparse)} of {len(listed)} exposures have fewer than 3 others within 30 days while the list "
              f"holds exposures further away ({', '.join(sorted(sparse)[:4])}{' ...' if len(sparse) > 4 else ''}). "
              "Process the observations one at a time (scripts/harness/alone.sh).", flush=True)
        raise SystemExit(6)
    if peaks_with is not None:
        print(f"gain trend with {other.exp_id.nunique()} exposures of {peaks_with} besides the {len(listed)} listed", flush=True)
        peaks = pd.concat([peaks, other[peaks.columns]], ignore_index=True)
    gain = CG.gain_table(peaks)
    scale = peaks_with.parent / "csi_gain.parquet" if peaks_with is not None else None
    if scale is not None and scale.exists():            # as neubach.products.background.table: the coefficient of that root
        gain["hv_coefficient"] = float(pd.read_parquet(scale, columns=["hv_coefficient"]).hv_coefficient.iloc[0])
    else:
        gain["hv_coefficient"] = CG.hv_coefficient(peaks)
    attrs = dict(gain.attrs)
    gain = gain[gain.exp_id.isin(listed)].reset_index(drop=True)
    gain.attrs.update(attrs)
    gain.to_parquet(out / "csi_gain.parquet", index=False)
    print(f"gain: exposures {gain.exp_id.nunique()}  jitter {100 * gain.attrs['jitter']:.3f} %  "
          f"hv {100 * gain.hv_coefficient.iloc[0]:.3f} %/V  outliers {int(gain.outlier.sum())}", flush=True)
    write_table(files, gain, out / "table.parquet", processes)


if __name__ == "__main__":
    main()
