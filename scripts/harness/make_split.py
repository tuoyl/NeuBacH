"""Which observations are sealed: decided from the archive's list alone, before any of the new data is on disk.

    python -I scripts/harness/make_split.py            writes harness/split_v1.csv and prints the counts

Needs data/archive_blank.json and data/archive_crab.json (the answers of the archive's public search, see
scripts/cross_year/archive_list.py). The rule uses nothing but the start time of an observation:

  blank sky, not on disk
      sealed_forward       everything from FORWARD on: the last half year of the public data, the lowest orbit.
                           Models are trained on what lies before and predict it; this is the use on a new observation
      sealed_interleaved   before that, every fifth block of BLOCK_DAYS days. Blocks, not single observations: the
                           background of neighbouring days is correlated through the activation
      train                the rest: training and, by cross-prediction, the scorecard of every day
  Crab, after the training of the present models and not on disk (none of them has been looked at)
      sealed               every second one in time
      dev                  the others, and every Crab observation on disk
  on disk                  train (blank) or dev (Crab): they have been used throughout

The sealed observations are reduced into their own directory, enter no training, no calibration and no figure, and
are read only by ``python -m neubach.eval.scorecard --sealed``, which writes every use into harness/sealed_log.jsonl.
Their housekeeping (orbit, particle monitor) may enter the dose history: it is an input, not the quantity predicted.
"""

import json
import re
import sys
from pathlib import Path

import pandas as pd

BLOCK_DAYS = 20
SEALED_BLOCK = 2                       # blocks with number % 5 == this
FORWARD = pd.Timestamp("2025-03-01")
T0 = pd.Timestamp("2017-06-15")        # launch; blocks are counted from here
ON_DISK = {"blank": Path("D:/NeuBacH/reduced2"), "crab": Path("D:/NeuBacH/reduced_crab")}
TRAINED_UNTIL = pd.Timestamp("2020-06-08 23:59:59")
OUT = Path("harness/split_v1.csv")


def catalogue(name: str) -> pd.DataFrame:
    d = pd.DataFrame(json.load(open(Path("data") / f"archive_{name}.json", encoding="utf-8"))["data"]["list"])
    d["start"] = pd.to_datetime(d.start_utc, format="mixed")
    size = lambda s: float(re.match(r"[\d.]+", s)[0]) * (1.0 if "GB" in s else 1e-3) if isinstance(s, str) else float("nan")  # noqa: E731
    d["gb"] = d.l1_filelength.map(size)
    d["public"] = (d.isopen == 1) & d.l1_filename.notna()
    d["on_disk"] = d.obs_id.isin({p.name for p in ON_DISK[name].iterdir()})
    return d.sort_values("start").reset_index(drop=True)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    b = catalogue("blank")
    b = b[b.on_disk | (b.public & (b.start > TRAINED_UNTIL))].copy()
    block = ((b.start - T0).dt.days // BLOCK_DAYS)
    b["role"] = "train"
    b.loc[~b.on_disk & (block % 5 == SEALED_BLOCK), "role"] = "sealed_interleaved"
    b.loc[~b.on_disk & (b.start >= FORWARD), "role"] = "sealed_forward"
    b["kind"] = "blank"

    c = catalogue("crab")
    c = c[(c.obs_mode == "P") & (c.on_disk | (c.public & (c.start > TRAINED_UNTIL)))].copy()
    c["role"] = "dev"
    new = c.index[~c.on_disk]
    c.loc[new[1::2], "role"] = "sealed"
    c["kind"] = "crab"

    out = pd.concat([b, c], ignore_index=True)[["obs_id", "kind", "role", "on_disk", "start_utc", "duration", "gb", "target", "proposal"]]
    out.to_csv(OUT, index=False, lineterminator="\n")
    new = out[~out.on_disk]
    print(f"{OUT}: {len(out)} observations, {len(new)} not on disk ({new.gb.sum():.0f} GB)")
    print(out.groupby(["kind", "on_disk", "role"]).agg(n=("obs_id", "size"), gb=("gb", "sum"), ks=("duration", lambda s: s.sum() / 1e3),
                                                      first=("start_utc", "min"), last=("start_utc", "max")).to_string())
    y = pd.to_datetime(new.start_utc, format="mixed").dt.year
    print(new.assign(year=y).pivot_table(index="year", columns=["kind", "role"], values="obs_id", aggfunc="size", fill_value=0).to_string())


if __name__ == "__main__":
    main()
