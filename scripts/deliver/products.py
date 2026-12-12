"""The default product of the unified model for observations that scripts/m2/recipes/new_observations.sh has predicted.

    python -I scripts/deliver/products.py <work dir of new_observations.sh, or joined dir of alone_join.py> <reduced dir> <out dir>
            [--root E:/NeuBacH/m2_allr1_p08] [--caldb D:/NeuBacH/caldb/CALDB2.08/data/hxmt/he] [--lc 128] [--gti <GTI file>]
            [--time usable|good] [--tie changes|off|level] [--no-occult] [--only <ObsID> ...]

The recipe leaves the per-second predictions of the model (<work dir>/predictions.parquet), the table of seconds and
the counts of the wide-field detectors. This script puts on them what the product reads besides (shield rate, wide-field
counts, all detectors on: the same assembly as the scorecard, neubach.eval.scorecard.blank_table, so that a delivered
product is the product that was judged) and writes the files of neubach.products.background for every observation:
<ObsID>_he_src.pha, _he_bkg.pha (rate, error per channel, covariance and its shapes), _he.rsp, _he_check.json (flags
and what the observation itself says about its background) and _he_lc.fits, and observations.csv.

Defaults are the default product (docs/delivery): usable time, the tie on changes, the occultation monitor. --tie level
is only for a target without flux above 150 keV. --gti restricts the product to good time intervals given by the user
(for a comparison in the official good time: --time good --gti <the file of hegtigen>).
The output directory must not exist: nothing is overwritten.
"""

from __future__ import annotations

import json
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from neubach.eval import scorecard as SC
from neubach.products import background as PB
from neubach.products import response as R


def table_of(work: Path) -> Path:
    """The table of seconds the recipe predicted from: the one with the repairs of the detector boxes when it made one;
    in a directory of scripts/harness/alone_join.py the joined table."""
    for t in (work / "table.parquet", work / "inputs" / "table.parquet"):
        if t.exists():
            return t
    return work / "root" / "table.parquet"


GAIN_REACH_DAYS = 200        # an observation processed alone was compared with a dense batch up to 195 days after the fit


AFTER_FIT_NOTE = {
    "note": "this observation is later than the data the model was fitted to: the stated errors of the background are not validated for spectral fits",
    "measured": "sources injected into 34 blank-sky observations of the half year after the fit, two free parameters: the scatter of the fitted "
                "flux was 1.96 +- 0.18 and that of the shape parameter 2.16 +- 0.18 times the stated error, part of it an offset of the flux "
                "(D:/NeuBacH/runs/0056-xspec-form-forward-reread); the same in XSPEC and in the covariance fit",
    "combining": "much of the excess is an offset shared by the observations of a period: it does not average down when such observations are combined",
}


def reach(out: Path) -> list[str]:
    """Flag the products of observations that start more than GAIN_REACH_DAYS after the end of the fit.

    The CsI gain of an observation processed alone is the trend of the fit's exposures, extrapolated. Its effect on
    the background was measured on one period only: 21 observations up to 195 days after the fit, 0.06 % rms, two of
    them at 195 days (D:/NeuBacH/runs/0055-reference-alone). Beyond that nothing is validated, so the check file says so.
    """
    late = []
    for f in sorted(out.glob("*_he_check.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        days = (d["period"]["start"] - (d["period"]["tested_until"] - PB.TESTED_AFTER_TRAINING)) / 86400.0
        d["gain_reach"] = {"days_after_fit": round(days, 1), "validated_days": GAIN_REACH_DAYS}
        if days > 0:                                         # a field of its own, not a flag (mentor review 15): it holds for every such observation
            d["errors_after_fit"] = AFTER_FIT_NOTE
        if days > GAIN_REACH_DAYS:
            d["flags"].append(f"more than {GAIN_REACH_DAYS} days after the fit: the extrapolated CsI gain is not validated")
            late.append(f.name.split("_he_check")[0])
        f.write_text(json.dumps(d, indent=1), encoding="utf-8")
    return late


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("work", type=Path); ap.add_argument("reduced", type=Path); ap.add_argument("out", type=Path)
    ap.add_argument("--root", type=Path, default=Path("E:/NeuBacH/m2_allr1_p08"), help="model root: the calibrations of the product (models_live, eras)")
    ap.add_argument("--caldb", type=Path, default=Path("D:/NeuBacH/caldb/CALDB2.08/data/hxmt/he"))
    ap.add_argument("--lc", type=int, default=128, help="bin of the light curves in seconds")
    ap.add_argument("--gti", type=Path)
    ap.add_argument("--time", choices=("usable", "good"), default="usable")
    ap.add_argument("--tie", choices=("changes", "off", "level"), default="changes")
    ap.add_argument("--no-occult", action="store_true")
    ap.add_argument("--only", nargs="+", help="these observations only")
    a = ap.parse_args(argv)
    if a.out.exists():
        sys.exit(f"{a.out} exists: nothing is overwritten")
    pred = SC.blank_table({"predictions": str(a.work / "predictions.parquet"), "table": str(table_of(a.work)), "wide_band": str(a.work / "wide_band.parquet"),
                           "reduced": str(a.reduced)})
    if a.only:
        pred = pred[pred.obsid.isin(a.only)].reset_index(drop=True)
    if not len(pred):
        sys.exit("no seconds to make a product from")
    a.out.mkdir(parents=True)
    rsp = R.summed_response(a.caldb) if a.caldb and a.caldb.exists() else None
    order = list(pred.groupby("obsid").time.min().sort_values().index)
    obs = pred.obsid.to_numpy()
    parts = []
    for k in range(0, len(order), SC.CHUNK):
        d = pred[np.isin(obs, order[k:k + SC.CHUNK])].reset_index(drop=True)
        parts.append(PB.products(d, a.root, a.out, rsp, a.gti, log=lambda s: None, time=a.time, tie=a.tie, lightcurve=a.lc, occult=not a.no_occult))
        print(f"{min(k + SC.CHUNK, len(order))} of {len(order)} observations", flush=True)
    pd.concat(parts, ignore_index=True).to_csv(a.out / "observations.csv", index=False)
    late = reach(a.out)
    if late:
        print(f"{len(late)} observation(s) more than {GAIN_REACH_DAYS} days after the fit, flagged: {' '.join(late)}")
    print(f"written {a.out} ({len(order)} observations; time {a.time}, tie {a.tie}, occultation monitor {'off' if a.no_occult else 'on'})")


if __name__ == "__main__":
    main()
