"""The Crab through the products as a user would run them: every observation, several ways.

    python -I scripts/cross_year/crab_products.py <Crab predictions> <per-second table of crab_exposure.py>
           <Crab wide_band.parquet> <model root> <CALDB>/data/hxmt/he <output directory> [<Crab blind_band.parquet>]

For every Crab observation the files of neubach.products.background are written for

    good            the official good time, background as the trees give it
    usable          the usable time (neubach.products.exposure, less the stretches the aperture monitor
                    flags), the same background
    usable, tied    the usable time, the background following 154-258 keV inside the observation (--tie changes)
    good, occulted; usable, tied, occulted   the same with the prediction corrected by the Earth occultations of the
                    observation (--occult)
    good, line; usable, tied, line   the same with the I-125 line set from the dose history and the blind detector
                    (--line; needs the counts of the blind detector bin by bin, wide_band.py --blind; an experiment)

each with light curves in bins of 128 s, and the spectrum is fitted with a power law using the
covariance of the background (neubach.products.fit). Only the observations inside the period the model
was tested for and with the shield rates at hand take part. The Crab does not change within the days of a
campaign and little over the years: the scatter of the index and of the flux density at 50 keV from
observation to observation, beyond their errors, is what the background and the exposure get wrong.
Without any response: the net spectra of every two observations are divided and compared with a power-law
ratio (28 - 154 keV, 27 degrees of freedom); a background that is right leaves chi2 near 27.
Written: crab_products.json (fits per observation and the scatter), and the files under
<output directory>/products_<case>.
"""

import json
import os
import sys
import warnings
from pathlib import Path

import pandas as pd

from neubach.eval import source as SRC
from neubach.products import aperture as AP
from neubach.products import background as PB
from neubach.products import response as R

warnings.simplefilter("ignore")
log = lambda s="": print(s, flush=True)  # noqa: E731
CASES = SRC.CASES
STEP = 128


def line_text(info) -> str:
    if not info:
        return ""
    state = "none" if info["state"] is None else f"{info['state']:+.3f}"
    seen = "none" if info["contrast"] is None else f"{100 * info['contrast']:+.2f}% +- {100 * info['contrast_error']:.2f}%"
    return f"  line: state {state}, contrast {seen}, amplitude used {100 * info['amplitude']:+.2f}%"


def main():
    pred_file, sec_file, wide_file, root, caldb, out = (Path(a) for a in sys.argv[1:7])
    pred = pd.read_parquet(pred_file)
    sec = pd.read_parquet(sec_file, columns=["time", "obsid", "veto", "all_on"])
    pred = pred.drop(columns=[c for c in ("veto", "all_on", "wide_lo") if c in pred]).merge(sec, on=["time", "obsid"], how="inner")
    pred["all_on"] = pred.all_on.fillna(False).astype(bool)
    w = pd.read_parquet(wide_file, columns=["time"] + [f"w_{i:02d}" for i in range(AP.BINS[1])]).drop_duplicates("time")
    pred = pred.merge(pd.DataFrame({"time": w.time.to_numpy(), "wide_lo": w.iloc[:, 1:].sum(axis=1).to_numpy()}), on="time", how="left")
    if len(sys.argv) > 7:
        pred = pred.merge(pd.read_parquet(sys.argv[7]).drop(columns=["exp_id", "live_blind"]).drop_duplicates("time"), on="time", how="left")
    ref = json.load(open(root / "models_live" / "reference.json"))
    start = pred.groupby("obsid").time.transform("min")
    if os.environ.get("NEUBACH_CRAB_EPOCH") == "after":      # frozen test: only the observations that begin after the training
        pred = pred[start > ref["train_until"]]
    else:
        pred = pred[(start >= ref["train_from"]) & (start <= ref["train_until"] + PB.TESTED_AFTER_TRAINING)]
    pred = pred.sort_values("time").reset_index(drop=True)
    energy, resp = R.summed_response(caldb)
    result = {"cases": {}, "step": STEP}
    for case, spec in CASES.items():
        if spec[2] and "sb_00" not in pred:
            continue
        t, _, res = SRC.run_case(pred, root, (energy, resp), out / ("products_" + case.replace(", ", "_")), spec, STEP)
        rows = res["fits"]
        result["cases"][case] = res
        log(f"\n{case}: {len(t)} observations, {res['exposure'] / 1e3:.0f} ks")
        log(f"  power law, 26-258 keV: index {res['index']:.3f}, scatter beyond its errors {res['index_scatter']:.4f} (median error {res['index_err_median']:.4f}); "
            f"flux density at 50 keV scatter {100 * res['flux50_scatter']:.2f}% (median error {100 * res['flux50_err_median']:.2f}%); "
            f"chi2/dof all {res['chi2_per_dof']:.2f}, worst {res['chi2_worst']:.2f}")
        log(f"  light curve 26-100 keV, {STEP} s, {res['lc_bins']} bins: chi2 per bin about the mean of the observation {res['lc_chi2_per_bin']:.2f} "
            f"(errors as written, with BKG_SYS); scatter beyond counting noise, median of the observations {100 * res['lc_scatter_median']:.2f}%; "
            f"largest deviation {100 * res['lc_worst']:.1f}%, beyond 3%: {res['lc_above_3']} bins; left out by the aperture monitor {res['left_out']} s")
        log(f"  net spectrum at 64-73 keV against the power law, relative to its neighbours (35-50 and 78-102 keV): mean {100 * res['line_residual_mean']:+.2f}%, scatter between the observations {100 * res['line_residual_scatter']:.2f}%")
        log(f"  without a response: ratio of the net spectra of two observations against a power-law ratio, {res['pair_chi2'][2]} pairs, 27 dof: chi2 mean {res['pair_chi2'][0]:.1f}, median {res['pair_chi2'][1]:.1f}")
        for r in rows:
            log(f"    {r['obsid']}: {r['exposure'] / 1e3:5.1f} ks  index {r['index']:.3f} +- {r['index_err']:.3f}  F50 {1e3 * r['flux50']:.3f} +- {1e3 * r['flux50_err']:.3f} e-3  "
                f"chi2 {r['chi2']:.0f}/{r['dof']}  lc {r['lc_bins']} bins, scatter {100 * r['lc_scatter']:.2f}%, chi2/bin {r['lc_chi2'] / max(r['lc_bins'] - 1, 1):.2f}  64-73 keV {100 * r['line_residual']:+.2f}%" + line_text(r["line"])
                + ("" if r["occulted_seconds"] is None else f"  occulted {r['occulted_seconds']} s" + ("" if r["occultation_64_73"] is None else f", line bins {100 * r['occultation_64_73']:+.2f}%")))
    json.dump(result, open(out / "crab_products.json", "w"), indent=1)


if __name__ == "__main__":
    main()
