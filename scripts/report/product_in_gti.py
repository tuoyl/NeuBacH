"""The default product of the model inside the good time of the official software.

    python -I scripts/report/product_in_gti.py <hpipeline outputs> <new directory> [--config harness/baseline.json] [--tie level]

For the report's direct comparison with the official background: a user of the official software has the spectrum and
the background hpipeline makes in its good time; a user of this model has the files of ``neubach.products.background``.
Here the second are made for the same seconds: for every observation with outputs of hpipeline (``<dir>/<ObsID>/
<exposure id>/DONE``), ``products`` is called with the GTI file hpipeline wrote (the GTIs of the exposures of an
observation put into one file) and the settings of the scorecard's case "product" (tie on the changes, corrected by
the occultations, no line term), a light curve of 1 s. The predictions are those of the baseline's blank suites
(cross-predictions), with the columns the products read besides, as the scorecard attaches them.

--usable makes the product in its own usable time instead (the default product a user gets), still with a light curve
of 1 s: the report draws it on a real time axis next to the official one, so that the two good times can be compared.

Writes <new directory>/<ObsID>_he_{src,bkg}.pha, _he_lc.fits, _he_check.json, <ObsID>_official_gti.fits and
summary.json. Nothing of the model is fitted here. A whole second [t, t + 1) counts as inside when t lies in an
interval (``in_gti``); the GTIs of hpipeline start and stop on half seconds, so up to a second per interval differs.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from astropy.io import fits

from neubach.data import frames as FR
from neubach.eval import scorecard as SC
from neubach.products import background as PB


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("official", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--config", type=Path, default=Path("harness/baseline.json"))
    ap.add_argument("--tie", default="changes", choices=["off", "changes", "level"], help="changes: the default product; level: the high band of the observation sets the level too")
    ap.add_argument("--usable", action="store_true", help="the product as the user gets it: its own usable time, not the official good time (for the light curves on a real time axis)")
    ap.add_argument("--only", nargs="+", help="these observations only")
    ap.add_argument("--high-band", action="store_true", help="add the light-curve band 102-258 keV (bins 21-38) for a comparison; no error is stated for it. "
                    "Use it with --tie off: the tie follows the counts of 154-258 keV of the observation itself, so a tied background is not independent of them")
    ap.add_argument("--suite", default="blank", help="the suite of the configuration whose predictions are used (blank_raise: the observations after the fit)")
    a = ap.parse_args()
    if a.high_band:                                  # a band for this comparison only: the products of the delivery do not have it
        from neubach.products import lightcurve as LC
        LC.BANDS["102-258"] = (21, 39)
        stated = PB.lightcurve_sys
        def with_band(*args, **kw):
            sys_ = stated(*args, **kw)
            return None if sys_ is None else {k: dict(v) | {"102-258": 0.0} for k, v in sys_.items()}
        PB.lightcurve_sys = with_band
    if a.out.exists() and any(a.out.iterdir()):
        raise SystemExit(f"{a.out} exists and is not empty: give a new directory")
    cfg = json.loads(a.config.read_text(encoding="utf-8"))
    suite = cfg["suites"][a.suite]
    exps = {}
    for d in sorted(a.official.glob("*/*/DONE")):
        if not a.only or d.parent.parent.name in a.only:
            exps.setdefault(d.parent.parent.name, []).append(d.parent)
    keys = FR.read(suite["predictions"], ["time", "obsid"])
    rows = keys.obsid.astype(str).isin(set(exps)).to_numpy()
    del keys
    p = FR.read(suite["predictions"], rows=rows)
    p = p.drop(columns=[c for c in ("veto", "all_on", "wide_lo") if c in p])
    p = FR.attach(p, FR.read(suite["table"], ["time", "obsid", "veto"]), ["time", "obsid"])
    p = FR.attach(p, SC.wide_lo(suite["wide_band"]), ["time"])
    p = FR.attach(p, SC.all_on(suite["reduced"], p.exp_id.unique()), ["time"])
    p["all_on"] = p.all_on.fillna(False).astype(bool)
    p = FR.in_order(p)
    a.out.mkdir(parents=True, exist_ok=True)
    obs = p.obsid.astype(str).to_numpy()
    summary, missing = [], sorted(set(exps) - set(obs))
    for o in sorted(set(obs)):
        start, stop = [], []
        for e in exps[o]:
            g = fits.getdata(sorted(e.glob("*_HE_gti.fits"))[0], "GTI0")
            start += list(np.asarray(g["START"], float)); stop += list(np.asarray(g["STOP"], float))
        k = np.argsort(start)
        gti = a.out / f"{o}_official_gti.fits"
        fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU.from_columns([fits.Column("START", "D", "s", array=np.asarray(start)[k]),
                                                                        fits.Column("STOP", "D", "s", array=np.asarray(stop)[k])], name="GTI0")]).writeto(gti)
        d = p[obs == o].reset_index(drop=True)
        s = PB.products(d, Path(cfg["model_root"]), a.out, None, gti=None if a.usable else gti, log=lambda t: None, time="usable" if a.usable else "good", tie=a.tie,
                        lightcurve=1, line=False, occult=True)
        row = {"obsid": o, "official_good_s": float(np.sum(np.asarray(stop) - np.asarray(start))), "product": bool(len(s))}
        if len(s):
            row |= {"exposure": float(s.exposure.iloc[0]), "flags": str(s["flags"].iloc[0])}
        summary.append(row)
        print(o, row.get("exposure"), row.get("flags", "no product")[:90], flush=True)
    (a.out / "summary.json").write_text(json.dumps({"official": str(a.official), "config": str(a.config), "model_root": cfg["model_root"], "predictions": suite["predictions"],
                                                    "case": {"time": "usable time of the product" if a.usable else "gti file of hpipeline", "tie": a.tie, "occult": True, "line": False, "lightcurve": 1},
                                                    "observations": summary, "without_predictions": missing}, indent=1), encoding="utf-8")
    print(f"{sum(r['product'] for r in summary)} observations with a product, {len(missing)} without predictions -> {a.out}")


if __name__ == "__main__":
    main()
