"""Light curves of an observation with their background, as a file.

    <ObsID>_he_lc.fits     one extension per band (LC_26_100, ...), a row per bin of consecutive seconds:

        TIME      centre of the bin (s, the time of the event files)      TIMEDEL   length of the bin (s)
        COUNTS    observed counts of the 17 science detectors             BKG       predicted background (counts)
        BKG_SYS   1 sigma of the background beyond counting noise (counts), from blank sky
        EXPOSURE  seconds of exposure of a source in the band: the live time less what the shield takes
                  (``neubach.products.exposure``), relative to the conditions of the calibration
        RATE      (COUNTS - BKG) / EXPOSURE                               ERROR     its 1 sigma, counting noise and BKG_SYS
        GOOD      fraction of the bin inside the official good time

        AFTER     fraction of the bin outside the good time and less than ``exposure.AFTER_SAA`` after the SAA

Only whole bins of consecutive seconds of the time selection are written. BKG_SYS is the scatter of
blank-sky bins of 128 s about their background, measured for the same kind of time and the same
treatment of the background (``neubach.products.tie``): the good time, the time added to it, and of
the added time the first 25 minutes after a passage of the SAA, where the background is twice as
uncertain (the largest deviations of a steady source all fall there, docs/plan.md 8.21). It is quoted
as a fraction (keywords SYSGOOD, SYSADD, SYSAFT) and holds for bins of about that length. Longer bins
do not average it down: most of it is common to neighbouring bins. For an observation corrected by its
Earth occultations (keyword SYSOCC) the values are those measured on blank sky corrected the same way, and
in the usable time (keyword SYSCUT) on the seconds the aperture monitor leaves.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from neubach.data import dataset as D
from neubach.products import tie as T

KEV = D.pi_to_kev(D.SPEC_EDGES)
BANDS = {"26-100": (0, 21), "27-35": (0, 3), "35-50": (3, 8), "50-73": (8, 16), "73-102": (16, 21), "102-154": (21, 30)}   # first bin, last + 1


def curves(time, live, good, observed: np.ndarray, background: np.ndarray, step: int, factor: np.ndarray | None = None,
           sys: dict | None = None, after: np.ndarray | None = None) -> dict[str, dict[str, np.ndarray]]:
    """Light curves of the bands of ``BANDS`` from the seconds given (those of the time selection, in order).
    ``observed``, ``background`` [second, bin]; ``factor`` [second, bin]: share of the live time a source has
    (default 1); ``sys``: {"good": {band: fraction}, "added": {band: fraction}, "after": {band: fraction}} of the
    background beyond counting noise (default: none known, BKG_SYS is zero; without "after" the added time has
    one value); ``after``: seconds outside the good time shortly after the SAA."""
    time, live, good = np.asarray(time, float), np.asarray(live, float), np.asarray(good, float)
    g = T.groups(time, step)
    ok, n = g >= 0, g.max() + 1 if len(g) else 0
    add = lambda v: np.bincount(g[ok], weights=np.asarray(v, float)[ok], minlength=n)  # noqa: E731
    out = {}
    frac_good = add(good) / step if n else np.zeros(0)
    frac_after = add(after) / step if n and after is not None else np.zeros(n)
    for band, (a, b) in BANDS.items():
        counts, bkg = add(observed[:, a:b].sum(1)), add(background[:, a:b].sum(1))
        exposure = add(live * (1.0 if factor is None else factor[:, a:b].mean(1)))
        if sys is None:
            fraction = np.zeros(n)
        else:
            added = np.where(frac_after > 0.5, sys.get("after", sys["added"])[band], sys["added"][band])
            fraction = np.where(frac_good > 0.5, sys["good"][band], added)
        bkg_sys = fraction * bkg
        out[band] = {"TIME": add(time) / step, "TIMEDEL": np.full(n, float(step)), "COUNTS": counts, "BKG": bkg, "BKG_SYS": bkg_sys,
                     "EXPOSURE": exposure, "RATE": (counts - bkg) / exposure, "ERROR": np.sqrt(np.maximum(counts, 1.0) + bkg_sys ** 2) / exposure,
                     "GOOD": frac_good, "AFTER": frac_after}
    return out


def write(path: Path, lc: dict[str, dict[str, np.ndarray]], sys: dict | None = None, **keys) -> Path:
    """One extension per band; ``keys`` go into every header."""
    from astropy.io import fits

    units = {"TIME": "s", "TIMEDEL": "s", "COUNTS": "count", "BKG": "count", "BKG_SYS": "count", "EXPOSURE": "s", "RATE": "count/s", "ERROR": "count/s"}
    hdus = [fits.PrimaryHDU()]
    for band, cols in lc.items():
        a, b = BANDS[band]
        h = fits.BinTableHDU.from_columns([fits.Column(k, "D" if k == "TIME" else "E", units.get(k, ""), array=v) for k, v in cols.items()],
                                          name="LC_" + band.replace("-", "_"))
        h.header.update({"TELESCOP": "HXMT", "INSTRUME": "HE", "HDUCLASS": "OGIP", "HDUCLAS1": "LIGHTCURVE", "HDUCLAS2": "NET", "TIMEUNIT": "s",
                         "TIMESYS": "TT", "E_MIN": float(KEV[a]), "E_MAX": float(KEV[b]), "EUNIT": "keV", "CHANMIN": a, "CHANMAX": b - 1} | keys)
        if sys is not None:
            h.header["SYSGOOD"] = (float(sys["good"][band]), "BKG_SYS / BKG in the official good time")
            h.header["SYSADD"] = (float(sys["added"][band]), "BKG_SYS / BKG in the time added to it")
            if "after" in sys:
                h.header["SYSAFT"] = (float(sys["after"][band]), "the same shortly after the SAA")
        hdus.append(h)
    fits.HDUList(hdus).writeto(path, overwrite=True)
    return Path(path)


def read(path: Path) -> dict[str, dict[str, np.ndarray]]:
    from astropy.io import fits

    with fits.open(path) as f:
        return {h.name[3:].replace("_", "-"): {c: np.asarray(h.data[c], float) for c in h.columns.names} for h in f[1:]}
