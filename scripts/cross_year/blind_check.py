"""Does the blind detector see what the model misses in the science detectors?

    python scripts/cross_year/blind_check.py

The blind detector is predicted like the science detectors, by trees on the count rate,
with none of its own counts among the inputs. If the residual of an observation is a
change of the particle background that no input describes, the two residuals move
together, and the blind detector can be used to correct it; if not, the residual
belongs to the science detectors alone.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
from run import ROOT, make_split  # noqa: E402

from neubach.data import dataset as D  # noqa: E402
from neubach.eval.systematics import intrinsic_dispersion  # noqa: E402
from neubach.models import baseline as B  # noqa: E402
from neubach.models import spectrum as SP  # noqa: E402

log = lambda s="": print(s, flush=True)  # noqa: E731
kev = D.pi_to_kev(D.SPEC_EDGES)
low = np.flatnonzero(kev[1:] <= 102.5)
high = np.flatnonzero(kev[:-1] >= 102.5)

df = pd.read_parquet(ROOT / "table.parquet")
split = make_split(df, "cross")
feats = [f for f in SP.features(df) if not f.startswith("blind_")]
on = df.blind_on.to_numpy()
live, live_b = df.live.to_numpy(float), np.where(on, df.live_blind.to_numpy(float), 0.0)
pred = {}
for band, bins in (("lo", low), ("hi", high)):
    df[f"t_sci_{band}"] = df[[f"s_{i:02d}" for i in bins]].sum(axis=1)
    df[f"t_blind_{band}"] = df[[f"sb_{i:02d}" for i in bins]].sum(axis=1)
    pred[f"sci_{band}"] = B.fit_band(df, split, None, feats, target=f"t_sci_{band}")[1]
    pred[f"blind_{band}"] = B.fit_band(df, split, None, feats, target=f"t_blind_{band}", expected=live_b, rows=on)[1]
    log(f"fitted {band}")

test = (split == "test").to_numpy()
for name, m in (("good time", df.mask_good.to_numpy()), ("wide selection", df.mask_wide.to_numpy())):
    rows = test & m & on
    oid = df.obsid.to_numpy()[rows]
    start = pd.Series(df.time.to_numpy()[rows]).groupby(oid).min()
    expo = pd.Series(live[rows]).groupby(oid).sum()
    keep = expo.index[expo >= 300]
    log(f"\n{name}: {len(keep)} observations of the test period, {expo.loc[keep].sum() / 1000:.0f} ks")
    for band in ("lo", "hi"):
        r, e = {}, {}
        for det in ("sci", "blind"):
            o = pd.Series(df[f"t_{det}_{band}"].to_numpy(float)[rows]).groupby(oid).sum().loc[keep]
            p = pd.Series(pred[f"{det}_{band}"][rows]).groupby(oid).sum().loc[keep]
            r[det], e[det] = ((o - p) / p).to_numpy(), (1 / np.sqrt(p)).to_numpy()
        ds, db = intrinsic_dispersion(r["sci"], e["sci"]), intrinsic_dispersion(r["blind"], e["blind"])
        rho, pv = stats.pearsonr(r["sci"], r["blind"])
        # slope of science on blind allowing for the counting noise of the blind detector
        var_b = max(r["blind"].var() - (e["blind"] ** 2).mean(), 1e-12)
        beta = np.cov(r["sci"], r["blind"])[0, 1] / var_b
        left = {b: intrinsic_dispersion(r["sci"] - b * (r["blind"] - db.bias), np.sqrt(e["sci"] ** 2 + (b * e["blind"]) ** 2)).sigma_sys for b in (1.0, beta)}
        shared = rho * r["sci"].std() * r["blind"].std() / (ds.sigma_sys * max(db.sigma_sys, 1e-9))
        log(f"  {'26-100' if band == 'lo' else '100-250'} keV: science bias {100 * ds.bias:+.2f}% scatter {100 * ds.sigma_sys:.2f}% | blind bias {100 * db.bias:+.2f}% "
            f"scatter {100 * db.sigma_sys:.2f}% (counting noise {100 * np.median(e['blind']):.2f}%) | correlation {rho:+.2f} (p = {pv:.1e}), "
            f"corrected for counting noise {min(shared, 1):+.2f}; slope {beta:.2f} | science scatter after subtracting the blind residual: "
            f"{100 * left[1.0]:.2f}% (slope 1), {100 * left[beta]:.2f}% (fitted slope)")
        if name == "wide selection" and band == "lo":
            np.savez(ROOT / "blind_check.npz", ids=keep.to_numpy(), start=start.loc[keep].to_numpy(), sci=r["sci"], blind=r["blind"], e_sci=e["sci"], e_blind=e["blind"])
