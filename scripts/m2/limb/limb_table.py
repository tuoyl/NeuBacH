"""The table of a source's counts in the CsI monitors, measured at the Earth's limb (scripts/m2/source_in_csi.py reads it).

    python -I scripts/m2/limb/limb_table.py <dir with the stacks> <set: crab | crab_new | both> <out.json>

The stacks are the files of limb_csi.py (edge_<set>.npz/.parquet: per-second CsI bands, CsI total and NaI bands around every
passage of the target through the limb) and of limb_monitors.py (edge2_<set>.npz/.parquet: the CsI in coincidence with the
shield, the blind detector's NaI bands, pm, veto, large_evt at the same passages), for the sets crab, crab_new and blank.

Per passage and quantity: rate = quadratic(t) + step x (t > 0), 300 s on each side, 30 s around the limb left out; passages
with COR > 6 and more than 600 s from the SAA. The background has a step of its own at a passage (about 1 % of the rate,
alike for the passages of one observation); it shows in the particle monitors that hold no source, so the step of each CsI
band is regressed on the steps of three of them (csia summed, veto, large_evt) over the passages of blank sky, and the same
regression is taken off the Crab's steps. Observations in which the Crab passes the limb slowly and is still behind the
atmosphere 30 s later (they were first taken for off-axis ones; see limb_net.py) are left out (median NaI step at 102-154 keV below
38 / s) are left out. Errors by leaving one observation out. 2026-12-10: docs/decisions.md, docs/experiments/0049-source-out-of-csi.md.
"""
import json
import numpy as np, pandas as pd
from pathlib import Path
import sys
d = Path(sys.argv[1]); HALF, GAP = 300, 30; t = np.arange(-HALF, HALF + 1); use = np.abs(t) >= GAP
pv = np.linalg.pinv(np.column_stack([(t[use] / 100.0) ** k for k in range(3)] + [(t[use] > 0).astype(float)])).T[:, -1]
CSI = [f"csi_b{k}" for k in range(9)] + ["csi_all"]; TPL = ["csia", "veto", "large_evt"]
def load(name):
    z, m = np.load(d / f"edge_{name}.npz"), pd.read_parquet(d / f"edge_{name}.parquet").reset_index(drop=True)
    z2, m2 = np.load(d / f"edge2_{name}.npz"), pd.read_parquet(d / f"edge2_{name}.parquet").reset_index(drop=True)
    assert (m.exp_id.to_numpy() == m2.exp_id.to_numpy()).all() and (m.time.to_numpy() == m2.time.to_numpy()).all()
    flip = m.rise.to_numpy()[:, None, None]
    P, n = np.where(flip, z["profile"].astype(float), z["profile"].astype(float)[:, ::-1, :]), [str(x) for x in z["names"]]
    P2, n2 = np.where(flip, z2["profile"].astype(float), z2["profile"].astype(float)[:, ::-1, :]), [str(x) for x in z2["names"]]
    live = np.where(P[:, :, n.index("live")] > 0, P[:, :, n.index("live")], np.nan)
    for q in CSI + ["nai_102-154"]:
        r = (P[:, :, n.index(q)] / live)[:, use]; m[q] = r @ pv; m["rate_" + q] = np.nanmean(r, axis=1)
    r = (P2[:, :, [n2.index(f"csia_b{k}") for k in range(9)]].sum(axis=2) / live)[:, use]; m["csia"] = r @ pv
    for q in ("veto", "large_evt"):
        m[q] = P2[:, :, n2.index(q)][:, use] @ pv
    m["obs"] = m.exp_id.str[:11]; m["year"] = 2012 + m.time / 31557600.0
    keep = ((m.t_saa > 600) | (m.t_saa < 0)) & (m.tn_saa > 600) & (m.cor > 6) & np.isfinite(m[CSI + TPL]).all(axis=1)
    return m[keep].reset_index(drop=True)
def clip(x, n=4):
    ok = np.isfinite(x)
    for _ in range(2):
        med = np.median(x[ok]); sig = 1.4826 * np.median(np.abs(x[ok] - med)); ok &= np.abs(x - med) <= n * sig
    return ok

which, out = sys.argv[2], sys.argv[3]
bl = load("blank"); cr = pd.concat([load(s).assign(set=s) for s in (("crab", "crab_new") if which == "both" else (which,))], ignore_index=True)
cr = cr[cr.groupby("obs")["nai_102-154"].transform("median") > 38].reset_index(drop=True)
obs = cr.obs.to_numpy(); names = np.unique(obs)
A = np.column_stack([np.ones(len(bl))] + [bl[q].to_numpy() for q in TPL]); Ac = np.column_stack([np.ones(len(cr))] + [cr[q].to_numpy() for q in TPL])
def jack(v, ok):
    loo = np.array([v[ok & (obs != o)].mean() for o in names])
    return float(v[ok].mean()), float(np.sqrt((len(names) - 1) / len(names) * ((loo - loo.mean()) ** 2).sum()))
counts, errors = {}, {}
for q in CSI:
    y = bl[q].to_numpy(); ok = clip(y)
    for _ in range(2):
        co = np.linalg.lstsq(A[ok], y[ok], rcond=None)[0]; ok = clip(y - A @ co)
    v = cr[q].to_numpy() - Ac @ co
    key = "self_csi_s256" if q == "csi_all" else q + "_s256"
    counts[key], errors[key] = [round(x, 3) for x in jack(v, clip(v))]
y = cr["nai_102-154"].to_numpy() - float(bl["nai_102-154"].mean()); u = jack(y, clip(y))
t = {"what": "Step of the Crab at the Earth limb in the CsI of the 17 science detectors, counts per live second, with the step of three particle monitors at the same passage "
             "(CsI in coincidence with the shield, shield counters, large events) regressed out (coefficients from 1300 passages of blank sky); on-axis observations only; errors by leaving one observation out. "
             f"Crab set: {which}; {len(cr)} passages of {len(names)} observations: {', '.join(names)}. unit_102-154: the same passages' step in the NaI at 102-154 keV. Measured 2026-12-10, docs/decisions.md",
     "counts": {k: counts[k] for k in ["self_csi_s256"] + [f"csi_b{i}_s256" for i in range(9)]}, "errors": {k: errors[k] for k in ["self_csi_s256"] + [f"csi_b{i}_s256" for i in range(9)]},
     "unit_102-154": round(u[0], 3), "unit_error": round(u[1], 3)}
open(out, "wb").write((json.dumps(t, indent=1) + "\n").encode()); print(json.dumps(t, indent=1))
