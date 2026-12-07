"""MAXI J1820+070 (five observations of 2018) through the products of the 0039 root: net spectrum over a fitted cutoff power law, bin by bin."""
import json, sys, numpy as np, pandas as pd
from pathlib import Path
import neubach.eval.scorecard as SC
from neubach.eval import source as SRC
from neubach.products import background as PB, fit as F, response as R
D, P = Path("D:/NeuBacH/src1820"), Path("E:/NeuBacH/src1820_m2allc1")
root = Path("E:/NeuBacH/m2_allc1")
if not (P / "seconds.parquet").is_file():
    pd.read_parquet(D / "table.parquet", columns=["time", "obsid", "veto", "all_on"]).to_parquet(P / "seconds.parquet", index=False)
suite = {"predictions": str(P / "predictions.parquet"), "seconds": str(P / "seconds.parquet"), "wide_band": str(D / "wide_band.parquet"), "epoch": "all"}
pred = SC.source_table(suite, json.load(open(root / "models_live" / "reference.json")), None)
rsp = R.summed_response(Path("D:/NeuBacH/caldb/CALDB2.08/data/hxmt/he"))
out = P / "product"
if not out.is_dir():
    PB.products(pred, root, out, rsp, log=print, time=SC.SOURCE_CASES["product"][0], tie=SC.SOURCE_CASES["product"][1], lightcurve=SC.STEP, line=SC.SOURCE_CASES["product"][2], occult=SC.SOURCE_CASES["product"][3])
kev = PB.KEV; mid = np.sqrt(kev[:-1] * kev[1:])
rows = {}
for f in sorted(out.glob("*_he_bkg.pha")):
    p = PB.read(f)
    e = p["energy"]; em = np.sqrt(e[:-1] * e[1:])
    def source(x):
        return p["exposure"] * ((R.powerlaw(e, x[0], x[1]) * np.exp(-em / x[2])) @ p["response"])
    r = F.fit_source(p["observed"], p["background"], source, (10.0, 1.5, 100.0), p["covariance"])
    m = source(r.x); net = p["observed"] - p["background"]
    res = net / m - 1
    rows[f.name[:11]] = dict(x=r.x, chi2=r.chi2, dof=r.dof, res=res, bs=p["background"] / m, exposure=p["exposure"], stat=np.sqrt(p["observed"]) / m,
                             rate=net[:21].sum() / p["exposure"])
    print(f.name[:11], f"exposure {p['exposure']:.0f} s; net 26-100 keV {net[:21].sum() / p['exposure']:.0f} c/s; norm {r.x[0]:.2f} index {r.x[1]:.3f} cutoff {r.x[2]:.0f} keV; chi2/dof {r.chi2:.0f}/{r.dof}")
    print("   bkg/src at 60-72 keV %.3f; residual 60-72 keV %+.2f%%, sides (45-57, 76-93) %+.2f%%; line - sides %+.2f +- %.2f %%" % (
        rows[f.name[:11]]["bs"][11:16].mean(), 100 * res[11:16].mean(), 100 * res[[6, 7, 8, 9, 10, 16, 17, 18, 19]].mean(),
        100 * (res[11:16].mean() - res[[6, 7, 8, 9, 10, 16, 17, 18, 19]].mean()), 100 * np.sqrt((rows[f.name[:11]]["stat"][11:16] ** 2).sum()) / 5))
    print("   residual per bin (%): " + " ".join(f"{a:.0f}:{100 * b:+.1f}" for a, b in zip(mid[:30], res[:30])))
np.savez(P / "residuals.npz", obsid=list(rows), res=np.array([v["res"] for v in rows.values()]), bs=np.array([v["bs"] for v in rows.values()]), stat=np.array([v["stat"] for v in rows.values()]), mid=mid)
