"""The Crab fitted through the response, from the product files, observation by observation.

    python -I scripts/cross_year/crab_fit.py <source root> <reduced directory> <model root> <CALDB directory of HE> <figure directory>

<source root>/predictions.parquet comes from apply_source.py. The products of every
observation are written to <source root>/products (neubach.products.background) and read
back; each spectrum is fitted with a power law folded through the response
(neubach.products.fit), once with counting noise alone and once with the covariance of
the background.

What this tests. Below 100 keV the Crab is twice the background, so a residual there is
mostly the response; what the background error model can be held to is the *stability*:
the Crab is steady, so the photon index and the residuals of every observation must
scatter by no more than the errors the fit states. With counting noise alone they scatter
far more; with the covariance of the background they should not.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from crab_check import all_on  # noqa: E402

from neubach.data import dataset as D  # noqa: E402
from neubach.products import background as PB  # noqa: E402
from neubach.products import fit as F  # noqa: E402
from neubach.products import response as R  # noqa: E402

log = lambda s="": print(s, flush=True)  # noqa: E731
EPOCH = pd.Timestamp("2012-01-01")
kev = D.pi_to_kev(D.SPEC_EDGES)
mid = 0.5 * (kev[:-1] + kev[1:])
NB = len(mid)
CANONICAL = (8.76, 2.11)      # normalisation and photon index the HE effective area was calibrated with
RANGES = {"26-258 keV": np.arange(NB), "26-100 keV": np.flatnonzero(kev[1:] <= 102.5)}


def pull_scatter(x, e):
    """Weighted mean, and the rms of (x - mean) / e: 1 if the errors describe the scatter."""
    w = 1 / e ** 2
    m = (w * x).sum() / w.sum()
    return m, np.sqrt(((x - m) ** 2 * w).sum() / (len(x) - 1))


def main():
    src_root, reduced, model_root, caldb, out = (Path(a) for a in sys.argv[1:6])
    out.mkdir(parents=True, exist_ok=True)
    pred = pd.read_parquet(src_root / "predictions.parquet")
    if "all_on" not in pred:
        pred = pred.merge(all_on(reduced, pred.exp_id.unique()), on="time", how="left")
        pred["all_on"] = pred.all_on.fillna(False).astype(bool)
    energy, response = R.summed_response(caldb)
    summary = PB.products(pred, model_root, src_root / "products", (energy, response), log=lambda s: None)
    start = pred.groupby("obsid").time.min()
    ref = PB.json.load(open(model_root / "models_live" / "reference.json"))
    log(f"{len(summary)} observations with products in {src_root / 'products'}")

    rows, resid = [], {}
    for s in summary.itertuples():
        p = PB.read(src_root / "products" / f"{s.obsid}_he_bkg.pha")
        source = lambda x: p["exposure"] * (R.powerlaw(p["energy"], x[0], x[1]) @ p["response"])  # noqa: E731
        t0 = start[s.obsid]
        row = {"obsid": s.obsid, "date": str((EPOCH + pd.Timedelta(seconds=t0)).date()), "exposure": p["exposure"],
               "period": "before" if t0 < ref["train_from"] else "trained" if t0 <= ref["train_until"] else
               "tested" if t0 <= ref["train_until"] + PB.TESTED_AFTER_TRAINING else "later", "flags": len(p["flags"])}
        for label, bins in RANGES.items():
            for name, cov in (("counting", None), ("covariance", p["covariance"])):
                f = F.fit_source(p["observed"], p["background"], source, CANONICAL, cov, bins)
                key = f"{label} {name}"
                row |= {f"norm {key}": f.x[0], f"norm_err {key}": f.error[0], f"index {key}": f.x[1], f"index_err {key}": f.error[1], f"chi2 {key}": f.chi2}
                resid[(s.obsid, key)] = (f.residual, f.source, p["background"], f.sigma)
        rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(out / "crab_fit.csv", index=False)
    show = t[["obsid", "date", "exposure", "period", "flags"]].copy()
    for label in RANGES:
        show[f"index {label}"] = t[f"index {label} covariance"].round(3).astype(str) + " +- " + t[f"index_err {label} covariance"].round(3).astype(str)
        show[f"chi2 {label}"] = t[f"chi2 {label} covariance"].round(0)
        show[f"chi2 {label}, counting"] = t[f"chi2 {label} counting"].round(0)
    log(show.to_string(index=False))

    for period, name in (("trained", "years of the training"), ("tested", "year after the training"), ("later", "later years")):
        m = (t.period == period).to_numpy()
        if m.sum() < 2:
            continue
        log(f"\n{name}: {m.sum()} observations, {t.exposure[m].sum() / 1e3:.0f} ks")
        for label, bins in RANGES.items():
            dof = len(bins) - 2
            for kind in ("counting", "covariance"):
                key = f"{label} {kind}"
                g, sg = pull_scatter(t[f"index {key}"][m].to_numpy(), t[f"index_err {key}"][m].to_numpy())
                n, sn = pull_scatter(t[f"norm {key}"][m].to_numpy(), t[f"norm_err {key}"][m].to_numpy())
                c = t[f"chi2 {key}"][m]
                log(f"  {key:>28}: index {g:.3f} (scatter {t[f'index {key}'][m].std():.3f}, stated error {np.median(t[f'index_err {key}'][m]):.3f}, scatter / error {sg:.2f}); "
                    f"norm {n:.2f} (scatter {100 * t[f'norm {key}'][m].std() / n:.1f}%, stated {100 * np.median(t[f'norm_err {key}'][m]) / n:.1f}%, ratio {sn:.2f}); "
                    f"chi2 median {c.median():.0f} / {dof}, above the 95% point {(c > stats.chi2(dof).ppf(0.95)).sum()} of {m.sum()}")

    # residuals of the fit over the whole range with the covariance
    key = "26-258 keV covariance"
    sets = [(name, (t.period == p).to_numpy()) for p, name in (("trained", "years of the training"), ("tested", "year after the training")) if (t.period == p).any()]
    fig, ax = plt.subplots(len(sets), 2, figsize=(13, 3.8 * len(sets)), sharex=True, squeeze=False)
    for row, (name, m) in zip(ax, sets):
        ids = t.obsid[m]
        r = np.array([resid[(i, key)][0] for i in ids])
        s = np.array([resid[(i, key)][1] for i in ids])
        b = np.array([resid[(i, key)][2] for i in ids])
        sig = np.array([resid[(i, key)][3] for i in ids])
        log(f"\n{name}: residual of the power-law fit by band, mean over the observations (% of the source | % of the background), and rms of residual / sigma")
        for lo, hi, label in ((26, 50, "26-50"), (50, 80, "50-80"), (80, 102.5, "80-100"), (102.5, 150, "100-150"), (150, 260, "150-258")):
            k = (mid >= lo) & (mid < hi)
            log(f"  {label:>8} keV: {100 * (r[:, k].sum(1) / s[:, k].sum(1)).mean():+.2f}% | {100 * (r[:, k].sum(1) / b[:, k].sum(1)).mean():+.2f}%; "
                f"scatter between observations {100 * (r[:, k].sum(1) / b[:, k].sum(1)).std():.2f}% of the background; pulls rms {(r[:, k] / sig[:, k]).std():.2f}")
        for a, denom, label in ((row[0], s, "source model"), (row[1], b, "background")):
            a.plot(mid, 100 * (r / denom).T, color="0.5", lw=0.7, alpha=0.7)
            a.plot(mid, 100 * (r / denom).mean(0), color="C3", lw=1.6, label="mean of the observations")
            a.axhline(0, color="k", lw=0.8)
            a.set_ylabel(f"residual / {label} (%)")
            a.set_title(f"{name}: {m.sum()} observations, power law fitted to each", fontsize=9)
            a.legend(fontsize=8, loc="lower left")
        row[0].set_ylim(-8, 8)
        row[1].set_ylim(-6, 6)
    for a in ax[-1]:
        a.set_xscale("log")
        a.set_xticks([30, 40, 50, 70, 100, 150, 200, 250])
        a.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        a.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
        a.set_xlabel("energy (keV)")
    fig.tight_layout()
    fig.savefig(out / "crab_fit.png", dpi=130)
    plt.close(fig)

    # photon index of every observation of the period the model covers, with the two kinds of error
    m = t.period.isin(["trained", "tested"]).to_numpy()
    x = np.arange(m.sum())
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
    for a, label in zip(ax, RANGES):
        for kind, color, dx in (("counting", "C3", -0.12), ("covariance", "C0", 0.12)):
            g, e = t[f"index {label} {kind}"][m].to_numpy(), t[f"index_err {label} {kind}"][m].to_numpy()
            mean, ratio = pull_scatter(g, e)
            a.errorbar(x + dx, g, yerr=e, fmt="o", ms=3.5, lw=1, color=color, capsize=2,
                       label=f"{'counting noise alone' if kind == 'counting' else 'with the covariance of the background'}: scatter / error = {ratio:.1f}")
        a.axhline(CANONICAL[1], color="k", lw=0.8, ls="--", label=f"index of the calibration ({CANONICAL[1]})")
        a.axvline((t.period[m] == "trained").sum() - 0.5, color="0.6", lw=0.8, ls=":")
        a.set_xticks(x, t.date[m], rotation=60, ha="right", fontsize=7)
        a.set_title(f"Crab, power law fitted in {label}", fontsize=10)
        a.legend(fontsize=8, loc="upper right")
    ax[0].set_ylabel("photon index")
    ax[0].text(0.01, 0.03, "left of the dotted line: years of the training; right: the year after", transform=ax[0].transAxes, fontsize=7.5, color="0.3")
    fig.tight_layout()
    fig.savefig(out / "crab_index.png", dpi=130)


if __name__ == "__main__":
    main()
