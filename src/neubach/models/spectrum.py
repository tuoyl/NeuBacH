"""Background spectrum of each test observation: one Poisson model per spectral bin.

Usage::

    python -m neubach.models.spectrum --table D:/NeuBacH/m1_csi/table.parquet --out D:/NeuBacH/m1_csi/spectra

The models are those of ``neubach.models.baseline`` (gradient-boosted trees with a
Poisson objective), fitted to the counts of every bin of ``dataset.SPEC_EDGES``
summed over the 17 non-blind detectors. By default the trees model the count rate
itself (the model the products use, docs/plan.md 8.8); with ``--offset blind`` the
offset is the expected count rate of the blind detector in the same bin
(``neubach.models.slow``) and the trees model the ratio of the science detectors to
it, which was no better on later years (8.7). The observations of the test split are
never seen in training. For each of them the script writes the observed spectrum
of the good time, the predicted background and the residual, as a table and as a
figure, and the bias and systematic error of every bin over the whole test set.

Errors here are per bin and independent, which is good for a figure and not for
testing a source: most of the error is common to many bins. The error model with
the covariance is ``neubach.models.nuisance``; the products carry it.
Observed counts: Poisson. Predicted background: the systematic error of
that bin, i.e. the scatter of the per-observation residuals of the *other* test
observations beyond their Poisson error (Eq. 7-9 of Liao et al. 2020), as a
fraction of the prediction. Their mean residual, the bias, is not folded into the
error: it is listed and drawn on its own, so that a one-sided residual stays
visible. The statistical error of the prediction itself is not included; it is
small because every prediction rests on the whole training set.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from neubach.data import dataset as D
from neubach.eval.systematics import background_systematics, intrinsic_dispersion
from neubach.models import baseline as B
from neubach.models import slow as SL

# Inputs that hold no counts of a celestial source at any energy of the spectrum.
GROUPS = ("orbit", "particle", "self", "csi_spec", "blind")
N_DET = len(D.SCIENCE_DET)
MIN_GOOD_S = 300.0     # shorter good time: no spectrum
MET_EPOCH = pd.Timestamp("2012-01-01")


def features(df: pd.DataFrame, groups=GROUPS) -> list[str]:
    """Columns of the feature groups; the blind detector enters with all its bands."""
    fg = B.feature_groups(df, next(iter(D.BANDS)))
    fg["blind"] = [f"blind_{band}_s{w}" for band in D.BANDS for w in D.SMOOTH]
    return [f for g in groups for f in fg[g]]


def bin_table() -> pd.DataFrame:
    lo, hi = D.SPEC_EDGES[:-1], D.SPEC_EDGES[1:]
    return pd.DataFrame({"bin": np.arange(D.N_SPEC), "pi_lo": lo, "pi_hi": hi - 1,
                         "e_lo": D.pi_to_kev(lo), "e_hi": D.pi_to_kev(hi)})


def predict_test(df: pd.DataFrame, split: pd.Series, feats: list[str], log=print, rounds: int = 2000,
                 blind_rate: np.ndarray | None = None) -> pd.DataFrame:
    """Fit every bin and return the test rows with observed (``s_##``) and predicted
    (``p_##``) counts. With ``blind_rate`` [row, bin], the expected count rate of the
    blind detector (``neubach.models.slow``), the trees model the ratio of the science
    detectors to it instead of their count rate."""
    test = (split == "test").to_numpy()
    out = df.loc[test, ["time", "obsid", "live", "mask_good", "mask_wide"]].copy()
    live = df["live"].to_numpy(float)
    best = []
    for i in range(D.N_SPEC):
        expected = None if blind_rate is None else live * blind_rate[:, i]
        booster, pred = B.fit_band(df, split, None, feats, rounds=rounds, target=f"s_{i:02d}", expected=expected)
        out[f"s_{i:02d}"] = df.loc[test, f"s_{i:02d}"].to_numpy()
        out[f"p_{i:02d}"] = pred[test]
        best.append(int(booster.best_iteration))
        log(f"bin {i:2d}  PI {D.SPEC_EDGES[i]}-{D.SPEC_EDGES[i + 1] - 1}  trees {best[-1]}")
    out.attrs["best_iteration"] = best
    return out


def observation_counts(pred: pd.DataFrame, min_good_s: float = MIN_GOOD_S):
    """Observed and predicted counts [observation, bin] and exposure over the good time."""
    good = pred[pred.mask_good]
    s_cols = [f"s_{i:02d}" for i in range(D.N_SPEC)]
    p_cols = [f"p_{i:02d}" for i in range(D.N_SPEC)]
    g = good.groupby("obsid", sort=False)
    info = pd.DataFrame({"exposure": g.live.sum(), "start": g.time.min(), "stop": g.time.max()})
    info = info[info.exposure >= min_good_s].sort_values("start")
    obs = g[s_cols].sum().loc[info.index].to_numpy(float)
    prd = g[p_cols].sum().loc[info.index].to_numpy(float)
    return info, obs, prd


def model_error(obs: np.ndarray, prd: np.ndarray, leave_out: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Systematic error and bias of the prediction in every bin (or of the columns
    given), as fractions of it, from the per-observation residuals. With
    ``leave_out`` that observation does not take part."""
    keep = np.ones(len(obs), bool)
    if leave_out is not None:
        keep[leave_out] = False
    sys, bias = np.zeros(obs.shape[1]), np.zeros(obs.shape[1])
    for i in range(obs.shape[1]):
        n, b = obs[keep, i], prd[keep, i]
        r = intrinsic_dispersion((n - b) / b, np.sqrt(np.maximum(b, 1.0)) / b)
        sys[i], bias[i] = r.sigma_sys, r.bias
    return sys, bias


def spectrum_table(obs: np.ndarray, prd: np.ndarray, exposure: float, frac_err: np.ndarray,
                   bias: np.ndarray | None = None) -> pd.DataFrame:
    """Observed spectrum, background and residual of one observation, with errors.
    Rates are counts per second and keV, summed over the 17 detectors. ``bias`` is
    the mean fractional residual of the other observations; it is only listed."""
    t = bin_table()
    norm = exposure * (t.e_hi - t.e_lo).to_numpy()
    bkg_err = prd * frac_err
    res_err = np.sqrt(np.maximum(prd, 1.0) + bkg_err ** 2)
    t["exposure"] = exposure
    t["obs_counts"], t["bkg_counts"] = obs, prd
    t["obs_rate"], t["obs_rate_err"] = obs / norm, np.sqrt(obs) / norm
    t["bkg_rate"], t["bkg_rate_err"] = prd / norm, bkg_err / norm
    t["res_rate"], t["res_rate_err"] = (obs - prd) / norm, res_err / norm
    t["res_frac"], t["res_frac_err"] = (obs - prd) / prd, res_err / prd
    t["chi"] = (obs - prd) / res_err
    t["bias_frac"] = 0.0 if bias is None else bias
    return t


def bin_metrics(pred: pd.DataFrame, obs: np.ndarray, prd: np.ndarray, exposures=(1000, 4000)) -> pd.DataFrame:
    """Bias and systematic error of every bin: per observation, and for the good time
    of the test set cut into pieces of equal exposure (the official procedure)."""
    t = bin_table()
    good = pred[pred.mask_good].sort_values("time")
    live = good.live.to_numpy(float)
    rows = []
    for i in range(D.N_SPEC):
        r = intrinsic_dispersion((obs[:, i] - prd[:, i]) / prd[:, i], np.sqrt(np.maximum(prd[:, i], 1.0)) / prd[:, i])
        row = {"rate": obs[:, i].sum() / good.live.sum(), "ratio": prd[:, i].sum() / obs[:, i].sum(),
               "obs_bias": r.bias, "obs_sys": r.sigma_sys, "obs_sys_lo": r.sigma_sys_lo, "obs_sys_hi": r.sigma_sys_hi}
        for texp in exposures:
            if live.sum() / texp >= B.MIN_GROUPS:
                m = background_systematics(good[f"s_{i:02d}"].to_numpy(float), good[f"p_{i:02d}"].to_numpy(float), live, texp)
                row |= {f"bias_{texp}": m.bias, f"sys_{texp}": m.sigma_sys, f"sys_lo_{texp}": m.sigma_sys_lo,
                        f"sys_hi_{texp}": m.sigma_sys_hi}
        rows.append(row)
    return pd.concat([t, pd.DataFrame(rows)], axis=1)


# ---- figures -----------------------------------------------------------------------

def _axes_energy(ax_top, ax_bottom, t):
    """Logarithmic energy axis with the PI channel along the top."""
    ticks = [30, 40, 50, 70, 100, 150, 200, 250]
    ax_bottom.set_xscale("log")
    ax_bottom.set_xlim(t.e_lo.iloc[0] * 0.97, t.e_hi.iloc[-1] * 1.03)
    ax_bottom.set_xticks(ticks, [str(v) for v in ticks])
    ax_bottom.set_xticks([], minor=True)
    ax_bottom.set_xlabel("Energy (keV)")
    top = ax_top.secondary_xaxis("top", functions=(lambda e: (e - 15.0) * 256.0 / 370.0, lambda p: 15.0 + p * 370.0 / 256.0))
    top.set_xscale("linear")
    pis = [10, 20, 30, 40, 60, 80, 100, 130, 160]
    top.set_xticks(pis, [str(v) for v in pis])
    top.set_xticks([], minor=True)
    top.set_xlabel("PI channel")


def plot_observation(t: pd.DataFrame, title: str, path: Path | None = None, pdf=None) -> None:
    """Observed spectrum and background, residual, and residual relative to the background."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    e = np.sqrt(t.e_lo * t.e_hi).to_numpy()
    xerr = [e - t.e_lo.to_numpy(), t.e_hi.to_numpy() - e]
    edges = np.append(t.e_lo.to_numpy(), t.e_hi.iloc[-1])
    step = lambda y: np.append(y, y[-1])  # noqa: E731
    fig, (a0, a1, a2) = plt.subplots(3, 1, figsize=(7.2, 8.4), sharex=True,
                                     gridspec_kw={"height_ratios": [3, 1.5, 1.5], "hspace": 0.06})
    b, be = t.bkg_rate.to_numpy(), t.bkg_rate_err.to_numpy()
    a0.fill_between(edges, step(b - be), step(b + be), step="post", color="C3", alpha=0.3, lw=0)
    a0.step(edges, step(b), where="post", color="C3", lw=1.2, label="Predicted background (band: systematic error)")
    a0.errorbar(e, t.obs_rate, yerr=t.obs_rate_err, xerr=xerr, fmt="o", ms=2.5, lw=0.8, color="k", label="Observed (blank sky)")
    a0.set_yscale("log")
    a0.set_ylabel("Counts s$^{-1}$ keV$^{-1}$ (17 detectors)")
    a0.legend(frameon=False, fontsize=9)
    a0.set_title(title, fontsize=10, pad=28)

    a1.axhline(0, color="0.5", lw=0.8)
    a1.fill_between(edges, step(-be), step(be), step="post", color="C3", alpha=0.3, lw=0)
    a1.step(edges, step(t.bias_frac.to_numpy() * b), where="post", color="C0", lw=1.0, ls="--")
    a1.errorbar(e, t.res_rate, yerr=t.res_rate_err, xerr=xerr, fmt="o", ms=2.5, lw=0.8, color="k")
    a1.set_ylabel("Obs. $-$ bkg.\n(counts s$^{-1}$ keV$^{-1}$)")
    a1.text(0.99, 0.93, "error bars: Poisson and systematic error in quadrature; band: systematic error;\n"
            "dashed: mean residual of the other test observations (bias)",
            transform=a1.transAxes, ha="right", va="top", fontsize=7.5, color="0.3")

    a2.axhline(0, color="0.5", lw=0.8)
    a2.fill_between(edges, step(-100 * be / b), step(100 * be / b), step="post", color="C3", alpha=0.3, lw=0)
    a2.step(edges, step(100 * t.bias_frac.to_numpy()), where="post", color="C0", lw=1.0, ls="--")
    a2.errorbar(e, 100 * t.res_frac, yerr=100 * t.res_frac_err, xerr=xerr, fmt="o", ms=2.5, lw=0.8, color="k")
    lim = max(3.0, float(np.nanmax(np.abs(100 * t.res_frac) + 100 * t.res_frac_err)) * 1.1)
    a2.set_ylim(-lim, lim)
    a2.set_ylabel("(Obs. $-$ bkg.) / bkg. (%)")
    _axes_energy(a0, a2, t)
    for ax in (a0, a1, a2):
        ax.tick_params(direction="in", top=False, right=True)
    if path is not None:
        fig.savefig(path, dpi=130, bbox_inches="tight")
    if pdf is not None:
        pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def plot_summary(metrics: pd.DataFrame, tables: dict[str, pd.DataFrame], title: str, path: Path, pdf=None) -> None:
    """Residuals of all observations together, and bias and systematic error per bin."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    e = np.sqrt(metrics.e_lo * metrics.e_hi).to_numpy()
    fig, (a0, a1) = plt.subplots(2, 1, figsize=(7.2, 6.6), sharex=True, gridspec_kw={"hspace": 0.06})
    for t in tables.values():
        a0.plot(e, 100 * t.res_frac, color="0.4", lw=0.6, alpha=0.6)
    a0.axhline(0, color="k", lw=0.8)
    a0.plot(e, 100 * metrics.obs_bias, color="C3", lw=1.6, label="Bias")
    a0.set_ylabel("(Obs. $-$ bkg.) / bkg. (%)\none line per observation")
    a0.legend(frameon=False, fontsize=9)
    a0.set_title(title, fontsize=10, pad=28)
    a1.errorbar(e, 100 * metrics.obs_sys, yerr=[100 * (metrics.obs_sys - metrics.obs_sys_lo), 100 * (metrics.obs_sys_hi - metrics.obs_sys)],
                fmt="o-", ms=3, lw=1, color="C0", label="Systematic error, per observation")
    if "sys_1000" in metrics:
        a1.plot(e, 100 * metrics.sys_1000, "s--", ms=3, lw=1, color="C1", label="Systematic error, 1 ks pieces")
    a1.plot(e, 100 * np.abs(metrics.obs_bias), ":", color="C3", label="|Bias|")
    a1.set_ylabel("Fraction of the background (%)")
    a1.set_ylim(0, None)
    a1.legend(frameon=False, fontsize=9)
    _axes_energy(a0, a1, metrics)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    if pdf is not None:
        pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def plot_trend(summary: pd.DataFrame, title: str, path: Path, pdf=None) -> None:
    """Residual of every observation in 26-100 keV against its date: a model that
    falls behind a slow rise of the background shows here as a slope."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    day = (pd.to_datetime(summary.date) - pd.to_datetime(summary.date).min()).dt.days.to_numpy(float)
    y, e = 100 * summary.res_26_100.to_numpy(), 100 * summary.res_26_100_stat.to_numpy()
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.axhline(0, color="0.5", lw=0.8)
    ax.errorbar(day, y, yerr=e, fmt="o", ms=3.5, lw=0.9, color="k", label="Observation (error: Poisson)")
    if np.ptp(day) > 0:
        slope, const = np.polyfit(day, y, 1, w=1 / e)
        ax.plot(day, const + slope * day, color="C3", lw=1.2, label=f"Line: {30 * slope:+.2f} % per 30 d, mean {y.mean():+.2f} %")
    ax.set_xlabel(f"Days since {summary.date.min()}")
    ax.set_ylabel("(Obs. $-$ bkg.) / bkg., 26-100 keV (%)")
    ax.set_title(title, fontsize=10)
    ax.margins(y=0.3)                            # room for the legend
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.tick_params(direction="in", top=True, right=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    if pdf is not None:
        pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def write_products(pred: pd.DataFrame, out_dir: Path, label: str, log=print) -> pd.DataFrame:
    """Tables and figures of every test observation; returns the per-bin metrics."""
    from matplotlib.backends.backend_pdf import PdfPages

    out_dir.mkdir(parents=True, exist_ok=True)
    info, obs, prd = observation_counts(pred)
    metrics = bin_metrics(pred, obs, prd)
    metrics.to_csv(out_dir / "bin_metrics.csv", index=False)
    band = (D.pi_to_kev(D.SPEC_EDGES[:-1]) < 100.0)      # the bins below 100 keV
    tables, summary = {}, []
    for k, (obsid, row) in enumerate(info.iterrows()):
        tables[obsid] = spectrum_table(obs[k], prd[k], row.exposure, *model_error(obs, prd, leave_out=k))
        tables[obsid].to_csv(out_dir / f"{obsid}_spectrum.csv", index=False)
        n, b = obs[k, band].sum(), prd[k, band].sum()
        summary.append({"obsid": obsid, "date": str((MET_EPOCH + pd.Timedelta(seconds=row.start)).date()),
                        "exposure": row.exposure, "rate_26_100": n / row.exposure, "res_26_100": (n - b) / b,
                        "res_26_100_stat": np.sqrt(b) / b, "chi2": float((tables[obsid].chi ** 2).sum()), "bins": D.N_SPEC})
    summary = pd.DataFrame(summary)
    summary.to_csv(out_dir / "observations.csv", index=False)
    with PdfPages(out_dir / "spectra.pdf") as pdf:
        plot_summary(metrics, tables, f"{label}: {len(tables)} test observations, good time {info.exposure.sum() / 1e3:.0f} ks",
                     out_dir / "summary.png", pdf)
        plot_trend(summary, f"{label}: residual of each test observation against time", out_dir / "trend.png", pdf)
        for s in summary.itertuples():
            title = (f"{s.obsid}   {s.date}   good time {s.exposure:.0f} s\n"
                     f"26-100 keV: {s.rate_26_100:.1f} counts/s, residual {100 * s.res_26_100:+.2f}% "
                     f"(stat. {100 * s.res_26_100_stat:.2f}%)   $\\chi^2$ = {s.chi2:.0f} / {s.bins} bins")
            plot_observation(tables[s.obsid], title, out_dir / f"{s.obsid}_spectrum.png", pdf)
    log(f"{len(tables)} observations written to {out_dir}")
    return metrics


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", type=Path, required=True, help="per-second table of neubach.models.baseline")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--split", default="forward", choices=["forward", "random"])
    ap.add_argument("--groups", nargs="+", default=list(GROUPS))
    ap.add_argument("--reuse", action="store_true", help="use the predictions already in --out")
    ap.add_argument("--offset", default="live", choices=["live", "blind"],
                    help="live: the trees model the count rate itself (the model of the products); blind: the ratio to the "
                         "expected rate of the blind detector (neubach.models.slow)")
    ap.add_argument("--sigma-days", type=float, default=SL.SIGMA_DAYS, help="width of the time window of the slow level")
    args = ap.parse_args(argv)
    out = args.out / args.split
    out.mkdir(parents=True, exist_ok=True)
    pred_path = out / "test_predictions.parquet"
    log = lambda s: print(s, flush=True)  # noqa: E731
    if args.reuse and pred_path.exists():
        pred = pd.read_parquet(pred_path)
    else:
        df = pd.read_parquet(args.table)
        split = D.split_obsids(df, args.split)
        blind_rate = None
        if args.offset == "blind":
            blind_rate, levels = SL.expected_blind(df, SL.reference(df, split, log=log), sigma_days=args.sigma_days)
            levels.to_csv(out / "slow_levels.csv")
        pred = predict_test(df, split, features(df, args.groups), log, blind_rate=blind_rate)
        pred.to_parquet(pred_path, index=False)
        (out / "run.json").write_text(json.dumps({
            "split": args.split, "groups": args.groups, "offset": args.offset, "sigma_days": args.sigma_days,
            "slow_linear": SL.LINEAR, "best_iteration": pred.attrs["best_iteration"],
            "obsids": {s: sorted(df.loc[split == s, "obsid"].unique().tolist()) for s in ("train", "valid", "test")}}, indent=1))
    metrics = write_products(pred, out, f"{args.split} split", log)
    below = metrics[metrics.e_hi <= 100.5]
    log(f"per-observation systematic error of a bin: median {100 * metrics.obs_sys.median():.2f}% "
        f"(below 100 keV {100 * below.obs_sys.median():.2f}%), |bias| median {100 * metrics.obs_bias.abs().median():.2f}%")


if __name__ == "__main__":
    main()
