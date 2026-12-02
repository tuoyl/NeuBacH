"""Is the background spectrum good enough to analyse a source with? Spectrum by spectrum.

    python scripts/cross_year/adequacy.py <model directory> [figure.png]

Reads test_predictions.parquet of a model (the split follows NEUBACH_CROSS) and answers,
on the blank-sky observations of the test period:

  A  error budget: are the residuals of single spectra covered by Poisson + systematic error?
  B  structure: how the residuals of the bins move together (principal components)
  C  false features: slope of the residual, and lines of instrumental width fitted to it
  D  light curves: systematic error against the length of the time bin, within observations too
  E  completeness: what the residual of an observation follows that the model was not given
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import erf

sys.path.insert(0, str(Path(__file__).parent))
from run import ROOT, make_split  # noqa: E402

from neubach.data import dataset as D  # noqa: E402
from neubach.eval.systematics import background_systematics, intrinsic_dispersion  # noqa: E402
from neubach.models import spectrum as SP  # noqa: E402

np.set_printoptions(linewidth=250, suppress=True, precision=2)
pd.set_option("display.width", 250)
log = lambda s="": print(s, flush=True)  # noqa: E731
NB = D.N_SPEC
kev = D.pi_to_kev(D.SPEC_EDGES)
mid = 0.5 * (kev[:-1] + kev[1:])
low = kev[1:] <= 102.5
SC, PC, SB = [f"s_{i:02d}" for i in range(NB)], [f"p_{i:02d}" for i in range(NB)], [f"sb_{i:02d}" for i in range(NB)]


def loo_error(obs, prd):
    """Bias and systematic error of every bin for every observation, from the other observations."""
    n = len(obs)
    sy, bi = np.zeros((n, NB)), np.zeros((n, NB))
    for i in range(n):
        keep = np.arange(n) != i
        sy[i], bi[i] = SP.model_error(obs[keep], prd[keep])
    return sy, bi


def section_a(obs, prd, sy, bi):
    log("A  error budget of single spectra (bias and systematic error of a bin taken from the other observations)")
    mu = prd * (1 + bi)
    pull_stat = (obs - prd) / np.sqrt(prd)
    pull = (obs - mu) / np.sqrt(mu + (sy * mu) ** 2)
    for name, p in (("Poisson only, no bias correction", pull_stat), ("Poisson + systematic, bias corrected", pull)):
        log(f"   {name:38s}: rms of pulls {p.std():.2f}; |pull| > 2: {100 * (np.abs(p) > 2).mean():.1f}% (4.6% expected), "
            f"> 3: {100 * (np.abs(p) > 3).mean():.2f}% (0.27%)")
    chi = (pull ** 2).sum(1)
    q = stats.chi2(NB)
    log(f"   chi2 of a spectrum over {NB} bins: median {np.median(chi):.1f} (expected {q.median():.1f}), mean {chi.mean():.1f} ({NB}), "
        f"above the 95% point: {100 * (chi > q.ppf(0.95)).mean():.0f}% of spectra, above the 99% point: {100 * (chi > q.ppf(0.99)).mean():.0f}%")
    # one free normalisation per spectrum, as when the level is left free
    w = 1 / (mu + (sy * mu) ** 2)
    a = (w * mu * obs).sum(1) / (w * mu * mu).sum(1)
    chi_s = (w * (obs - a[:, None] * mu) ** 2).sum(1)
    q1 = stats.chi2(NB - 1)
    log(f"   with a free level per spectrum: median {np.median(chi_s):.1f} (expected {q1.median():.1f}), above the 95% point: "
        f"{100 * (chi_s > q1.ppf(0.95)).mean():.0f}%, above the 99% point: {100 * (chi_s > q1.ppf(0.99)).mean():.0f}%; "
        f"fitted levels: rms {100 * (a - 1).std():.2f}%")
    rms_bin = np.sqrt((pull ** 2).mean(0))
    log(f"   rms of pulls per bin: {rms_bin.min():.2f} to {rms_bin.max():.2f}; bins above 1.2: {[f'{mid[k]:.0f}' for k in np.flatnonzero(rms_bin > 1.2)]}")
    return pull, chi, chi_s


def section_b(obs, prd):
    log("\nB  how the residuals of the bins move together")
    frac = (obs - prd) / prd
    frac = frac - frac.mean(0)
    cov = np.cov(frac.T) - np.diag((1 / prd).mean(0))
    val, vec = np.linalg.eigh(cov)
    val, vec = val[::-1], vec[:, ::-1]
    tot = np.trace(cov)
    log(f"   intrinsic variance summed over bins: {1e4 * tot:.1f} %^2 (rms per bin {100 * np.sqrt(tot / NB):.2f}%)")
    for j in range(4):
        v = vec[:, j] * np.sign(vec[:, j].sum())
        log(f"   component {j + 1}: {100 * val[j] / tot:4.0f}% of it, amplitude {100 * np.sqrt(max(val[j], 0) / NB):.2f}% rms per bin; "
            f"shape over energy (x sqrt(bins)): " + " ".join(f"{x:+.1f}" for x in v[::3] * np.sqrt(NB)))
    sd = np.sqrt(np.clip(np.diag(cov), 1e-12, None))
    cor = cov / np.outer(sd, sd)
    off = lambda d: np.mean([cor[i, i + d] for i in range(NB - d)])  # noqa: E731
    log(f"   intrinsic correlation between bins: neighbours {off(1):.2f}, 3 apart {off(3):.2f}, 10 apart {off(10):.2f}, 25 apart {off(25):.2f}")
    # what is left per bin once the level of the observation is taken out
    level = (obs.sum(1) - prd.sum(1)) / prd.sum(1)
    rest = frac - (level - level.mean())[:, None]
    s_rest = np.array([intrinsic_dispersion(rest[:, k], 1 / np.sqrt(prd[:, k])).sigma_sys for k in range(NB)])
    s_all = np.array([intrinsic_dispersion(frac[:, k], 1 / np.sqrt(prd[:, k])).sigma_sys for k in range(NB)])
    log(f"   systematic error of a bin, median: {100 * np.median(s_all):.2f}%; with the level of the observation (all bins) removed: {100 * np.median(s_rest):.2f}%; "
        f"level itself: {100 * intrinsic_dispersion(level, 1 / np.sqrt(prd.sum(1))).sigma_sys:.2f}%")
    return val / tot, vec, s_all, s_rest


def section_c(obs, prd, bi, expo):
    log("\nC  false features in single spectra")
    mu = prd * (1 + bi)
    # slope: ln(obs/model) = c0 + c1 ln(E/50 keV)
    for name, m in (("26-100 keV", low), ("26-250 keV", np.ones(NB, bool))):
        x = np.log(mid[m] / 50)
        c1, e1 = [], []
        for o, p in zip(obs[:, m], mu[:, m]):
            A = np.stack([np.ones(m.sum()), x], axis=1) * np.sqrt(p)[:, None]
            co, *_ = np.linalg.lstsq(A, (o / p - 1) * np.sqrt(p), rcond=None)
            c1.append(co[1])
            e1.append(np.sqrt(np.linalg.inv(A.T @ A)[1, 1]))
        r = intrinsic_dispersion(np.array(c1), np.array(e1))
        log(f"   slope of the residual over {name}: mean {r.bias:+.4f}, intrinsic scatter {r.sigma_sys:.4f} in power-law index "
            f"(statistical error of one spectrum {np.median(e1):.4f}); largest {np.abs(c1).max():.3f}")
    # lines: Gaussian of instrumental width on a locally rescaled continuum, in a window of +-3 sigma
    rows, amp_all = [], []
    for k in range(1, NB - 1):
        e0 = mid[k]
        s = 0.585 * np.sqrt(e0)
        t = np.diff(0.5 * (1 + erf((kev - e0) / (s * np.sqrt(2)))))
        win = (kev[1:] > e0 - 3 * s) & (kev[:-1] < e0 + 3 * s)
        if win.sum() < 4:
            continue
        amp, err, back = [], [], []
        for o, p in zip(obs[:, win], mu[:, win]):
            A = np.stack([t[win], p], axis=1) / np.sqrt(p)[:, None]
            co, *_ = np.linalg.lstsq(A, (o - p) / np.sqrt(p), rcond=None)
            amp.append(co[0])
            err.append(np.sqrt(np.linalg.inv(A.T @ A)[0, 0]))
            core = (kev[1:][win] > e0 - s) & (kev[:-1][win] < e0 + s)
            back.append(p[core].sum())
        amp, err, back = np.array(amp), np.array(err), np.array(back)
        z = amp / err
        r = intrinsic_dispersion(amp / expo, err / expo)
        rows.append({"keV": e0, "bins": int(win.sum()), "rms of significance": z.std(), ">3 sigma (%)": 100 * (np.abs(z) > 3).mean(),
                     "mean line (counts/s)": r.bias, "intrinsic scatter (counts/s)": r.sigma_sys,
                     "scatter in % of the background within +-1 sigma": 100 * r.sigma_sys / (back / expo).mean(),
                     "statistical error of one spectrum (counts/s)": np.median(err / expo)})
        amp_all.append(z)
    tab = pd.DataFrame(rows)
    z = np.concatenate(amp_all)
    log(f"   lines of instrumental width fitted at {len(tab)} energies in every spectrum, continuum level free in a window of +-3 sigma:")
    log(f"   all energies: rms of significance {z.std():.2f} (1 if only counting noise); above 3 sigma: {100 * (np.abs(z) > 3).mean():.1f}% of the fits (0.27% expected), "
        f"above 5 sigma: {100 * (np.abs(z) > 5).mean():.2f}%")
    log(tab.iloc[::2].round(3).to_string(index=False))
    return tab


def section_d(g):
    log("\nD  light curves: systematic error against the length of the time bin (% of the background)")
    out = {}
    for name, m in (("26-100 keV", low), ("100-250 keV", ~low)):
        o = g[[SC[i] for i in np.flatnonzero(m)]].sum(axis=1).to_numpy(float)
        p = g[[PC[i] for i in np.flatnonzero(m)]].sum(axis=1).to_numpy(float)
        lv = g.live.to_numpy(float)
        # the same with the mean residual of every observation taken out: what varies inside an observation
        gid = g.obsid.to_numpy()
        ratio = pd.Series(o).groupby(gid).sum() / pd.Series(p).groupby(gid).sum()
        p_in = p * ratio.loc[gid].to_numpy()
        line = f"   {name:11s} rate {o.sum() / lv.sum():6.1f} counts/s |"
        res = []
        for T in (16, 64, 256, 1000, 4000):
            a, b = background_systematics(o, p, lv, T), background_systematics(o, p_in, lv, T)
            res.append((T, a.sigma_sys, b.sigma_sys))
            line += f" {T:>4d} s: {100 * a.sigma_sys:.2f} (inside obs. {100 * b.sigma_sys:.2f}) |"
        log(line)
        out[name] = res
    return out


def section_d2(g):
    log("   residual of 26-100 keV against quantities of the orbit, in ten equal parts of the good time (%):")
    o = g[[SC[i] for i in np.flatnonzero(low)]].sum(axis=1)
    p = g[[PC[i] for i in np.flatnonzero(low)]].sum(axis=1)
    for c in ("cor", "t_saa", "tn_saa", "elv", "sun_ang", "lat", "alt", "act_04"):
        q = pd.qcut(g[c], 10, duplicates="drop")
        r = 100 * (o.groupby(q, observed=True).sum() / p.groupby(q, observed=True).sum() - 1)
        log(f"      {c:8s} " + " ".join(f"{x:+.2f}" for x in r) + f"   range {r.max() - r.min():.2f}")
    log("      (a tenth holds about a tenth of the good time; with the systematic error of 1 ks pieces its mean is uncertain by roughly 0.2-0.3%)")


def section_e(g, info, obs, prd, ref_rows, catalog):
    log("\nE  completeness: what the residual of an observation (26-100 keV) follows")
    res = (obs[:, low].sum(1) - prd[:, low].sum(1)) / prd[:, low].sum(1)
    stat = 1 / np.sqrt(prd[:, low].sum(1))
    r0 = intrinsic_dispersion(res, stat)
    log(f"   {len(res)} observations: scatter {100 * res.std():.2f}%, of which counting noise {100 * np.sqrt((stat ** 2).mean()):.2f}%, "
        f"intrinsic {100 * r0.sigma_sys:.2f}%; largest {100 * np.abs(res).max():.2f}%; "
        f"beyond 2 sigma of the budget: {100 * (np.abs(res - r0.bias) > 2 * np.sqrt(r0.sigma_sys ** 2 + stat ** 2)).mean():.0f}% (4.6% expected)")
    ids = info.index.to_numpy()
    per = g.groupby("obsid").agg(act_04=("act_04", "mean"), act_06=("act_06", "mean"), sun_ang=("sun_ang", "mean"), alt=("alt", "mean"),
                                 cor=("cor", "mean"), t_saa=("t_saa", "mean"), elv=("elv", "mean"), day=("time", "mean"), pm=("pm", "mean"),
                                 csi=("self_csi", "mean"), temp_det=("temp_det", "mean"), temp_veto=("temp_veto", "mean"),
                                 hv_det=("hv_det", "mean"), live=("live", "mean"), dye_elv=("dye_elv", "mean"), veto=("veto", "mean")).loc[ids]
    # the blind detector against its own reference (orbit and particle monitors, fitted on the training period)
    gb = g[g.blind_on]
    cb = gb[[SB[i] for i in np.flatnonzero(low)]].sum(axis=1).groupby(gb.obsid).sum()
    eb = pd.Series((ref_rows[gb.index.to_numpy()][:, low].sum(1) * gb.live_blind.to_numpy(float))).groupby(gb.obsid.to_numpy()).sum()
    per["blind residual"] = (cb / eb - 1).reindex(ids).to_numpy()
    per["day"] = per.day / 86400
    log("   correlation of the residual with quantities the model was not given (or only in part):")
    for c in ("blind residual", "act_04", "act_06", "day", "sun_ang", "alt", "cor", "t_saa", "elv", "pm", "csi", "temp_det", "temp_veto", "hv_det", "live", "dye_elv", "veto"):
        ok = np.isfinite(per[c].to_numpy())
        rho, pv = stats.spearmanr(per[c].to_numpy()[ok], res[ok])
        log(f"      {c:15s} rank correlation {rho:+.2f} (chance probability {pv:.3f})")
    X = np.stack([np.ones(len(res))] + [stats.zscore(per[c].to_numpy()) for c in ("blind residual", "act_04", "day")], axis=1)
    co, *_ = np.linalg.lstsq(X, res, rcond=None)
    left = intrinsic_dispersion(res - X @ co, stat).sigma_sys
    log(f"   after a straight-line fit to blind residual, act_04 and day (fitted on these same observations, so optimistic): intrinsic scatter {100 * left:.2f}%")
    # do observations close in time share their residual?
    t = info.start.to_numpy(float) / 86400
    i, j = np.triu_indices(len(res), 1)
    gap, prod = np.abs(t[i] - t[j]), (res[i] - res.mean()) * (res[j] - res.mean()) / res.var()
    log("   correlation of the residuals of two observations against their separation in time: " + ", ".join(
        f"{a:g}-{b:g} d: {prod[(gap >= a) & (gap < b)].mean():+.2f} ({int(((gap >= a) & (gap < b)).sum())} pairs)"
        for a, b in ((0, 0.5), (0.5, 2), (2, 10), (10, 40), (40, 400))))
    if catalog is not None:
        field = catalog.set_index("obsid").target.reindex(ids)
        grp = [res[(field == f).to_numpy()] for f in field.unique() if (field == f).sum() >= 3]
        F, pv = stats.f_oneway(*grp)
        within = np.sqrt(np.mean([x.var(ddof=1) for x in grp]))
        log(f"   by field of the sky ({len(grp)} fields with 3 or more observations): scatter inside a field {100 * within:.2f}%, "
            f"analysis of variance F = {F:.2f}, chance probability {pv:.2f}")
    return res, per


def main():
    name = sys.argv[1]
    pred = pd.read_parquet(ROOT / name / "test_predictions.parquet")
    cols = ["time", "obsid", "cor", "t_saa", "tn_saa", "elv", "sun_ang", "lat", "alt", "act_04", "act_06", "pm", "self_csi", "blind_on", "live_blind",
            "temp_det", "temp_veto", "hv_det", "dye_elv", "veto"] + SB
    df = pd.read_parquet(ROOT / "table.parquet", columns=cols)
    ref = np.load(ROOT / "cross_ref.npy", mmap_mode="r")
    test = (make_split(df, "cross") == "test").to_numpy()
    rows = np.flatnonzero(test)
    tab = df.iloc[rows].reset_index(drop=True)
    assert (tab.time.to_numpy() == pred.time.to_numpy()).all()
    full = pd.concat([pred.reset_index(drop=True), tab.drop(columns=["time", "obsid"])], axis=1)
    good = full.mask_good.to_numpy()
    g = full[good].sort_values("time", kind="stable")
    ref_rows = np.asarray(ref[rows], dtype=float)          # indexed like ``full``
    info, obs, prd = SP.observation_counts(pred)
    g = g[g.obsid.isin(info.index)]
    log(f"{ROOT.name}/{name}: {len(info)} observations, good time {g.live.sum() / 1000:.0f} ks, exposure per observation "
        f"{info.exposure.min():.0f} to {info.exposure.max():.0f} s (median {info.exposure.median():.0f} s)\n")
    sy, bi = loo_error(obs, prd)
    pull, chi, chi_s = section_a(obs, prd, sy, bi)
    share, vec, s_all, s_rest = section_b(obs, prd)
    lines = section_c(obs, prd, bi, info.exposure.to_numpy()[:, None][:, 0])
    lc = section_d(g)
    section_d2(g)
    cat = Path("data/catalog.csv")
    res, per = section_e(g, info, obs, prd, ref_rows, pd.read_csv(cat) if cat.exists() else None)

    if len(sys.argv) > 2:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 3, figsize=(16, 8.5))
        a = ax[0, 0]
        a.hist(pull.ravel(), bins=np.linspace(-5, 5, 61), density=True, color="C0", alpha=0.6, label="pulls of all bins")
        x = np.linspace(-5, 5, 200)
        a.plot(x, stats.norm.pdf(x), "k-", lw=1, label="unit Gaussian")
        a.set_yscale("log"); a.set_ylim(1e-4, 1); a.set_xlabel("(observed - background) / error"); a.set_title("Error budget per bin"); a.legend(fontsize=8)
        a = ax[0, 1]
        a.hist(chi, bins=np.linspace(0, max(chi.max(), 120), 40), color="C0", alpha=0.6, label="as predicted")
        a.hist(chi_s, bins=np.linspace(0, max(chi.max(), 120), 40), color="C1", alpha=0.6, label="level left free")
        xx = np.linspace(0, 120, 300)
        a.plot(xx, len(chi) * stats.chi2(NB).pdf(xx) * (max(chi.max(), 120) / 39), "k-", lw=1, label=f"chi2, {NB} degrees of freedom")
        a.set_xlabel("chi2 of a spectrum"); a.set_ylabel("observations"); a.set_title("Goodness of single spectra"); a.legend(fontsize=8)
        a = ax[0, 2]
        for j in range(3):
            v = vec[:, j] * np.sign(vec[:, j].sum())
            a.plot(mid, v * np.sqrt(NB), "o-", ms=3, label=f"component {j + 1}: {100 * share[j]:.0f}% of the intrinsic variance")
        a.axhline(0, color="k", lw=0.8); a.set_xscale("log"); a.set_xlabel("energy (keV)"); a.set_title("How the residuals of the bins move together"); a.legend(fontsize=8)
        a = ax[1, 0]
        a.plot(mid, 100 * s_all, "o-", ms=3, label="systematic error of a bin")
        a.plot(mid, 100 * s_rest, "o-", ms=3, label="level of the observation removed")
        a.set_xscale("log"); a.set_ylim(0, None); a.set_xlabel("energy (keV)"); a.set_ylabel("% of the background"); a.set_title("Level and shape"); a.legend(fontsize=8)
        a = ax[1, 1]
        a.plot(lines.keV, lines["rms of significance"], "o-", ms=3, color="C3")
        a.axhline(1, color="k", lw=0.8); a.set_xscale("log"); a.set_xlabel("line energy (keV)"); a.set_ylabel("rms of the significance of a fitted line")
        a.set_title("Lines fitted to background-subtracted blank sky")
        a = ax[1, 2]
        for band, r in lc.items():
            T = [x[0] for x in r]
            a.plot(T, [100 * x[1] for x in r], "o-", label=band)
            a.plot(T, [100 * x[2] for x in r], "o--", color=a.lines[-1].get_color(), label=band + ", inside observations")
        a.set_xscale("log"); a.set_ylim(0, None); a.set_xlabel("length of the time bin (s)"); a.set_ylabel("systematic error (%)"); a.set_title("Light curves"); a.legend(fontsize=8)
        for a in (ax[0, 2], ax[1, 0], ax[1, 1]):
            a.set_xticks([30, 50, 70, 100, 150, 250]); a.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter()); a.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
        fig.suptitle(f"{ROOT.name}/{name}: {len(info)} blank-sky observations of the test period")
        fig.tight_layout()
        out = Path(sys.argv[2]); out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=120)
        log(str(out))


if __name__ == "__main__":
    main()
