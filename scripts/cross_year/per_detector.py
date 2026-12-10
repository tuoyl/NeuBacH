"""Where does the level error of an observation come from: the aperture or the detector itself?

    python -I scripts/cross_year/per_detector.py extract     counts of every detector per second -> <root>/per_detector.parquet
    python    scripts/cross_year/per_detector.py analyse

HE has 15 detectors with a narrow field of view (1.1 x 5.7 deg), 2 with a wide one
(5.7 x 5.7 deg, detectors 2 and 9) and the blind one (16). Whatever enters through the
collimator (sky, particles along the line of sight) scales with the solid angle, 5.2
times larger in the wide detectors; what is made inside the detector does not.
The narrow and the wide detectors are modelled separately with the inputs of the
spectrum model; then the residuals of the test observations are compared, and the
single detectors are compared with their group.
"""

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from neubach.data import dataset as D

NARROW = [0, 1, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 17]
WIDE = [2, 9]
BLIND = 16
SOLID_ANGLE_RATIO = (5.7 * 5.7) / (1.1 * 5.7)
kev = D.pi_to_kev(D.SPEC_EDGES)
N_LOW = int((kev[1:] <= 102.5).sum())
PI = {"lo": (int(D.SPEC_EDGES[0]), int(D.SPEC_EDGES[N_LOW])), "hi": (int(D.SPEC_EDGES[N_LOW]), int(D.SPEC_EDGES[-1]))}   # [first, last + 1)
REDUCED = Path("D:/NeuBacH/reduced2")
log = lambda s="": print(s, flush=True)  # noqa: E731


def _one(path):
    import h5py
    with h5py.File(path) as f:
        nai = f["counts/nai"]
        out = {"time": f["time"][:]}
        live = f["live"][:].astype(np.float32)
        parts = {b: [] for b in PI}
        for a in range(0, nai.shape[0], 4096):
            cube = nai[a:a + 4096]
            for b, (lo, hi) in PI.items():
                parts[b].append(cube[:, :, lo:hi].sum(axis=2, dtype=np.int32))
    for b in PI:
        c = np.concatenate(parts[b])
        for d in range(18):
            out[f"{b}_{d:02d}"] = c[:, d].astype(np.int32)
    for d in range(18):
        out[f"live_{d:02d}"] = live[:, d]
    return pd.DataFrame(out)


def extract(root, id_lists):
    ids = [i for f in id_lists for i in Path(f).read_text().split()]
    files = [p for i in ids if (REDUCED / i / "DONE").exists() for p in sorted((REDUCED / i).glob("*_he.h5"))]
    with Pool(8) as pool:
        parts = pool.map(_one, files, chunksize=1)
    df = pd.concat(parts, ignore_index=True).sort_values("time", kind="stable").drop_duplicates("time", keep="first").reset_index(drop=True)
    df.to_parquet(root / "per_detector.parquet", index=False)
    log(f"{len(files)} exposures, {len(df)} s -> {root / 'per_detector.parquet'}")


def analyse():
    from scipy import stats

    sys.path.insert(0, str(Path(__file__).parent))
    from run import ROOT, make_split

    from neubach.eval.systematics import intrinsic_dispersion
    from neubach.models import baseline as B
    from neubach.models import spectrum as SP

    np.set_printoptions(linewidth=250, suppress=True, precision=2)
    df = pd.read_parquet(ROOT / "table.parquet")
    det = pd.read_parquet(ROOT / "per_detector.parquet")
    assert (det.time.to_numpy() == df.time.to_numpy()).all()
    split = make_split(df, "cross")
    feats = SP.features(df)
    good = df.mask_good.to_numpy()
    tr, te = good & (split == "train").to_numpy(), good & (split == "test").to_numpy()
    oid = df.obsid.to_numpy()
    expo = pd.Series(df.live.to_numpy(float)[te]).groupby(oid[te]).sum()
    start = pd.Series(df.time.to_numpy()[te]).groupby(oid[te]).min()
    keep = start.loc[expo.index[expo >= 300]].sort_values().index
    per_obs = lambda v: pd.Series(v[te]).groupby(oid[te]).sum().loc[keep].to_numpy()  # noqa: E731
    log(f"{ROOT.name}: {len(keep)} test observations")

    for band in ("lo", "hi"):
        label = "26-100 keV" if band == "lo" else "100-250 keV"
        C = np.stack([det[f"{band}_{d:02d}"].to_numpy(float) for d in range(18)], axis=1)
        L = np.stack([det[f"live_{d:02d}"].to_numpy(float) for d in range(18)], axis=1)
        rate = C[tr].sum(0) / np.nansum(L[tr], axis=0)
        log(f"\n{label}: rate per detector over the training period (counts/s): " + " ".join(f"{d}:{r:.1f}" for d, r in enumerate(rate)))
        r_n, r_w = rate[NARROW].mean(), rate[WIDE].mean()
        res, err, prd = {}, {}, {}
        for name, group in (("narrow", NARROW), ("wide", WIDE)):
            df["t_group"] = C[:, group].sum(1)
            p = B.fit_band(df, split, None, feats, target="t_group", expected=np.nanmean(L[:, group], axis=1))[1]
            o, q = per_obs(C[:, group].sum(1)), per_obs(p)
            res[name], err[name], prd[name] = (o - q) / q, 1 / np.sqrt(q), p
        dn, dw = (intrinsic_dispersion(res[k], err[k]) for k in ("narrow", "wide"))
        rho, pv = stats.pearsonr(res["narrow"], res["wide"])
        # slope of the wide residual on the narrow one, allowing for the counting noise of the narrow group
        var_n = res["narrow"].var() - (err["narrow"] ** 2).mean()
        cov = np.cov(res["narrow"], res["wide"])[0, 1]
        slope = cov / var_n
        boot = []
        rng = np.random.default_rng(0)
        for _ in range(2000):
            i = rng.integers(0, len(keep), len(keep))
            boot.append(np.cov(res["narrow"][i], res["wide"][i])[0, 1] / (res["narrow"][i].var() - (err["narrow"][i] ** 2).mean()))
        lo_, hi_ = np.percentile(boot, [16, 84])
        # expectations: a change inside the detectors gives slope 1; one through the collimator scales with the solid angle
        aperture = SOLID_ANGLE_RATIO * r_n / r_w
        log(f"   narrow group ({len(NARROW)} detectors, {r_n:.2f} counts/s each): bias {100 * dn.bias:+.2f}%, scatter per observation {100 * dn.sigma_sys:.2f}% "
            f"(counting noise {100 * np.median(err['narrow']):.2f}%)")
        log(f"   wide group   ({len(WIDE)} detectors, {r_w:.2f} counts/s each): bias {100 * dw.bias:+.2f}%, scatter per observation {100 * dw.sigma_sys:.2f}% "
            f"(counting noise {100 * np.median(err['wide']):.2f}%)")
        log(f"   correlation of the two residuals {rho:+.2f} (p = {pv:.1e}); corrected for counting noise {cov / np.sqrt(var_n) / max(dw.sigma_sys, 1e-9):+.2f}")
        log(f"   slope wide / narrow: {slope:.2f} (68% interval {lo_:.2f} to {hi_:.2f}); expected 1.00 for a change inside the detectors, "
            f"{aperture:.1f} for one through the collimator")
        diff = res["wide"] - res["narrow"]
        dd = intrinsic_dispersion(diff, np.sqrt(err["wide"] ** 2 + err["narrow"] ** 2))
        log(f"   wide minus narrow: scatter {100 * dd.sigma_sys:.2f}% beyond counting noise")

        # single narrow detectors against their group: share of the group taken from the training period
        share = C[tr][:, NARROW].sum(0) / C[tr][:, NARROW].sum()
        o_d = np.stack([per_obs(C[:, d]) for d in NARROW], axis=1)                    # [obs, det]
        l_d = np.stack([per_obs(np.nan_to_num(L[:, d])) for d in NARROW], axis=1)
        q_d = per_obs(prd["narrow"])[:, None] * share[None, :] * (l_d / l_d.mean(1, keepdims=True))
        r_d = (o_d - q_d) / q_d
        e_d = 1 / np.sqrt(q_d)
        own = r_d - res["narrow"][:, None]
        s_tot = np.array([intrinsic_dispersion(r_d[:, k], e_d[:, k]).sigma_sys for k in range(len(NARROW))])
        s_own = np.array([intrinsic_dispersion(own[:, k], e_d[:, k] * np.sqrt(1 - share[k])).sigma_sys for k in range(len(NARROW))])
        cm = np.corrcoef(r_d.T)
        off = cm[np.triu_indices(len(NARROW), 1)]
        noise = (e_d ** 2).mean(0)
        expect = dn.sigma_sys ** 2 / np.sqrt(np.outer(dn.sigma_sys ** 2 + noise + s_own ** 2, dn.sigma_sys ** 2 + noise + s_own ** 2))
        log(f"   single narrow detectors: scatter of a detector {100 * np.median(s_tot):.2f}% (range {100 * s_tot.min():.2f} to {100 * s_tot.max():.2f}); "
            f"its own part, group removed: {100 * np.median(s_own):.2f}% (range {100 * s_own.min():.2f} to {100 * s_own.max():.2f})")
        log(f"   correlation between two detectors: mean {off.mean():+.2f} (range {off.min():+.2f} to {off.max():+.2f}); "
            f"expected if they share the group's residual and nothing else: {expect[np.triu_indices(len(NARROW), 1)].mean():+.2f}")
        val = np.linalg.eigvalsh(np.cov(r_d.T) - np.diag(noise))[::-1]
        log(f"   components of the detector-by-detector residuals beyond counting noise: first {100 * val[0] / val.sum():.0f}%, second {100 * val[1] / val.sum():.0f}%, "
            f"third {100 * val[2] / val.sum():.0f}% of the variance")
        own_c = np.corrcoef(own.T)
        k = np.argsort(own_c[np.triu_indices(len(NARROW), 1)])[::-1][:5]
        iu = np.triu_indices(len(NARROW), 1)
        log("   pairs whose own parts move together most: " + ", ".join(f"{NARROW[iu[0][j]]}-{NARROW[iu[1][j]]} ({own_c[iu][j]:+.2f})" for j in k))
        np.savez(ROOT / f"per_detector_{band}.npz", ids=keep.to_numpy(), narrow=res["narrow"], wide=res["wide"], e_narrow=err["narrow"], e_wide=err["wide"],
                 r_det=r_d, e_det=e_d, dets=np.array(NARROW))


if __name__ == "__main__":
    if sys.argv[1] == "extract":
        extract(Path(sys.argv[2]), sys.argv[3:])
    else:
        analyse()
