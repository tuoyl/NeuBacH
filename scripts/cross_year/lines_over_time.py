"""Background lines, energy scale and the inputs of the trees over the solar cycle, 2017-2025 (docs/plan.md 8.28).

    python -I scripts/cross_year/lines_over_time.py <out directory (D:/NeuBacH/official/lines)>

Reads the reduced data (D:/NeuBacH/reduced2: blank sky 2017-2020; D:/NeuBacH/reduced_crab: Crab 2017-2025) at full
resolution (256 PI channels), the per-second tables and the predictions of the retrained models. Writes:

  spectra_<set>.npz     per observation and detector: counts per PI channel while the Earth hides the field (normal
                        high voltage, the other cuts of the good time) and in view of the sky; live time; high voltage
  lines.parquet         per observation: position, width and rate of the lines near 31, 57, 67 and 191 keV (Gaussians
                        on a quadratic continuum, summed science detectors), and of the 67 keV line in the blind detector
  blind_ratio.parquet   per observation, occulted: rate per detector of the science detectors and of the blind detector
  inputs_range.parquet  per Crab observation: inputs of the trees relative to the training (median; share of the
                        seconds below the 0.5% quantile of the pointed seconds of the training)
  orbit.parquet         per observation: altitude of the orbit (km; median, 5% and 95%)
  blind_miss.parquet    per observation, occulted: observed / predicted - 1 of the science and of the blind detector
"""

import sys
from datetime import datetime, timedelta
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

ROOT = Path("D:/NeuBacH")
SCI = [i for i in range(18) if i != 16]
BLIND = 16
EDGE = 15.0 + np.arange(257) * 370.0 / 256.0          # keV, as neubach.data.dataset.pi_to_kev
MID = 0.5 * (EDGE[:-1] + EDGE[1:])
WINDOWS = {"57+67": (46.0, 92.0, (57.5, 67.0)), "191": (150.0, 245.0, (191.0,)), "31": (26.0, 46.0, (31.0, 39.5))}
BANDS = {"26-50": (26, 50), "50-80": (50, 80), "80-150": (80, 150), "150-250": (150, 250)}
KEY = ["pm_s32", "veto_s32", "large_evt_s32", "self_csi_s256", "self_short_s256", "self_acd_s256", "csi_b2_s256", "csi_b6_s256",
       "blind_30-50_s256", "blind_50-80_s256", "blind_100-150_s256", "alt"]
EPOCH = datetime(2012, 1, 1)
log = lambda s="": print(s, flush=True)  # noqa: E731


def date(t):
    return EPOCH + timedelta(seconds=float(t))


def one(obs_dir: Path):
    out = {"obsid": obs_dir.name, "t0": np.nan}
    acc = {k: np.zeros((18, 256)) for k in ("occ", "sky")}
    live = {k: np.zeros(18) for k in ("occ", "sky")}
    hv = []
    for h5 in sorted(obs_dir.glob("*_he.h5")):
        try:
            hk = pd.read_parquet(str(h5).replace("_he.h5", "_hk.parquet"))
            with h5py.File(h5) as f:
                t, nai = f["time"][:], f["counts/nai"][:]
                on = f["gti/hv"][:].astype(bool) & (f["gti/evt"][:] >= 1)
                lv = f["live"][:].astype(float)
        except Exception as e:  # noqa: BLE001
            log(f"{h5.name}: {e}")
            continue
        if not np.array_equal(hk.time.to_numpy(), t):
            continue
        if np.isnan(out["t0"]):
            out["t0"] = float(t[0])
        v = hk[[f"HE_HV.HE_HV_PHODet.HV_PHODet_{i}" for i in range(18)]].to_numpy(float)
        allon = on[:, SCI].all(1) & np.isfinite(lv[:, SCI]).all(1)
        elv, ang, ts, tn, cor = (hk[f"EHK.{c}"].to_numpy(float) for c in ("ELV", "ANG_DIST", "T_SAA", "TN_SAA", "COR"))
        quiet = allon & (ang <= 0.04) & (ts > 300) & (tn > 300) & (cor > 8)
        with np.errstate(all="ignore"):
            normal = np.nanmean(v[:, SCI], axis=1) < -900          # the low-gain mode runs at about -832 V
        hv.append(v[quiet & normal])
        for k, m in (("occ", quiet & normal & (elv < -3)), ("sky", quiet & normal & (elv > 10))):
            if m.any():
                acc[k] += nai[m].sum(0)
                live[k] += np.nan_to_num(lv[m]).sum(0)
    hv = np.concatenate(hv) if hv else np.zeros((0, 18))
    with np.errstate(all="ignore"):
        out["hv"] = np.nanmedian(hv, axis=0) if len(hv) else np.full(18, np.nan)
    return out | acc | {f"live_{k}": live[k] for k in live}


def extract(reduced: Path, dest: Path):
    dirs = [d for d in sorted(reduced.iterdir()) if d.is_dir() and (d / "DONE").exists()]
    with Pool(6) as pool:
        res = [r for r in pool.imap(one, dirs, chunksize=1) if np.isfinite(r["t0"])]
    np.savez(dest, obsid=np.array([r["obsid"] for r in res]), t0=np.array([r["t0"] for r in res]),
             **{k: np.stack([r[k] for r in res]) for k in ("occ", "sky", "live_occ", "live_sky", "hv")})
    log(f"{reduced}: {len(res)} observations")


def fit(counts, live, window):
    lo, hi, guess = WINDOWS[window]
    m = (MID >= lo) & (MID < hi)
    x, y = MID[m], counts[m]
    if y.sum() < 2000:
        return None
    n = len(guess)

    def model(p):
        u = (x - x.mean()) / 20
        out = p[3 * n] + p[3 * n + 1] * u + p[3 * n + 2] * u ** 2
        for k in range(n):
            a, mu, s = p[3 * k:3 * k + 3]
            out = out + a * np.exp(-0.5 * ((x - mu) / s) ** 2)
        return out

    base = np.median(y) if window == "191" else np.median(y[:3])
    p0, lb, ub = [], [], []
    for g in guess:
        p0 += [max(y.max() - base, 1.0) * 0.5, g, 0.585 * np.sqrt(g) * 1.2]
        lb += [0, g - 8, 1.5]
        ub += [np.inf, g + 8, 25]
    p0 += [base, 0.0, 0.0]
    lb += [-np.inf] * 3
    ub += [np.inf] * 3
    r = least_squares(lambda p: (y - model(p)) / np.sqrt(np.maximum(model(p), 1.0)), p0, bounds=(lb, ub))
    try:
        err = np.sqrt(np.diag(np.linalg.inv(r.jac.T @ r.jac)))
    except np.linalg.LinAlgError:
        return None
    res = {"chi2": float((r.fun ** 2).sum()), "dof": int(len(x) - len(p0))}
    for k in range(n):
        a, mu, s = r.x[3 * k:3 * k + 3]
        res |= {f"mu{k}": float(mu), f"mu{k}_err": float(err[3 * k + 1]), f"sigma{k}": float(s),
                f"rate{k}": float(a * s * np.sqrt(2 * np.pi) / (EDGE[1] - EDGE[0]) / live)}        # counts/s of the summed detectors
    return res


def lines(z, kind):
    rows = []
    for i in range(len(z["obsid"])):
        for sp in (("occ", "sky") if kind == "blank" else ("occ",)):
            live = z[f"live_{sp}"][i][SCI].mean()
            if live < 1000:
                continue
            row = {"obsid": z["obsid"][i], "date": date(z["t0"][i]), "set": kind, "spectrum": sp, "live": live,
                   "hv": float(np.nanmedian(z["hv"][i][SCI])), "hv_blind": float(z["hv"][i][BLIND])}
            for w in WINDOWS:
                f = fit(z[sp][i][SCI].sum(0), live, w)
                if f:
                    row |= {f"{w}:{k}": v for k, v in f.items()}
            if z[f"live_{sp}"][i][BLIND] > 1000:
                f = fit(z[sp][i][BLIND] * 17, z[f"live_{sp}"][i][BLIND] * 17, "57+67")
                if f:
                    row |= {f"blind:{k}": v for k, v in f.items()}
            rows.append(row)
    return pd.DataFrame(rows)


def blind_ratio(z, kind):
    rows = []
    for i in range(len(z["obsid"])):
        ls, lb = z["live_occ"][i][SCI].mean(), z["live_occ"][i][BLIND]
        if ls < 1000 or lb < 1000:
            continue
        row = {"set": kind, "obsid": z["obsid"][i], "date": date(z["t0"][i]), "live": ls}
        for b, (lo, hi) in BANDS.items():
            m = (EDGE[:-1] >= lo) & (EDGE[1:] <= hi)
            s, bl = z["occ"][i][SCI][:, m].sum(), z["occ"][i][BLIND][m].sum()
            row[f"sci {b}"], row[f"blind {b}"] = s / z["live_occ"][i][SCI].sum(), bl / lb
            row[f"ratio {b}"] = row[f"sci {b}"] / row[f"blind {b}"]
            row[f"ratio {b} err"] = row[f"ratio {b}"] * np.sqrt(1 / bl + 1 / s)
        rows.append(row)
    return pd.DataFrame(rows)


def inputs_range():
    tr = pd.read_parquet(ROOT / "y123r" / "table.parquet", columns=["mask_wide"] + KEY)
    tr = tr[tr.mask_wide]
    cr = pd.read_parquet(ROOT / "crab" / "table.parquet", columns=["time", "obsid", "mask_wide"] + KEY)
    cr = cr[cr.mask_wide]
    rows = []
    for c in KEY:
        lo, med = np.nanpercentile(tr[c], 0.5), np.nanmedian(tr[c])
        for o, g in cr.groupby("obsid"):
            rows.append({"feature": c, "obsid": o, "date": date(g.time.min()), "median": float(np.nanmedian(g[c])), "median_rel": float(np.nanmedian(g[c]) / med),
                         "below": float((g[c] < lo).mean())})
    return pd.DataFrame(rows)


def orbit():
    """Altitude of the orbit per observation (median, 5% and 95%), blank sky and Crab."""
    rows = []
    for name, f in (("blank", ROOT / "y123r" / "table.parquet"), ("crab", ROOT / "crab" / "table.parquet")):
        d = pd.read_parquet(f, columns=["time", "obsid", "alt"])
        for o, g in d.groupby("obsid"):
            q = np.nanpercentile(g.alt, [5, 50, 95]) / 1e3
            rows.append({"set": name, "obsid": o, "date": date(g.time.min()), "alt_km": q[1], "alt_lo": q[0], "alt_hi": q[2]})
    return pd.DataFrame(rows).sort_values("date")


def blind_miss():
    from neubach.products import background as PB

    rows = []
    for name, f in (("blank", ROOT / "y123r" / "cross_live" / "test_predictions.parquet"), ("crab", ROOT / "crab_r" / "predictions_full.parquet")):
        cols = ["time", "obsid", "live", "mask_good", "ang_dist", "elv", "cor", "t_saa", "tn_saa", "blind_on", "blind_lo", "blind_lo_pred", "blind_hi", "blind_hi_pred"] + PB.S + PB.P
        d = pd.read_parquet(f, columns=cols + (["all_on"] if name == "crab" else []))
        if "all_on" not in d:
            d["all_on"] = True
        for o, g in d.groupby("obsid"):
            g = g.sort_values("time").reset_index(drop=True)
            h = PB.hidden_normal(g) & g.blind_on.to_numpy()
            if h.sum() < 1500:
                continue
            so, po = g.loc[h, PB.S].to_numpy(float).sum(0), g.loc[h, PB.P].to_numpy(float).sum(0)
            rows.append({"set": name, "obsid": o, "date": date(g.time.iloc[0]), "seconds": int(h.sum()),
                         "sci_lo": so[:21].sum() / po[:21].sum() - 1, "sci_lo_err": np.sqrt(so[:21].sum()) / po[:21].sum(),
                         "sci_hi": so[21:].sum() / po[21:].sum() - 1,
                         "blind_lo": g.blind_lo[h].sum() / g.blind_lo_pred[h].sum() - 1, "blind_lo_err": np.sqrt(g.blind_lo[h].sum()) / g.blind_lo_pred[h].sum(),
                         "blind_hi": g.blind_hi[h].sum() / g.blind_hi_pred[h].sum() - 1})
    return pd.DataFrame(rows)


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for kind, reduced in (("blank", ROOT / "reduced2"), ("crab", ROOT / "reduced_crab")):
        if not (out / f"spectra_{kind}.npz").exists():
            extract(reduced, out / f"spectra_{kind}.npz")
    z = {k: np.load(out / f"spectra_{k}.npz") for k in ("blank", "crab")}
    t = pd.concat([lines(z[k], k) for k in z], ignore_index=True).sort_values("date")
    t.to_parquet(out / "lines.parquet", index=False)
    pd.concat([blind_ratio(z[k], k) for k in z], ignore_index=True).sort_values("date").to_parquet(out / "blind_ratio.parquet", index=False)
    inputs_range().to_parquet(out / "inputs_range.parquet", index=False)
    orbit().to_parquet(out / "orbit.parquet", index=False)
    blind_miss().sort_values("date").to_parquet(out / "blind_miss.parquet", index=False)
    o = t[t.spectrum == "occ"].copy()
    o["half"] = o.date.dt.year + 0.5 * (o.date.dt.month > 6)
    pd.set_option("display.width", 250)
    log(o.groupby("half")[["hv", "57+67:mu1", "191:mu0", "31:mu0", "57+67:rate0", "57+67:rate1", "191:rate0"]].median().round(2).to_string())


if __name__ == "__main__":
    main()
