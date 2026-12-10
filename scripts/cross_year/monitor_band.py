"""How much do the detectors' own channels above the spectra know about the error of the background?

    python -I scripts/cross_year/monitor_band.py <root (D:/NeuBacH/y123)> <forward | holdout> <band-model directory>

The counts of 261-385 keV (high_band.py) are predicted with the same inputs as the spectra (one Poisson
tree model, the split of band_models.py). Where they are off, the background below is off too, if the two
share their cause. Measured on the test observations, with the base predictions of band_models.py:

  the correlation of the residual of each band with that of the monitor, per observation (good time) and,
  inside an observation, per stretch of the usable time (level of the observation taken out);
  what is left of the error of the band when the part it shares with the monitor is removed, the slope
  taken from the other half of the observations.

Written: <directory>/<split>_monitor.parquet with the monitor counts observed and predicted per second.
"""

import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("NEUBACH_CROSS", "3")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import official_bkg as O  # noqa: E402
import run as RUN  # noqa: E402
from official_split import holdout_split  # noqa: E402

from neubach.eval.systematics import intrinsic_dispersion  # noqa: E402
from neubach.models import baseline as B  # noqa: E402
from neubach.models import spectrum as SP  # noqa: E402

warnings.simplefilter("ignore")
log = lambda s="": print(s, flush=True)  # noqa: E731
BANDS = ["27-35", "35-50", "50-73", "73-102", "26-100", "102-154", "154-258"]


def train(root: Path, mode: str, out: Path) -> pd.DataFrame:
    file = out / f"{mode}_monitor.parquet"
    if file.exists():
        return pd.read_parquet(file)
    df = pd.read_parquet(root / "table.parquet")
    hb = pd.read_parquet(root / "high_band.parquet", columns=["time", "exp_id", "hi3a", "hi3b"])
    df["S|hi3"] = df[["time", "exp_id"]].merge(hb, on=["time", "exp_id"], how="left")[["hi3a", "hi3b"]].sum(axis=1).to_numpy()
    split = RUN.make_split(df, "cross") if mode == "forward" else holdout_split(df)
    booster, pred = B.fit_band(df, split, None, SP.features(df), target="S|hi3")
    log(f"monitor band: {booster.best_iteration} trees")
    rows = ((split == "test") & df.mask_wide).to_numpy()
    p = df.loc[rows, ["time", "obsid", "S|hi3"]].copy()
    p["P|hi3"] = pred[rows]
    p.to_parquet(file, index=False)
    return p


def sc(x, e):
    return 100 * intrinsic_dispersion(np.asarray(x), np.asarray(e)).sigma_sys


def shared(r, e, m, em, half):
    """Scatter of r, and of r - slope * m with the slope from the other half."""
    out = np.zeros(len(r))
    for h in (0, 1):
        tr = half != h
        slope = (r[tr] * m[tr]).sum() / ((m[tr] ** 2).sum() - (em[tr] ** 2).sum())
        out[~tr] = slope
    return sc(r, e), sc(r - out * m, np.hypot(e, out * em)), float(np.median(out)), float(np.corrcoef(r, m)[0, 1])


def main():
    root, mode, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    mon = train(root, mode, out)
    p = pd.read_parquet(out / f"{mode}_base.parquet").merge(mon, on=["time", "obsid"], how="inner").sort_values("time")
    p = p[p.veto <= 2500]
    names = BANDS + ["hi3"]
    # per observation, good time
    g = p[p.mask_good].groupby("obsid", sort=False)
    ok = (g.live.sum() >= 300).to_numpy()
    tot = {b: (g[f"S|{b}"].sum().to_numpy()[ok], g[f"P|{b}"].sum().to_numpy()[ok]) for b in names}
    res = {b: ((s - q) / q, np.sqrt(s) / q) for b, (s, q) in tot.items()}
    half = np.arange(ok.sum()) % 2
    log(f"\nper observation ({ok.sum()}, good time): monitor 261-385 keV off by {sc(*res['hi3']):.2f}% (bias {100 * np.mean(res['hi3'][0]):+.2f}%)")
    for b in BANDS:
        a, c, slope, corr = shared(*res[b], *res["hi3"], half)
        log(f"  {b:>8} keV: {a:.2f}% -> {c:.2f}% with the monitor (slope {slope:.2f}, correlation {corr:+.2f})")
    a, c, slope, corr = shared(*res["26-100"], *res["154-258"], half)
    log(f"  for comparison, 26-100 keV with 154-258 keV as the monitor: {a:.2f}% -> {c:.2f}% (slope {slope:.2f}, correlation {corr:+.2f})")
    # inside an observation: stretches, level of the observation (good time) taken out
    for step in (128, 512):
        rows = []
        for _, x in p.groupby("obsid", sort=False):
            gd = x.mask_good.to_numpy()
            if gd.sum() < 500:
                continue
            level = {b: x[f"S|{b}"].to_numpy()[gd].sum() / x[f"P|{b}"].to_numpy()[gd].sum() for b in names}
            run = np.cumsum(np.r_[0, np.diff(x.time.to_numpy()) > 1])
            for r in np.unique(run):
                j = np.flatnonzero(run == r)
                n = len(j) // step
                if n == 0:
                    continue
                j = j[: n * step].reshape(n, step)
                row = {"good": gd[j].mean(1), "veto": x.veto.to_numpy()[j].mean(1)}
                for b in names:
                    s, q = x[f"S|{b}"].to_numpy()[j].sum(1), x[f"P|{b}"].to_numpy()[j].sum(1) * level[b]
                    row[f"r|{b}"], row[f"e|{b}"] = (s - q) / q, np.sqrt(s) / q
                rows.append(pd.DataFrame(row))
        t = pd.concat(rows, ignore_index=True)
        half = np.arange(len(t)) % 2
        for name, sel in (("good", t.good > 0.5), ("added", t.good <= 0.5)):
            x = t[sel]
            h = half[sel.to_numpy()]
            log(f"\ninside an observation, {step} s, {name} time ({len(x)} bins): monitor off by {sc(x['r|hi3'], x['e|hi3']):.2f}%")
            for b in BANDS:
                a, c, slope, corr = shared(x[f"r|{b}"].to_numpy(), x[f"e|{b}"].to_numpy(), x["r|hi3"].to_numpy(), x["e|hi3"].to_numpy(), h)
                log(f"  {b:>8} keV: {a:.2f}% -> {c:.2f}% (slope {slope:.2f}, correlation {corr:+.2f})")


if __name__ == "__main__":
    main()
