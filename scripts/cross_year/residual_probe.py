"""Can a set of candidate inputs explain what the background model gets wrong inside an observation?

    python -I scripts/cross_year/residual_probe.py <root (D:/NeuBacH/y123)> <output .json> [set ...]

A quick screen before any retraining. For the blank-sky observations the model has not seen (the
held-out blocks and the forward year, <root>/holdout_live and <root>/cross_live), a small Poisson
model with the prediction as offset is fitted to the observed counts of every band on the candidate
inputs and the model's own predictions, on half of the observations, and applied to the other half. The score is the one the
Crab probe uses (crab_probe.py): the level of each observation is taken from its official good time,
and the scatter beyond counting noise of the residual in bins of 128 s is given for the good time
and for the time added to it. A set that does not lower the score here will not do so in the model.

Candidate sets:
  memory    what the detectors went through in the last minutes to hours: exponentially weighted means
            of the shield rate, the particle monitor and the CsI rate, looking backwards only
            (2, 5, 12, 36 and 90 minutes; 36 minutes is the mean life of I-128 from neutron capture)
  geometry  attitude in the local frame and to the field line (geometry.py)
  position  latitude, longitude, altitude, direction of the orbit, time since and to the SAA
  tagged    veto-tagged NaI counts by band
  hi        NaI counts of the science detectors above 150 keV, means over 32 s to 1024 s (not free of a hard source)
  blindlong the blind detector in its five bands, means over 1024 s and 2048 s
"""

import json
import sys
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from neubach.eval.systematics import intrinsic_dispersion

warnings.simplefilter("ignore")
log = lambda s="": print(s, flush=True)  # noqa: E731
BANDS = {"27-35": (0, 3), "35-50": (3, 8), "50-73": (8, 16), "73-102": (16, 21), "26-100": (0, 21), "102-258": (21, 39)}
TAUS = (120, 300, 720, 2160, 5400)
V_MAX = 2500.0
ACD = ["acd_26-30", "acd_30-50", "acd_50-80", "acd_80-100", "acd_100-150"]
PARAMS = dict(objective="poisson", learning_rate=0.05, num_leaves=15, min_data_in_leaf=2000, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
              verbose=-1, num_threads=12)


def memory(tab: pd.DataFrame) -> list[str]:
    """Backward-looking means of the particle rates inside every exposure; the start of an exposure knows no past."""
    names = []
    for src in ("veto", "pm", "self_csi"):
        x = tab[src].astype(float)
        x = x.where(np.isfinite(x)).groupby(tab.exp_id).ffill().fillna(0.0)
        for tau in TAUS:
            name = f"mem_{src}_{tau}"
            tab[name] = x.groupby(tab.exp_id).transform(lambda v: v.ewm(alpha=1.0 / tau, adjust=True).mean())
            names.append(name)
    tab["mem_age"] = tab.groupby("exp_id").cumcount().clip(upper=3 * TAUS[-1]).astype(float)      # how much past the means have seen
    return names + ["mem_age"]


def load(root: Path, sets):
    BL = ["blind_26-30", "blind_30-50", "blind_50-80", "blind_80-100", "blind_100-150"]
    cols = ["time", "obsid", "exp_id", "veto", "pm", "self_csi", "live", "live_blind", "lat", "lon", "alt", "ascending", "t_saa", "tn_saa", "cor", "self_hi"] + ACD + BL
    tab = pd.read_parquet(root / "table.parquet", columns=cols).sort_values(["exp_id", "time"]).reset_index(drop=True)
    feats = {"shield": ["veto", "pm", "cor"]}
    if "memory" in sets:
        feats["memory"] = memory(tab)
    if "position" in sets:
        feats["position"] = ["lat", "lon", "alt", "ascending", "t_saa", "tn_saa", "cor"]
    if "tagged" in sets:
        feats["tagged"] = []
        for c in ACD:
            rate = tab[c] / tab.live.clip(lower=0.5)
            for w in (32, 256):
                tab[f"{c}_s{w}"] = rate.groupby(tab.exp_id).transform(lambda x: x.rolling(w, center=True, min_periods=w // 4).mean())
                feats["tagged"].append(f"{c}_s{w}")
    roll = lambda x, w: x.groupby(tab.exp_id).transform(lambda v: v.rolling(w, center=True, min_periods=w // 4).mean())  # noqa: E731
    if "hi" in sets:
        rate = tab.self_hi / tab.live.clip(lower=0.5)
        feats["hi"] = []
        for w in (32, 128, 512, 1024):
            tab[f"hi_s{w}"] = roll(rate, w)
            feats["hi"].append(f"hi_s{w}")
        feats["hi"] += ["veto", "cor"]
    if "blindlong" in sets:
        feats["blindlong"] = ["veto", "cor"]
        for c in BL:
            rate = tab[c] / tab.live_blind.clip(lower=0.5)
            for w in (1024, 2048):
                tab[f"{c}_s{w}"] = roll(rate, w)
                feats["blindlong"].append(f"{c}_s{w}")
    if "geometry" in sets:
        geo = pd.read_parquet(root / "geometry.parquet")
        feats["geometry"] = [c for c in geo.columns if c not in ("time", "obsid", "exp_id")]
        tab = tab.merge(geo[["time"] + feats["geometry"]].drop_duplicates("time"), on="time", how="left")
    parts = []
    for name in ("holdout_live", "cross_live"):
        p = pd.read_parquet(root / name / "test_predictions.parquet")
        p = p[p.mask_wide]
        for band, (a, b) in BANDS.items():
            p[f"S|{band}"] = p[[f"s_{i:02d}" for i in range(a, b)]].sum(1)
            p[f"P|{band}"] = p[[f"p_{i:02d}" for i in range(a, b)]].sum(1)
        parts.append(p[["time", "obsid", "mask_good"] + [f"{k}|{b}" for k in "SP" for b in BANDS]])
    keep = ["time", "obsid"] + sorted({f for v in feats.values() for f in v} | {"veto"})
    p = pd.concat(parts).drop_duplicates(["time", "obsid"]).merge(tab[keep], on=["time", "obsid"], how="left")
    p = p[p.veto <= V_MAX].sort_values("time").reset_index(drop=True)
    return p, feats


def score(p: pd.DataFrame, prefix: str, step: int = 128) -> dict:
    rows = []
    for _, g in p.groupby("obsid", sort=False):
        gd = g.mask_good.to_numpy()
        if gd.sum() < 500:
            continue
        run = np.cumsum(np.r_[0, np.diff(g.time.to_numpy()) > 1])
        for r in np.unique(run):
            j = np.flatnonzero(run == r)
            n = len(j) // step
            if n == 0:
                continue
            j = j[: n * step].reshape(n, step)
            row = {"good": gd[j].mean(1), "veto": g.veto.to_numpy()[j].mean(1)}
            for band in BANDS:
                q0 = g[f"{prefix}|{band}"].to_numpy()
                level = g[f"S|{band}"].to_numpy()[gd].sum() / q0[gd].sum()
                s, q = g[f"S|{band}"].to_numpy()[j].sum(1), q0[j].sum(1) * level
                row[f"r|{band}"], row[f"e|{band}"] = (s - q) / q, np.sqrt(s) / q
            rows.append(pd.DataFrame(row))
    t = pd.concat(rows, ignore_index=True)
    out = {}
    for name, sel in (("good", t.good > 0.5), ("added", t.good <= 0.5), ("added, v > 1250", (t.good <= 0.5) & (t.veto > 1250))):
        x = t[sel]
        out[name] = {b: float(100 * intrinsic_dispersion(x[f"r|{b}"].to_numpy(), x[f"e|{b}"].to_numpy()).sigma_sys) for b in BANDS}
    return out


def corrected(p: pd.DataFrame, feats: list[str], rounds: int = 150):
    # the model's own predictions are always given: an input that measures a level (counts of some channel)
    # says nothing unless it can be compared with what was predicted
    feats = list(feats) + [f"P|{b}" for b in BANDS]
    obs = pd.factorize(p.obsid)[0]
    ok = p[feats].notna().all(axis=1).to_numpy()
    for band in BANDS:
        out = p[f"P|{band}"].to_numpy(float).copy()
        for h in (0, 1):
            tr, te = ok & (obs % 2 != h), ok & (obs % 2 == h)
            d = lgb.Dataset(p.loc[tr, feats], p.loc[tr, f"S|{band}"], init_score=np.log(p.loc[tr, f"P|{band}"].clip(lower=1e-3)))
            m = lgb.train(PARAMS, d, rounds)
            out[te] = np.exp(m.predict(p.loc[te, feats], raw_score=True)) * p.loc[te, f"P|{band}"]
        p[f"C|{band}"] = out


def main():
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    sets = sys.argv[3:] or ["memory", "geometry", "position", "tagged"]
    p, feats = load(root, sets)
    log(f"{len(p)} seconds of {p.obsid.nunique()} observations")
    show = lambda name, s: log(f"{name:>28}: " + ";  ".join(f"{w} " + " / ".join(f"{s[w][b]:.2f}" for b in ("26-100", "27-35", "35-50", "73-102", "102-258")) for w in s))  # noqa: E731
    log("scatter of the residual inside an observation, per cent of the background, 128 s: 26-100 / 27-35 / 35-50 / 73-102 / 102-258 keV")
    res = {"model as it is": score(p, "P")}
    show("model as it is", res["model as it is"])
    trials = [("shield", feats["shield"])] + [(s, feats[s]) for s in sets] + ([("all", sorted({f for s in sets for f in feats[s]}))] if len(sets) > 1 else [])
    for name, f in trials:
        corrected(p, f)
        res[name] = score(p, "C")
        show(f"corrected with {name}", res[name])
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
