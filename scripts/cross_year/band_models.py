"""Variants of the inputs tried on band models, scored the way the Crab probe scores.

    python -I scripts/cross_year/band_models.py <root (D:/NeuBacH/y123)> <forward | holdout> <output directory> <variant> [<variant> ...]

One Poisson tree model per band (the settings of neubach.models.baseline), trained and tested with the
forward split (first two years; the third predicted) or the held-out blocks. Variants of the inputs:

  base      the 69 inputs of the products
  hi        base and the NaI counts of the science detectors above 150 keV (32 s and 256 s): the upper bound
            of what a monitor of the level in the detectors' own high channels can give; not free of a hard source
  hi3       base and the NaI counts of the science detectors of 261-300 and 300-385 keV (32 s, 256 s, 1024 s),
            from <root>/high_band.parquet (high_band.py): above the spectra, where almost no source arrives
  hi3long   as hi3 with the 1024 s means only
  tag       base and the veto-tagged NaI counts of the science detectors in five bands (32 s and 256 s): the particles
            that cross a shield paddle leave the same kind of events with a tag (a bright source leaks into them, 1-8%)
  hi3tag    hi3 and tag together

Scores on the test observations (per cent of the background, beyond counting noise): the level of whole
observations in the good time; pieces of 1 ks of the good time; and, with the level of each observation
taken from its good time, bins of 128 s in the good time and in the time added to it.
The predictions are kept as <output>/<split>_<variant>.parquet.
"""

import json
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("NEUBACH_CROSS", "3")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import official_bkg as O  # noqa: E402
import residual_probe as RP  # noqa: E402
import run as RUN  # noqa: E402
from official_split import holdout_split  # noqa: E402

from neubach.data import dataset as D  # noqa: E402
from neubach.models import baseline as B  # noqa: E402
from neubach.models import spectrum as SP  # noqa: E402

warnings.simplefilter("ignore")
log = lambda s="": print(s, flush=True)  # noqa: E731
BANDS = {"27-35": (0, 3), "35-50": (3, 8), "50-73": (8, 16), "73-102": (16, 21), "102-154": (21, 30), "154-258": (30, 39)}
SUMS = {"26-100": ["27-35", "35-50", "50-73", "73-102"], "102-258": ["102-154", "154-258"]}


def roll(x, group, w):
    return x.groupby(group).transform(lambda v: v.rolling(w, center=True, min_periods=w // 4).mean())


def variant_features(df: pd.DataFrame, root: Path, name: str) -> list[str]:
    feats = SP.features(df)
    if name == "base":
        return feats
    if name == "hi":
        return feats + ["self_hi_s32", "self_hi_s256"]
    extra = []
    if name in ("tag", "hi3tag"):
        for c in ("acd_26-30", "acd_30-50", "acd_50-80", "acd_80-100", "acd_100-150"):
            for w in (32, 256):
                if f"{c}_s{w}" not in df:
                    df[f"{c}_s{w}"] = roll(df[c] / df.live.clip(lower=0.5), df.exp_id, w)
                extra.append(f"{c}_s{w}")
        if name == "tag":
            return feats + extra
        name = "hi3"
    if name in ("hi3", "hi3long"):
        if "hi3a_s1024" not in df:
            hb = pd.read_parquet(root / "high_band.parquet", columns=["time", "exp_id", "hi3a", "hi3b"])
            df[["hi3a", "hi3b"]] = df[["time", "exp_id"]].merge(hb, on=["time", "exp_id"], how="left")[["hi3a", "hi3b"]].to_numpy()
            for c in ("hi3a", "hi3b"):
                rate = df[c] / df.live.clip(lower=0.5)
                for w in (32, 256, 1024):
                    df[f"{c}_s{w}"] = roll(rate, df.exp_id, w)
        windows = (1024,) if name == "hi3long" else (32, 256, 1024)
        return feats + extra + [f"{c}_s{w}" for c in ("hi3a", "hi3b") for w in windows]
    raise ValueError(name)


def scores(p: pd.DataFrame) -> dict:
    """``p``: test rows with S|band and P|band."""
    out = {}
    good = p[p.mask_good]
    g = good.groupby("obsid", sort=False)
    ok = (g.live.sum() >= 300).to_numpy()
    for band in list(BANDS) + list(SUMS):
        o, a = g[f"S|{band}"].sum().to_numpy()[ok], g[f"P|{band}"].sum().to_numpy()[ok]
        out[f"observation|{band}"] = list(O.dispersion(o, a)[:2])
    pieces = {b: ([], []) for b in list(BANDS) + list(SUMS)}
    for _, x in good.groupby("obsid", sort=False):
        k = O.pieces(x.live.to_numpy(), 1000.0)
        for j in np.unique(k[k >= 0]):
            for b in pieces:
                pieces[b][0].append(x[f"S|{b}"].to_numpy()[k == j].sum()), pieces[b][1].append(x[f"P|{b}"].to_numpy()[k == j].sum())
    for b, (o, a) in pieces.items():
        out[f"1 ks|{b}"] = list(O.dispersion(np.array(o), np.array(a))[:2])
    return out


def main():
    root, mode, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(root / "table.parquet")
    split = RUN.make_split(df, "cross") if mode == "forward" else holdout_split(df)
    log(f"{mode}: " + ", ".join(f"{s} {df.obsid[split == s].nunique()}" for s in ("train", "valid", "test")))
    for band, (a, b) in BANDS.items():
        df[f"S|{band}"] = df[[f"s_{i:02d}" for i in range(a, b)]].sum(axis=1)
    test = (split == "test").to_numpy()
    tab_veto = df.loc[test & df.mask_wide.to_numpy(), "veto"].to_numpy()
    result_file = out / f"band_models_{mode}.json"
    results = json.load(open(result_file)) if result_file.exists() else {}
    for name in sys.argv[4:]:
        feats = variant_features(df, root, name)
        p = df.loc[test & df.mask_wide.to_numpy(), ["time", "obsid", "live", "mask_good", "mask_wide"] + [f"S|{b}" for b in BANDS]].copy()
        p["veto"] = tab_veto
        trees = {}
        for band in BANDS:
            booster, pred = B.fit_band(df, split, None, feats, target=f"S|{band}")
            p[f"P|{band}"] = pred[test & df.mask_wide.to_numpy()]
            trees[band] = int(booster.best_iteration)
            log(f"  {name} {band}: {trees[band]} trees")
        for s, parts in SUMS.items():
            p[f"S|{s}"], p[f"P|{s}"] = p[[f"S|{b}" for b in parts]].sum(axis=1), p[[f"P|{b}" for b in parts]].sum(axis=1)
        p.to_parquet(out / f"{mode}_{name}.parquet", index=False)
        res = scores(p)
        RP.BANDS = {b: None for b in ("26-100", "27-35", "35-50", "73-102", "102-258")}
        p["102-258"] = 0
        res["inside"] = RP.score(p[p.veto <= RP.V_MAX].sort_values("time"), "P")
        res["trees"], res["inputs"] = trees, len(feats)
        results[name] = res
        log(f"{name} ({len(feats)} inputs): observation level 26-100 / 102-258: {res['observation|26-100'][1]:.2f} / {res['observation|102-258'][1]:.2f}; "
            f"1 ks: {res['1 ks|26-100'][1]:.2f} / {res['1 ks|102-258'][1]:.2f}; inside an observation, 128 s, 26-100 / 35-50 / 102-258: "
            + "; ".join(f"{w} {v['26-100']:.2f} / {v['35-50']:.2f} / {v['102-258']:.2f}" for w, v in res["inside"].items()))
        json.dump(results, open(result_file, "w"), indent=1)


if __name__ == "__main__":
    main()
