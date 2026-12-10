"""M1 baseline: gradient-boosted trees with a Poisson objective, one model per energy band.

Usage::

    python -m neubach.models.baseline --reduced D:/NeuBacH/reduced --out D:/NeuBacH/m1

The target is the count in one band summed over the 17 non-blind detectors in one
second; the live time enters as an offset, so the trees model the rate per live
second. Feature groups are added one at a time to measure what each is worth.
Results are reported with the official metric (``neubach.eval.systematics``).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from neubach.data import dataset as D
from neubach.eval.systematics import background_systematics

ORBIT = ["cor", "lat", "lon", "alt", "elv", "dye_elv", "t_saa", "tn_saa", "sun_ang", "sunshine", "ascending"]
PARTICLE = ["pm", "veto", "large_evt", "pm_s32", "veto_s32", "large_evt_s32"]
INSTRUMENT = ["temp_det", "temp_veto", "hv_det"]


def feature_groups(df: pd.DataFrame, band: str) -> dict[str, list[str]]:
    return {
        "orbit": ORBIT,
        "particle": PARTICLE,
        "activation": [c for c in df.columns if c.startswith("act_")],
        "instrument": INSTRUMENT,
        "acd_tagged": [f"acd_{band}"],
        "blind": [f"blind_{band}_s{w}" for w in D.SMOOTH],
        # source-free channels of the science detectors themselves
        "self": [f"self_{c}_s{w}" for c in ("csi", "short", "acd") for w in D.SMOOTH],
        # NaI above 150 keV: free of source counts only for soft sources
        "self_hi": [f"self_hi_s{w}" for w in D.SMOOTH],
        # CsI spectra of the science detectors in bands of the common channel scale
        "csi_spec": [f"{c}_b{k}_s{w}" for c in ("csi", "csia") for k in range(D.N_CSI) for w in D.SMOOTH],
    }


# Each configuration adds one group to the previous one.
CONFIGS = {
    "orbit": ["orbit"],
    "+particle": ["orbit", "particle"],
    "+activation": ["orbit", "particle", "activation"],
    "+instrument": ["orbit", "particle", "activation", "instrument"],
    "+acd_tagged": ["orbit", "particle", "activation", "instrument", "acd_tagged"],
    "+blind": ["orbit", "particle", "activation", "instrument", "acd_tagged", "blind"],
    "no_activation": ["orbit", "particle", "instrument", "acd_tagged", "blind"],
}

# What the science detectors' own source-free channels are worth, with and without
# the blind detector. Activation and instrument features are left out: with gaps in
# the irradiation record they did not help (docs/plan.md 8.1).
SELF_CONFIGS = {
    "base": ["orbit", "particle"],
    "base+blind": ["orbit", "particle", "blind"],
    "base+self": ["orbit", "particle", "self"],
    "base+self+blind": ["orbit", "particle", "self", "blind"],
    "base+self+hi": ["orbit", "particle", "self", "self_hi"],
    "base+self+hi+blind": ["orbit", "particle", "self", "self_hi", "blind"],
    "self_only": ["self"],
}

# What the spectral resolution of the CsI counts adds to their total (docs/plan.md 8.3).
CSI_CONFIGS = {
    "base+self": ["orbit", "particle", "self"],
    "base+self+csi": ["orbit", "particle", "self", "csi_spec"],
    "base+self+blind": ["orbit", "particle", "self", "blind"],
    "base+self+csi+blind": ["orbit", "particle", "self", "csi_spec", "blind"],
    "base+self+hi+blind": ["orbit", "particle", "self", "self_hi", "blind"],
    "base+self+hi+csi+blind": ["orbit", "particle", "self", "self_hi", "csi_spec", "blind"],
}
CONFIG_SETS = {"ablation": (CONFIGS, "results.json"), "self": (SELF_CONFIGS, "results_self.json"),
               "csi": (CSI_CONFIGS, "results_csi.json")}

# Bands the metric is quoted in, as sums of the model bands.
REPORT_BANDS = {
    "26-100": ["26-30", "30-50", "50-80", "80-100"],
    "30-50": ["30-50"], "50-80": ["50-80"], "80-150": ["80-100", "100-150"],
    "30-150": ["30-50", "50-80", "80-100", "100-150"],
}
EXPOSURES = (16, 128, 1000, 2000, 4000, 8000, 16000)
MIN_GROUPS = 8

LGB_PARAMS = dict(objective="poisson", learning_rate=0.05, num_leaves=63, min_data_in_leaf=200,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
                  max_bin=255, verbose=-1)


def _poisson_plus(additive: np.ndarray):
    """Objective and metric of counts with mean ``exp(score) + additive``: a component
    of known size that does not scale with what the trees describe."""
    def objective(score, data):
        e = np.exp(np.clip(score, -30, 30))
        mu = e + additive[data.rows]
        return (1 - data.get_label() / mu) * e, e * e / mu + 1e-9

    def metric(score, data):
        y = data.get_label()
        mu = np.exp(np.clip(score, -30, 30)) + additive[data.rows]
        return "poisson_plus", float(np.mean(mu - y * np.log(mu))), False

    return objective, metric


def fit_band(df, split, band, features, rounds=2000, seed=0, target=None, expected=None, rows=None, params=None,
             additive=None):
    """Fit one band (or the column ``target``); returns (booster, predicted counts for every row).

    ``expected`` replaces the live time as the offset: the trees then model the ratio
    of the counts to it. ``rows`` restricts the rows used for fitting further.
    ``additive`` [row] are counts expected from a component of known size, e.g. the
    decay of a long-lived nuclide: the trees model the rest, the prediction is the sum."""
    import lightgbm as lgb

    y = df[target or f"y_{band}"].to_numpy(float)
    offset = np.log(np.clip(df["live"].to_numpy(float) if expected is None else expected, 1e-6, None))
    X = df[features]
    use = df["mask_wide"].to_numpy() if rows is None else df["mask_wide"].to_numpy() & rows
    sel = {s: use & (split == s).to_numpy() for s in ("train", "valid")}
    train = lgb.Dataset(X[sel["train"]], y[sel["train"]], init_score=offset[sel["train"]])
    valid = lgb.Dataset(X[sel["valid"]], y[sel["valid"]], init_score=offset[sel["valid"]], reference=train)
    par = {**LGB_PARAMS, **(params or {}), "seed": seed}
    if additive is None:
        booster = lgb.train(par, train, rounds, valid_sets=[valid], callbacks=[lgb.early_stopping(50, verbose=False)])
        extra = 0.0
    else:
        extra = np.maximum(np.asarray(additive, float), 0.0)
        train.rows, valid.rows = np.flatnonzero(sel["train"]), np.flatnonzero(sel["valid"])
        objective, metric = _poisson_plus(extra)
        booster = lgb.train({**par, "objective": objective, "metric": "None"}, train, rounds, valid_sets=[valid],
                            feval=metric, callbacks=[lgb.early_stopping(50, verbose=False)])
    pred = np.exp(booster.predict(X, raw_score=True, num_iteration=booster.best_iteration) + offset) + extra
    return booster, pred


def reference_predictions(df, split, band):
    """Two references without any learning beyond a single number from the training set."""
    tr = (df["mask_wide"] & (split == "train")).to_numpy()
    y, live = df[f"y_{band}"].to_numpy(float), df["live"].to_numpy(float)
    blind = df[f"blind_{band}"].to_numpy(float)
    ok = tr & df["blind_on"].to_numpy()
    return {
        "mean_rate": y[tr].sum() / live[tr].sum() * live,
        # the blind detector's own counts scaled by the training-set ratio; its Poisson
        # noise is part of the prediction error, as it is for any blind-detector scaling
        "blind_scaled": blind * (y[ok].sum() / max(blind[ok].sum(), 1.0)),
    }


def evaluate(df, rows, pred: dict[str, np.ndarray], exposures=EXPOSURES) -> dict:
    """Bias and systematic error for every report band and exposure on the selected rows."""
    out = {}
    live = df["live"].to_numpy(float)[rows]
    for name, parts in REPORT_BANDS.items():
        obs = sum(df[f"y_{b}"].to_numpy(float) for b in parts)[rows]
        prd = sum(pred[b] for b in parts)[rows]
        out[name] = {"rate": float(obs.sum() / live.sum()), "ratio": float(prd.sum() / obs.sum())}
        for texp in exposures:
            if live.sum() / texp < MIN_GROUPS:
                continue
            r = background_systematics(obs, prd, live, texp)
            out[name][str(texp)] = {"bias": r.bias, "sys": r.sigma_sys, "lo": r.sigma_sys_lo,
                                    "hi": r.sigma_sys_hi, "n": r.n}
    return out


def run(df: pd.DataFrame, mode: str, configs=CONFIGS, out_dir: Path | None = None, log=print) -> dict:
    split = D.split_obsids(df, mode)
    test = (split == "test").to_numpy()
    regions = {
        "good": test & df["mask_good"].to_numpy(),
        "extended": test & df["mask_wide"].to_numpy() & ~df["mask_good"].to_numpy(),
    }
    # the blind-detector reference needs the blind detector switched on
    blind_rows = df["blind_on"].to_numpy()
    res = {"split": {s: {"obsids": int(df.loc[split == s, "obsid"].nunique()),
                         "wide_s": int((df["mask_wide"] & (split == s)).sum()),
                         "good_s": int((df["mask_good"] & (split == s)).sum())}
                     for s in ("train", "valid", "test")},
           "models": {}, "importance": {}, "best_iteration": {}}
    refs = {b: reference_predictions(df, split, b) for b in D.BANDS}
    for ref in ("mean_rate", "blind_scaled"):
        pred = {b: refs[b][ref] for b in D.BANDS}
        res["models"][ref] = {k: evaluate(df, rows & blind_rows, pred) for k, rows in regions.items()}
    for cfg, groups in configs.items():
        pred, res["importance"][cfg], res["best_iteration"][cfg] = {}, {}, {}
        for band in D.BANDS:
            fg = feature_groups(df, band)
            feats = [f for g in groups for f in fg[g]]
            booster, pred[band] = fit_band(df, split, band, feats)
            gain = dict(zip(feats, booster.feature_importance("gain")))
            total = sum(gain.values()) or 1.0
            res["importance"][cfg][band] = {g: float(sum(gain[f] for f in fg[g]) / total) for g in groups}
            res["best_iteration"][cfg][band] = int(booster.best_iteration)
            if out_dir is not None and cfg in ("+acd_tagged", "+blind"):
                booster.save_model(str(out_dir / f"{mode}_{cfg.strip('+')}_{band}.txt"))
        res["models"][cfg] = {k: evaluate(df, rows, pred) for k, rows in regions.items()}
        g = res["models"][cfg]["good"]["26-100"]
        log(f"[{mode}] {cfg:14s} 26-100 keV good: " + "  ".join(
            f"{t}s {100 * g[str(t)]['sys']:.2f}%" for t in EXPOSURES if str(t) in g))
        if out_dir is not None and cfg == "+blind":
            keep = df.loc[test, ["time", "obsid", "live", "mask_good", "mask_wide"]].copy()
            for band in D.BANDS:
                keep[f"y_{band}"] = df.loc[test, f"y_{band}"]
                keep[f"pred_{band}"] = pred[band][test]
            keep.to_parquet(out_dir / f"{mode}_test_predictions.parquet", index=False)
    return res


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reduced", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--splits", nargs="*", default=["forward", "random"])
    ap.add_argument("--rebuild", action="store_true", help="rebuild the per-second table")
    ap.add_argument("--configs", choices=list(CONFIG_SETS), default="ablation",
                    help="ablation: feature groups added one by one; self: the science detectors' "
                         "own source-free channels (results_self.json); csi: the CsI spectra in "
                         "bands of the common scale (results_csi.json, needs --gain)")
    ap.add_argument("--gain", type=Path, help="table of CsI gains (csi_gain.parquet) for the CsI band columns")
    ap.add_argument("--processes", type=int, default=1, help="processes building the table")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    table = args.out / "table.parquet"
    if table.exists() and not args.rebuild:
        df = pd.read_parquet(table)
    else:
        gain = pd.read_parquet(args.gain) if args.gain else None
        df = D.build_table(args.reduced, gain, args.processes)
        df.to_parquet(table, index=False)
    print(f"table: {len(df)} s, {df['obsid'].nunique()} ObsIDs, wide {int(df['mask_wide'].sum())} s, "
          f"good {int(df['mask_good'].sum())} s", flush=True)
    results = {}
    configs, name = CONFIG_SETS[args.configs]
    if not args.splits:
        return
    for mode in args.splits:
        results[mode] = run(df, mode, configs=configs, out_dir=args.out, log=lambda s: print(s, flush=True))
        (args.out / name).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
