"""Tree stage: offsets and inputs compared on a set of bins. Usage: tree_exp.py <split> <configs> [bins|all] [save]"""
import sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from neubach.data import dataset as D
from neubach.eval.systematics import background_systematics, intrinsic_dispersion
from neubach.models import baseline as B, slow as S, spectrum as SP

np.set_printoptions(linewidth=250, suppress=True, precision=2)
mode, configs = sys.argv[1], sys.argv[2].split(",")
bins = list(range(D.N_SPEC)) if len(sys.argv) > 3 and sys.argv[3] == "all" else [int(b) for b in sys.argv[3].split(",")] if len(sys.argv) > 3 else [1, 4, 5, 8, 13, 14, 15, 18, 22, 25, 34]
save = len(sys.argv) > 4
out = Path("D:/NeuBacH/m2")
log = lambda s: print(s, flush=True)
df = pd.read_parquet("D:/NeuBacH/m1_csi/table.parquet")
h = pd.read_parquet(out / "history.parquet")
df = df.merge(h, on="time", how="left")
split = D.split_obsids(df, mode)
kev = D.pi_to_kev(D.SPEC_EDGES)
live = df.live.to_numpy(float)
obsid = df.obsid.to_numpy()
F0 = SP.features(df)
HIST = ["histm_0.6h", "histm_3h", "histm_20h", "histm_6d"]
HISTO = ["histo_0.6h", "histo_3h", "histo_20h", "histo_6d"]
fs = np.load(out / f"{mode}_ref_sci.npy").astype(float)
ex = np.load(out / f"{mode}_excess.npz", allow_pickle=True)
row_obs = np.searchsorted(ex["ids"], obsid)
assert (ex["ids"][row_obs] == obsid).all()
blind_total = None
fb2 = lev2 = rich = lv = None
ob = np.load(out / f"{mode}_obs.npz", allow_pickle=True)
ratio = ob["base_s"] / ob["base_b"]


def expected(cfg, b):
    global blind_total
    off = cfg.split("+")[0]
    if off == "live":
        return None
    if off == "cur":
        if blind_total is None:
            rate = np.load(f"D:/NeuBacH/m1_slow/{mode}_ref.npy").astype(float)
            blind_total, _ = S.expected_blind(df, rate)
        return live * blind_total[:, b]
    if off.startswith("rb"):
        # reference of the current model, level from the components
        global rich, lv
        if rich is None:
            rich = np.load(f"D:/NeuBacH/m1_slow/{mode}_ref.npy").astype(float)
            lv = np.load(out / f"{mode}_levels.npz", allow_pickle=True)
            assert (lv["ids"][row_obs] == obsid).all()
        return live * np.maximum(rich[:, b] + lv[off[2:]][row_obs, b], 0.05 * rich[:, b])
    if off.startswith("pb") or off == "cur2":
        # blind reference from the place in the orbit only; the level in units of the blind detector
        global fb2, lev2
        if fb2 is None:
            fb2 = np.load(out / f"{mode}_ref_blind.npy").astype(float)
            lev2 = S.expected_blind(df, fb2)[0] - fb2
        if off == "cur2":
            return live * np.maximum(fb2[:, b] + lev2[:, b], 0.05 * fb2[:, b])
        pred = ex["pred_" + off[2:]]
        return live * np.maximum(fb2[:, b] + pred[row_obs, b] / ratio[b], 0.05 * fb2[:, b])
    pred = ex[{"physA": "pred_A", "physE": "pred_E", "physC": "pred_C", "physD": "pred_D", "physF": "pred_F"}[off]]
    return live * np.maximum(fs[:, b] + pred[row_obs, b], 0.05 * fs[:, b])


good = df.mask_good.to_numpy()
sel = {}
for part in ("valid", "test"):
    rows = good & (split == part).to_numpy()
    g = df[rows].groupby("obsid", sort=False)
    info = pd.DataFrame({"exposure": g.live.sum(), "start": g.time.min()})
    sel[part] = (rows, info[info.exposure >= 300].sort_values("start").index)
lowb = [b for b in bins if kev[b + 1] <= 102.5]


def report(name, pred):
    for part, (rows, ids) in sel.items():
        bias, sys_, s1k = [], [], []
        to, tp = 0, 0
        order = np.argsort(df.time.to_numpy()[rows])
        lv = live[rows][order]
        for b in bins:
            y, p = df[f"s_{b:02d}"].to_numpy(float)[rows], pred[b][rows]
            o = pd.Series(y).groupby(obsid[rows]).sum().loc[ids].to_numpy()
            q = pd.Series(p).groupby(obsid[rows]).sum().loc[ids].to_numpy()
            r = intrinsic_dispersion((o - q) / q, np.sqrt(np.maximum(q, 1)) / q)
            bias.append(100 * r.bias); sys_.append(100 * r.sigma_sys)
            if lv.sum() / 1000 >= 8:
                s1k.append(100 * background_systematics(y[order], p[order], lv, 1000).sigma_sys)
            if b in lowb:
                to, tp = to + y, tp + p
        bias, sys_ = np.array(bias), np.array(sys_)
        o = pd.Series(to).groupby(obsid[rows]).sum().loc[ids].to_numpy(); q = pd.Series(tp).groupby(obsid[rows]).sum().loc[ids].to_numpy()
        r = intrinsic_dispersion((o - q) / q, np.sqrt(q) / q)
        line = f"{name:12s} {part:5s} n={len(ids):2d} | per bin: bias rms {np.sqrt((bias ** 2).mean()):.2f} range {bias.min():+.1f}..{bias.max():+.1f}, sys/obs med {np.median(sys_):.2f}"
        if s1k:
            m1 = background_systematics(to[order], tp[order], lv, 1000); m4 = background_systematics(to[order], tp[order], lv, 4000) if lv.sum() / 4000 >= 8 else None
            line += f", sys/1ks med {np.median(s1k):.2f} | <100 keV sum: bias {100 * r.bias:+.2f} sys/obs {100 * r.sigma_sys:.2f} sys/1ks {100 * m1.sigma_sys:.2f}" + (f" sys/4ks {100 * m4.sigma_sys:.2f}" if m4 else "")
        else:
            line += f" | <100 keV sum: bias {100 * r.bias:+.2f} sys/obs {100 * r.sigma_sys:.2f}"
        log(line)
        if part == "test" and len(bins) > 20:
            log(f"      bias per bin {bias.round(1)}")
            log(f"      sys per bin  {sys_.round(1)}")


log(f"{mode}: bins {[f'{kev[b]:.0f}-{kev[b + 1]:.0f}' for b in bins]}")
for cfg in configs:
    t0 = time.time()
    feats = F0 + (HIST if "+h" in cfg else []) + (HISTO if "+o" in cfg else [])
    if "+nb" in cfg:           # without the blind detector's short-term rates among the inputs
        feats = [f for f in feats if not f.startswith("blind_")]
    pred = {}
    for b in bins:
        pred[b] = B.fit_band(df, split, None, feats, target=f"s_{b:02d}", expected=expected(cfg, b))[1]
    report(cfg, pred)
    log(f"      ({time.time() - t0:.0f} s)")
    if save:
        test = (split == "test").to_numpy()
        keep = df.loc[test, ["time", "obsid", "live", "mask_good", "mask_wide"]].copy()
        for b in bins:
            keep[f"s_{b:02d}"] = df.loc[test, f"s_{b:02d}"].to_numpy(); keep[f"p_{b:02d}"] = pred[b][test]
        d = out / "spectra" / cfg.replace("+", "_") / mode
        d.mkdir(parents=True, exist_ok=True)
        keep.to_parquet(d / "test_predictions.parquet", index=False)
