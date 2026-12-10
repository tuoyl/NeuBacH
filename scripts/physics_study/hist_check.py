"""Do the reconstructed activation states explain (1) the 191 keV line and (2) the excess of
each observation? Usage: hist_check.py <split>"""
import sys
import numpy as np
import pandas as pd
from neubach.data import dataset as D
from neubach.eval.systematics import intrinsic_dispersion
from neubach.models import slow as S

np.set_printoptions(linewidth=250, suppress=True, precision=2)
mode = sys.argv[1]
LAUNCH = 172_108_800.0
sc = [f"s_{i:02d}" for i in range(D.N_SPEC)]
df = pd.read_parquet("D:/NeuBacH/m1_csi/table.parquet", columns=["time", "obsid", "exp_id", "live", "live_blind", "blind_on", "mask_wide", "mask_good"] + sc + S.BLIND_BINS)
h = pd.read_parquet("D:/NeuBacH/m2/history.parquet")
df = df.merge(h, on="time", how="left")
hc = [c for c in h.columns if c.startswith("hist")]
print("rows without history:", int(df[hc[0]].isna().sum()))
wide = (df.mask_wide & df.blind_on).to_numpy()

# (1) the 191 keV line per exposure against the states
ln = pd.read_parquet("D:/NeuBacH/m2/line191.parquet")
z = np.load("D:/NeuBacH/m2/cells.npz")
s_ln = ln[ln.g == "sci"].set_index("i")
g = df[wide].groupby(df.exp_id[wide].str[:13])
means = g[hc + ["dose_day", "dose_8d"]].mean()
line = pd.Series(s_ln.line.to_numpy(), index=z["exp_id"]).reindex(means.index)
lerr = pd.Series(s_ln.line_err.to_numpy(), index=z["exp_id"]).reindex(means.index)
ok = np.isfinite(line.to_numpy())
print(f"(1) 191 keV line per exposure ({ok.sum()} exposures), scatter {100 * line[ok].std() / line[ok].mean():.1f}%, fit error {100 * (lerr / line)[ok].median():.1f}%")
for c in hc + ["dose_day"]:
    x = means[c].to_numpy()[ok]; y = line.to_numpy()[ok]
    A = np.stack([np.ones(ok.sum()), x], axis=1)
    co, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - A @ co
    print(f"    {c:12s} correlation {np.corrcoef(x, y)[0, 1]:5.2f}   line = {co[0]:6.2f} + {co[1]:.4f} * state; constant part {100 * co[0] / y.mean():4.0f}% of the mean; scatter left {100 * res.std() / y.mean():.1f}%")
A = np.stack([np.ones(ok.sum())] + [means[c].to_numpy()[ok] for c in ("histm_3h", "histm_20h", "histm_6d")], axis=1)
co, *_ = np.linalg.lstsq(A, line.to_numpy()[ok], rcond=None)
print(f"    3h + 20h + 6d together: coefficients {co.round(4)}, scatter left {100 * (line.to_numpy()[ok] - A @ co).std() / line[ok].mean():.1f}%")

# (2) excess per observation
split = D.split_obsids(df, mode)
fs = np.load(f"D:/NeuBacH/m2/{mode}_ref_sci.npy").astype(float)
fb = np.load(f"D:/NeuBacH/m2/{mode}_ref_blind.npy").astype(float)
live, live_b = df.live.to_numpy(float), df.live_blind.to_numpy(float)
good = (df.mask_good & df.blind_on).to_numpy()
ids, tm, Xs, Cs, Es = S.observation_sums(df, df[sc].to_numpy(), fs, live, wide)
_, _, Xb, Cb, Eb = S.observation_sums(df, df[S.BLIND_BINS].to_numpy(), fb, live_b, wide)
idg, _, Xg, Cg, Eg = S.observation_sums(df, df[sc].to_numpy(), fs, live, good)
_, _, _, Hs, _ = S.observation_sums(df, df[hc + ["dose_day", "dose_8d"]].to_numpy() * live[:, None], np.zeros((len(df), len(hc) + 2)), live, wide)
Hm = pd.DataFrame(Hs / Xs[:, None], columns=hc + ["dose_day", "dose_8d"])
part = pd.Series(split.to_numpy(), index=df.obsid.to_numpy()).groupby(level=0).first().loc[ids].to_numpy()
day = (tm - LAUNCH) / 86400
tr = part == "train"
es, eb = (Cs - Es) / Xs[:, None], (Cb - Eb) / Xb[:, None]
base_s, base_b = Es[tr].sum(0) / Xs[tr].sum(), Eb[tr].sum(0) / Xb[tr].sum()
kev = D.pi_to_kev(D.SPEC_EDGES); low = kev[1:] <= 102.5
gpos = {o: i for i, o in enumerate(idg)}; gi = np.array([gpos.get(o, -1) for o in ids])
ev = {p: (part == p) & (gi >= 0) & (np.where(gi >= 0, Xg[np.maximum(gi, 0)], 0) >= 300) for p in ("valid", "test")}
one = np.ones(len(day)); w = Xs[tr]
ex = np.load(f"D:/NeuBacH/m2/{mode}_excess.npz", allow_pickle=True)
assert (ex["ids"] == ids).all()
d_own, d_slow, d_10 = ex["d_own"], ex["d_slow"], ex["d_10"]
print(f"\n(2) {mode}: correlation of the blind amplitude (own minus slow) with the states:", {c: round(float(np.corrcoef(d_own - d_slow, Hm[c])[0, 1]), 2) for c in Hm})


def run(name, regs):
    Xd = np.stack([one] + regs, axis=1)
    pred = np.zeros_like(es)
    for k in range(D.N_SPEC):
        co, *_ = np.linalg.lstsq(Xd[tr] * np.sqrt(w)[:, None], es[tr, k] * np.sqrt(w), rcond=None)
        pred[:, k] = Xd @ co
    line = f"{name:44s}"
    for p in ("valid", "test"):
        m = ev[p]
        if m.sum() < 5:
            continue
        o = Cg[gi[m]]; q = Eg[gi[m]] + pred[m] * Xg[gi[m]][:, None]
        bias, sys_ = [], []
        for k in range(D.N_SPEC):
            r = intrinsic_dispersion((o[:, k] - q[:, k]) / q[:, k], np.sqrt(np.maximum(q[:, k], 1)) / q[:, k])
            bias.append(100 * r.bias); sys_.append(100 * r.sigma_sys)
        bias, sys_ = np.array(bias), np.array(sys_)
        d = (o[:, low].sum(1) - q[:, low].sum(1)) / q[:, low].sum(1)
        r = intrinsic_dispersion(d, np.sqrt(q[:, low].sum(1)) / q[:, low].sum(1))
        line += f" | {p}: bias rms {np.sqrt((bias ** 2).mean()):.2f} (<100: {np.sqrt((bias[low] ** 2).mean()):.2f}) sys med {np.median(sys_):.2f} (<100: {np.median(sys_[low]):.2f}); 26-100: {100 * r.bias:+.2f}/{100 * r.sigma_sys:.2f}"
    print(line, flush=True)


H = lambda c: (Hm[c] / Hm[c][tr].mean() - 1).to_numpy()
lin = (day - day[tr].mean()) / 365
run("reference only", [])
run("states 3h, 20h, 6d (measured where possible)", [H("histm_3h"), H("histm_20h"), H("histm_6d")])
run("states 0.6h, 3h, 20h, 6d", [H("histm_0.6h"), H("histm_3h"), H("histm_20h"), H("histm_6d")])
run("states from orbit and map only", [H("histo_3h"), H("histo_20h"), H("histo_6d")])
run("states + linear trend", [H("histm_3h"), H("histm_20h"), H("histm_6d"), lin])
run("blind: slow + day (own)", [d_slow, d_own - d_slow])
run("blind slow + states", [d_slow, H("histm_3h"), H("histm_20h"), H("histm_6d")])
run("blind slow + day (own) + states", [d_slow, d_own - d_slow, H("histm_3h"), H("histm_20h"), H("histm_6d")])
run("blind slow + day (own) + state 20h", [d_slow, d_own - d_slow, H("histm_20h")])
