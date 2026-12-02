"""Which slow terms explain the excess of each observation over the date-free reference?
Fitted on the training observations, judged on the others. Usage: obs_study.py <split>"""
import sys
import numpy as np
import pandas as pd
from neubach.data import dataset as D
from neubach.eval.systematics import intrinsic_dispersion
from neubach.models import slow as S

np.set_printoptions(linewidth=250, suppress=True, precision=2)
mode = sys.argv[1]
LAUNCH = 172_108_800.0
TAU = 59.4 / np.log(2)
sc = [f"s_{i:02d}" for i in range(D.N_SPEC)]
df = pd.read_parquet("D:/NeuBacH/m1_csi/table.parquet", columns=["time", "obsid", "live", "live_blind", "blind_on", "mask_wide", "mask_good"] + sc + S.BLIND_BINS)
split = D.split_obsids(df, mode)
fs = np.load(f"D:/NeuBacH/m2/{mode}_ref_sci.npy").astype(float)
fb = np.load(f"D:/NeuBacH/m2/{mode}_ref_blind.npy").astype(float)
live, live_b = df.live.to_numpy(float), df.live_blind.to_numpy(float)
wide = (df.mask_wide & df.blind_on).to_numpy()
good = (df.mask_good & df.blind_on).to_numpy()
ids, tm, Xs, Cs, Es = S.observation_sums(df, df[sc].to_numpy(), fs, live, wide)
_, _, Xb, Cb, Eb = S.observation_sums(df, df[S.BLIND_BINS].to_numpy(), fb, live_b, wide)
idg, _, Xg, Cg, Eg = S.observation_sums(df, df[sc].to_numpy(), fs, live, good)
part = pd.Series(split.to_numpy(), index=df.obsid.to_numpy()).groupby(level=0).first().loc[ids].to_numpy()
day = (tm - LAUNCH) / 86400
tr = part == "train"
es, eb = (Cs - Es) / Xs[:, None], (Cb - Eb) / Xb[:, None]           # excess rates [obs, bin]
base_s, base_b = Es[tr].sum(0) / Xs[tr].sum(), Eb[tr].sum(0) / Xb[tr].sum()
kev = D.pi_to_kev(D.SPEC_EDGES)
low = kev[1:] <= 102.5
gpos = {o: i for i, o in enumerate(idg)}
gi = np.array([gpos.get(o, -1) for o in ids])
ev = {p: (part == p) & (gi >= 0) & (np.where(gi >= 0, Xg[np.maximum(gi, 0)], 0) >= 300) for p in ("valid", "test")}
print(f"{mode}: observations train {tr.sum()}, valid {ev['valid'].sum()}, test {ev['test'].sum()}; days {day.min():.0f}-{day.max():.0f}; train ends {day[tr].max():.0f}")

a125 = 1 - np.exp(-day / TAU)
lin = (day - day[tr].mean()) / 365.0
w = Xs[tr]


def ols(Xd, y):
    """Weighted least squares per bin; Xd [obs, p] (same for all bins) or [obs, bin, p]."""
    co = np.zeros((y.shape[1], Xd.shape[-1]))
    for k in range(y.shape[1]):
        A = Xd if Xd.ndim == 2 else Xd[:, k]
        Aw = A[tr] * np.sqrt(w)[:, None]
        co[k], *_ = np.linalg.lstsq(Aw, y[tr, k] * np.sqrt(w), rcond=None)
    return co


def predict(Xd, co):
    return np.stack([(Xd if Xd.ndim == 2 else Xd[:, k]) @ co[k] for k in range(co.shape[0])], axis=1)


def report(name, pred):
    """pred: predicted excess rate [obs, bin]; evaluation on the good time."""
    line = f"{name:34s}"
    for p in ("valid", "test"):
        m = ev[p]
        if m.sum() < 5:
            continue
        o = Cg[gi[m]]
        q = Eg[gi[m]] + pred[m] * Xg[gi[m]][:, None]
        bias, sys_ = [], []
        for k in range(D.N_SPEC):
            r = intrinsic_dispersion((o[:, k] - q[:, k]) / q[:, k], np.sqrt(np.maximum(q[:, k], 1)) / q[:, k])
            bias.append(100 * r.bias); sys_.append(100 * r.sigma_sys)
        bias, sys_ = np.array(bias), np.array(sys_)
        d = (o[:, low].sum(1) - q[:, low].sum(1)) / q[:, low].sum(1)
        r = intrinsic_dispersion(d, np.sqrt(q[:, low].sum(1)) / q[:, low].sum(1))
        line += f" | {p}: bias rms {np.sqrt((bias ** 2).mean()):.2f} (<100: {np.sqrt((bias[low] ** 2).mean()):.2f}) sys med {np.median(sys_):.2f} (<100: {np.median(sys_[low]):.2f}); 26-100: {100 * r.bias:+.2f}/{100 * r.sigma_sys:.2f}"
    print(line, flush=True)
    return


one = np.ones(len(day))
const = np.zeros_like(es) + (es[tr] * w[:, None]).sum(0) / w.sum()
report("reference only", const)

# current: blind level per bin, 10 d, at the ratio of the references
L10, _ = S.slow_level(tm, Xb, Cb, Eb, sigma_days=10.0)
ratio = base_s / base_b
report("blind level per bin, 10 d", L10 * ratio)
Xd = np.stack([np.stack([one, L10[:, k] * ratio[k]], axis=1) for k in range(D.N_SPEC)], axis=1)
co = ols(Xd, es); report("  same, fitted share per bin", predict(Xd, co))
print("     shares:", co[:, 1].round(2))

# physics without the blind detector: I-125 curve + linear rise of the whole spectrum
Xd = np.stack([one, a125, lin], axis=1)
co_s = ols(Xd, es); report("I-125 curve + linear trend", predict(Xd, co_s))
print("     I-125 at saturation, % of bin:", (100 * co_s[:, 1] / base_s).round(0))
print("     linear rise per year, % of bin:", (100 * co_s[:, 2] / base_s).round(0))
Xd1 = np.stack([one, lin], axis=1)
report("linear trend only", predict(Xd1, ols(Xd1, es)))

# physics with one amplitude from the blind detector: the whole spectrum scales by d(T)
co_b = ols(Xd, eb)                                   # blind: I-125 and trend per bin
rb = eb - (co_b[:, 0] + np.outer(a125, co_b[:, 1]))  # blind excess without I-125 term (trend kept)
wk = 1 / np.maximum((Cb / Xb[:, None] ** 2), 1e-12)  # 1/variance of the blind excess
d_own = (wk * rb * base_b).sum(1) / (wk * base_b ** 2).sum(1)
d_err = 1 / np.sqrt((wk * base_b ** 2).sum(1))
print(f"blind amplitude d per observation: rms {100 * d_own.std():.2f}%, Poisson error {100 * np.median(d_err):.2f}%; train mean {100 * d_own[tr].mean():+.2f}%, test mean {100 * d_own[part == 'test'].mean():+.2f}%")


def smooth(v, sigma, linear=False):
    out, _ = S.slow_level(tm, Xb, (v * Xb)[:, None], np.zeros((len(v), 1)), sigma_days=sigma, linear=linear)
    return out[:, 0]


for name, d in (("own observation", d_own), ("3 d", smooth(d_own, 3.0)), ("10 d", smooth(d_own, 10.0)), ("30 d", smooth(d_own, 30.0))):
    Xd = np.stack([np.stack([one, a125, d * base_s[k]], axis=1) for k in range(D.N_SPEC)], axis=1)
    co = ols(Xd, es); report(f"I-125 curve + blind amplitude, {name}", predict(Xd, co))
    if name in ("own observation", "10 d"):
        print("     response of science to the blind amplitude per bin:", co[:, 2].round(2))
d_slow = smooth(d_own, 60.0, linear=True)
for name, d in (("own", d_own), ("10 d", smooth(d_own, 10.0))):
    Xd = np.stack([np.stack([one, a125, d_slow * base_s[k], (d - d_slow) * base_s[k]], axis=1) for k in range(D.N_SPEC)], axis=1)
    co = ols(Xd, es); report(f"I-125 + blind slow (60 d) + rest ({name})", predict(Xd, co))
    print("     response to slow part:", co[:, 2].round(2)); print("     response to the rest:  ", co[:, 3].round(2))
# no I-125 term: does the fixed curve matter?
Xd = np.stack([np.stack([one, smooth(d_own, 10.0) * base_s[k]], axis=1) for k in range(D.N_SPEC)], axis=1)
report("blind amplitude 10 d, no I-125 term", predict(Xd, ols(Xd, es)))
# two free blind amplitudes (broadband + I-125 template) instead of the fixed curve
t125 = co_b[:, 1]
A2 = np.stack([base_b, t125], axis=1)
amp = np.stack([np.linalg.lstsq(A2 * np.sqrt(wk[i])[:, None], (eb[i] - co_b[:, 0]) * np.sqrt(wk[i]), rcond=None)[0] for i in range(len(day))])
a1, a2 = smooth(amp[:, 0], 10.0), smooth(amp[:, 1], 10.0)
Xd = np.stack([np.stack([one, a2, a1 * base_s[k]], axis=1) for k in range(D.N_SPEC)], axis=1)
report("blind: two fitted amplitudes, 10 d", predict(Xd, ols(Xd, es)))

# science-detector line monitor (I-123, 191 keV) from the full-resolution spectra
ln = pd.read_parquet("D:/NeuBacH/m2/line191.parquet")
z = np.load("D:/NeuBacH/m2/cells.npz")
exp_obs = np.array([e[:11] for e in z["exp_id"]])
s_ln = ln[ln.g == "sci"].set_index("i")
m191 = np.array([np.average(s_ln.line[exp_obs == o], weights=s_ln.live[exp_obs == o]) if (exp_obs == o).any() else np.nan for o in ids])
m191 = m191 / np.nanmean(m191[tr]) - 1
okm = np.isfinite(m191)
print(f"191 keV line per observation: rms {100 * np.nanstd(m191):.1f}%, correlation with blind amplitude {np.corrcoef(m191[okm], d_own[okm])[0, 1]:.2f}")
m191 = np.nan_to_num(m191)
Xd = np.stack([np.stack([one, a125, m191 * base_s[k]], axis=1) for k in range(D.N_SPEC)], axis=1)
co = ols(Xd, es); report("I-125 curve + 191 keV line (science)", predict(Xd, co))
Xd = np.stack([np.stack([one, a125, m191 * base_s[k], lin * base_s[k]], axis=1) for k in range(D.N_SPEC)], axis=1)
report("I-125 + 191 keV line + linear trend", predict(Xd, ols(Xd, es)))
np.savez(f"D:/NeuBacH/m2/{mode}_obs.npz", ids=ids, day=day, part=part, d_own=d_own, a125=a125, m191=m191, base_s=base_s, base_b=base_b, es=es, eb=eb)
