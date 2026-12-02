"""Component-based levels on the reference of the current model (blind detector, orbit and
particle monitors). The level of every observation is a sum of a few amplitudes measured by
the blind detector, each with the response of the science detectors fitted per bin on the
training observations. Output: levels in units of the blind detector. Usage: obs_study3.py <split>"""
import sys
import numpy as np
import pandas as pd
from scipy.special import erf
from neubach.data import dataset as D
from neubach.models import slow as S

np.set_printoptions(linewidth=250, suppress=True, precision=2)
mode = sys.argv[1]
LAUNCH = 172_108_800.0
TAU = 59.4 / np.log(2)
sc = [f"s_{i:02d}" for i in range(D.N_SPEC)]
df = pd.read_parquet("D:/NeuBacH/m1_csi/table.parquet", columns=["time", "obsid", "live", "live_blind", "blind_on", "mask_wide", "mask_good"] + sc + S.BLIND_BINS)
split = D.split_obsids(df, mode)
fb = np.load(f"D:/NeuBacH/m1_slow/{mode}_ref.npy").astype(float)
h = pd.read_parquet("D:/NeuBacH/m2/history.parquet")
assert (h.time.to_numpy() == df.time.to_numpy()).all() if len(h) == len(df) else True
hist = df[["time"]].merge(h, on="time", how="left")
live, live_b = df.live.to_numpy(float), df.live_blind.to_numpy(float)
wide = (df.mask_wide & df.blind_on).to_numpy()
ids, tm, Xb, Cb, Eb = S.observation_sums(df, df[S.BLIND_BINS].to_numpy(), fb, live_b, wide)
_, _, Xs, Cs, Fs = S.observation_sums(df, df[sc].to_numpy(), fb, live, wide)          # Fs: blind reference over the science exposure
hc = ["histm_3h", "histm_20h", "histm_6d"]
_, _, _, Hs, _ = S.observation_sums(df, hist[hc].to_numpy() * live[:, None], np.zeros((len(df), 3)), live, wide)
Hm = Hs / Xs[:, None]
part = pd.Series(split.to_numpy(), index=df.obsid.to_numpy()).groupby(level=0).first().loc[ids].to_numpy()
day = (tm - LAUNCH) / 86400
tr = part == "train"
NB, NO = D.N_SPEC, len(day)
kev = D.pi_to_kev(D.SPEC_EDGES)
eb = (Cb - Eb) / Xb[:, None]
base_b = Eb[tr].sum(0) / Xb[tr].sum()


def template(mu):
    s = 0.585 * np.sqrt(mu)
    return np.diff(0.5 * (1 + erf((kev - mu) / (s * np.sqrt(2)))))


tK, tL = template(67.3), template(39.9)
free = (tK + tL) < 0.02
wk = 1 / np.maximum(Cb / Xb[:, None] ** 2, 1e-12)
cb = (eb[tr] * Xb[tr][:, None]).sum(0) / Xb[tr].sum()
d_own = (wk * (eb - cb) * base_b)[:, free].sum(1) / (wk * base_b ** 2)[:, free].sum(1)
# second amplitude: what the bins of the I-125 lines do beyond the broadband amplitude
line_t = (tK + tL) / (tK + tL).sum()
res = eb - cb - np.outer(d_own, base_b)
l_own = (wk * res * line_t)[:, ~free].sum(1) / (wk * line_t ** 2)[:, ~free].sum(1)


def smooth(v, sigma, linear=False):
    out, _ = S.slow_level(tm, Xb, (v * Xb)[:, None], np.zeros((NO, 1)), sigma_days=sigma, linear=linear)
    return out[:, 0]


d_slow, d_10 = smooth(d_own, 60.0, linear=True), smooth(d_own, 10.0)
l_10 = smooth(l_own, 10.0)
d_30, l_30, d_5, l_5 = smooth(d_own, 30.0), smooth(l_own, 30.0), smooth(d_own, 5.0), smooth(l_own, 5.0)
l_slow = smooth(l_own, 60.0, linear=True)
a125c = (1 - np.exp(-day / TAU)); a125c = a125c - np.average(a125c[tr], weights=Xs[tr])
Hn = Hm / Hm[tr].mean(0) - 1
print(f"{mode}: blind amplitude rms {100 * d_own.std():.2f}%, own minus slow rms {100 * (d_own - d_slow).std():.2f}%, 10 d minus slow {100 * (d_10 - d_slow).std():.2f}%; line amplitude (10 d) rms {l_10.std():.3f}, trend: train mean {l_10[tr].mean():+.3f}, last third {l_10[day > np.quantile(day, 0.67)].mean():+.3f}")


def levels(regs_bin, regs_shape=()):
    """regs_bin: [obs] amplitudes, each acting on the base spectrum with a response per bin;
    regs_shape: [obs, bin] terms with a response per bin. Returns the level [obs, bin] in blind units."""
    lev = np.zeros((NO, NB)); resp = np.zeros((NB, len(regs_bin) + len(regs_shape)))
    for k in range(NB):
        cols = [Fs[:, k] / Xs] + [v * base_b[k] for v in regs_bin] + [v[:, k] for v in regs_shape]
        A = np.stack(cols, axis=1)
        w = Xs[tr] / np.sqrt(np.maximum(Cs[tr, k], 25.0))
        co, *_ = np.linalg.lstsq(A[tr] * w[:, None], (Cs[tr, k] / Xs[tr]) * w, rcond=None)
        resp[k] = co[1:] / co[0]
        lev[:, k] = A[:, 1:] @ resp[k]
    return lev, resp


out = {}
L10, _ = S.slow_level(tm, Xb, Cb, Eb, sigma_days=10.0)
out["cur"] = L10
for name, rb, rs in (("A", [d_slow, d_own - d_slow], []), ("B", [d_slow, d_10 - d_slow], []), ("C", [d_slow, d_10 - d_slow, d_own - d_10], []),
                     ("E", [d_slow, d_own - d_slow, a125c], []), ("T", [d_slow, d_own - d_slow], [np.outer(a125c, tK + 0.5 * tL)]),
                     ("L", [d_slow, d_10 - d_slow, d_own - d_10], [np.outer(l_10, line_t)]),
                     ("H", [d_slow, d_10 - d_slow, d_own - d_10, Hn[:, 0], Hn[:, 1], Hn[:, 2]], []),
                     ("S", [d_10], [np.outer(l_10, line_t)]),
                     ("S2", [d_slow, d_10 - d_slow], [np.outer(l_10, line_t)]),
                     ("S3", [d_10], []),
                     ("S4", [d_30], [np.outer(l_30, line_t)]),
                     ("S5", [d_5], [np.outer(l_5, line_t)]),
                     ("S6", [d_10], [np.outer(l_10, tK / tK.sum()), np.outer(l_10, tL / tL.sum())]),
                     ("S7", [d_slow], [np.outer(l_slow, line_t)])):
    out[name], resp = levels(rb, rs)
    print(f"{name}: responses per bin (median over bins) {np.median(resp, axis=0).round(2)}; in 64-73 keV {resp[13:16].mean(0).round(2)}; 100-150 keV {resp[22:29].mean(0).round(2)}")
out["R2"] = cb + np.outer(d_10, base_b) + np.outer(l_10, line_t)      # the two amplitudes at unit response
out["R1"] = cb + np.outer(d_10, base_b)
print('rank-2 level against the per-bin level: rms difference in % of the rate per bin', (100 * (out['R2'] - L10).std(0) / base_b).round(1))
np.savez(f"D:/NeuBacH/m2/{mode}_levels.npz", ids=ids, **out)
