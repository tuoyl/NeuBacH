"""Physics-constrained slow terms: I-125 as a fixed spectral template times the 59.4 d curve,
and one broadband amplitude from the blind detector. Usage: obs_study2.py <split>"""
import sys
import numpy as np
import pandas as pd
from scipy.special import erf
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
es, eb = (Cs - Es) / Xs[:, None], (Cb - Eb) / Xb[:, None]
base_s, base_b = Es[tr].sum(0) / Xs[tr].sum(), Eb[tr].sum(0) / Xb[tr].sum()
kev = D.pi_to_kev(D.SPEC_EDGES)
low = kev[1:] <= 102.5
gpos = {o: i for i, o in enumerate(idg)}
gi = np.array([gpos.get(o, -1) for o in ids])
ev = {p: (part == p) & (gi >= 0) & (np.where(gi >= 0, Xg[np.maximum(gi, 0)], 0) >= 300) for p in ("valid", "test")}
NB, NO = D.N_SPEC, len(day)


def template(mu):
    """Share of a Gaussian line in every spectral bin; width from the resolution, sigma = 0.585 sqrt(E)."""
    s = 0.585 * np.sqrt(mu)
    cdf = 0.5 * (1 + erf((kev - mu) / (s * np.sqrt(2))))
    return np.diff(cdf)


tK, tL = template(67.3), template(39.9)
a125 = 1 - np.exp(-day / TAU)
a125c = a125 - np.average(a125[tr], weights=Xs[tr])
one = np.ones(NO)
# broadband amplitude of the blind detector from the bins without I-125 lines
free = (tK + tL) < 0.02
wk = 1 / np.maximum(Cb / Xb[:, None] ** 2, 1e-12)
cb = (eb[tr] * Xb[tr][:, None]).sum(0) / Xb[tr].sum()
d_own = (wk * (eb - cb) * base_b)[:, free].sum(1) / (wk * base_b ** 2)[:, free].sum(1)
d_err = 1 / np.sqrt((wk * base_b ** 2)[:, free].sum(1))


def smooth(v, sigma, linear=False):
    out, _ = S.slow_level(tm, Xb, (v * Xb)[:, None], np.zeros((NO, 1)), sigma_days=sigma, linear=linear)
    return out[:, 0]


d_slow, d_10 = smooth(d_own, 60.0, linear=True), smooth(d_own, 10.0)
print(f"{mode}: train {tr.sum()}, valid {ev['valid'].sum()}, test {ev['test'].sum()} observations; bins without I-125: {free.sum()}; blind amplitude rms {100 * d_own.std():.2f}% (Poisson {100 * np.median(d_err):.2f}%), "
      f"slow part at the end of training {100 * d_slow[tr][np.argmax(day[tr])]:+.1f}%, test mean {100 * d_slow[part == 'test'].mean():+.1f}%")


def fit(per_bin, shared):
    """Weighted least squares over all bins at once. per_bin: list of [obs] regressors with one
    coefficient per bin (times base_s); shared: list of [obs, bin] regressors with one coefficient."""
    npb = 1 + len(per_bin)
    P = NB * npb + len(shared)
    rows = np.flatnonzero(tr)
    A = np.zeros((len(rows) * NB, P)); y = np.zeros(len(rows) * NB); w = np.zeros(len(rows) * NB)
    for r, i in enumerate(rows):
        for k in range(NB):
            q = r * NB + k
            A[q, k * npb] = 1
            for j, v in enumerate(per_bin):
                A[q, k * npb + 1 + j] = v[i] * base_s[k]
            for j, v in enumerate(shared):
                A[q, NB * npb + j] = v[i, k]
            y[q] = es[i, k]
            w[q] = Xs[i] / np.sqrt(max(Cs[i, k], 25.0))        # 1/sigma of the excess rate
    co, *_ = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)
    pb = co[:NB * npb].reshape(NB, npb)
    sh = co[NB * npb:]
    pred = pb[:, 0][None, :] + sum(np.outer(v, pb[:, 1 + j] * base_s) for j, v in enumerate(per_bin)) + sum(sh[j] * v for j, v in enumerate(shared))
    return pred, pb, sh


def report(name, pred):
    line = f"{name:46s}"
    out = {}
    for p in ("valid", "test"):
        m = ev[p]
        if m.sum() < 5:
            continue
        o = Cg[gi[m]]
        q = Eg[gi[m]] + pred[m] * Xg[gi[m]][:, None]
        bias, sys_ = [], []
        for k in range(NB):
            r = intrinsic_dispersion((o[:, k] - q[:, k]) / q[:, k], np.sqrt(np.maximum(q[:, k], 1)) / q[:, k])
            bias.append(100 * r.bias); sys_.append(100 * r.sigma_sys)
        bias, sys_ = np.array(bias), np.array(sys_)
        d = (o[:, low].sum(1) - q[:, low].sum(1)) / q[:, low].sum(1)
        r = intrinsic_dispersion(d, np.sqrt(q[:, low].sum(1)) / q[:, low].sum(1))
        line += f" | {p}: bias rms {np.sqrt((bias ** 2).mean()):.2f} (<100: {np.sqrt((bias[low] ** 2).mean()):.2f}) sys med {np.median(sys_):.2f} (<100: {np.median(sys_[low]):.2f}); 26-100: {100 * r.bias:+.2f}/{100 * r.sigma_sys:.2f}"
        out[p] = bias
    print(line, flush=True)
    return out


K, L = np.outer(a125c, tK), np.outer(a125c, tL)
models = {}
L10, _ = S.slow_level(tm, Xb, Cb, Eb, sigma_days=10.0)
models["current: blind level per bin, 10 d"] = (L10 * base_s / base_b + (es[tr] * Xs[tr][:, None]).sum(0) / Xs[tr].sum() - ((L10 * base_s / base_b)[tr] * Xs[tr][:, None]).sum(0) / Xs[tr].sum(), None, None)
models["A  I-125 template + slow + day (own)"] = fit([d_slow, d_own - d_slow], [K, L])
models["B  I-125 template + slow + day (10 d)"] = fit([d_slow, d_10 - d_slow], [K, L])
models["C  I-125 template + slow + 10 d + own"] = fit([d_slow, d_10 - d_slow, d_own - d_10], [K, L])
models["D  as A without the I-125 term"] = fit([d_slow, d_own - d_slow], [])
models["E  as A, I-125 free per bin"] = fit([d_slow, d_own - d_slow, a125c], [])
models["F  I-125 template + one amplitude (10 d)"] = fit([d_10], [K, L])
models["G  I-125 template + one amplitude (own)"] = fit([d_own], [K, L])
for name, (pred, pb, sh) in models.items():
    b = report(name, pred)
    if sh is not None and len(sh):
        tot = sh[0] * tK + sh[1] * tL
        print(f"      I-125 at saturation: K line {sh[0]:.2f}, L/escape {sh[1]:.2f} counts/s (17 det); ratio {sh[1] / sh[0]:.2f}; share of the 64-73 keV bins at saturation {100 * tot[13:16].sum() / base_s[13:16].sum():.0f}%, of 38-44 keV {100 * tot[4:6].sum() / base_s[4:6].sum():.0f}%")
    if name.startswith("A"):
        print("      response to the slow part:", pb[:, 1].round(2)); print("      response to the day part: ", pb[:, 2].round(2))
        print("      test bias per bin:", b.get("test", np.zeros(1)).round(1))
np.savez(f"D:/NeuBacH/m2/{mode}_excess.npz", ids=ids, **{f"pred_{n[0]}": m[0] for n, m in models.items() if n[1] == " "}, current=models["current: blind level per bin, 10 d"][0],
         day=day, part=part, d_own=d_own, d_slow=d_slow, d_10=d_10)
