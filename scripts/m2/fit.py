"""Structured model, first version, as a forward test: fitted on the seconds before a cut, scored after it.

    python -I scripts/m2/fit.py <cache dir> <out dir> [--cut 347155200] [--epochs 30] [--monitors veto_s32,large_evt_s32]
                                [--no-states] [--seed 0] [--tag name]

Counts of bin i in a second with live time L:

    L * [ exp( f_i(x) + sum_m g_im * log M_m ) + sum_k w_ik * a_k + c_i ]

- prompt part: f is a small network of where the satellite is and how it points (rigidity, latitude, longitude,
  ascending or not, elevation of the pointing above the Earth's limb, Sun angle, time since and until the SAA):
  inputs that do not leave their range when the orbit decays. M are measured prompt rates (anticoincidence shield,
  large events), entering as a power law, so that outside their range the prediction follows them.
- activation: a_k are the states of the measured dose (scripts/physics_study/dose_states.py), w >= 0.
- c >= 0: what neither follows (sky in the aperture, long-lived and intrinsic radioactivity).
Poisson likelihood, all 39 bins together. Observations are split in blocks of five in time; every ninth block
before the cut is held out to choose the epoch.

Written to <out dir>/<tag>: per_observation.parquet (counts and predictions summed over the good time of every
observation), model.pt, log.json. Scored like scripts/physics_study/dose_forward.py, next to the trees of the
reference and of 0008 on the same observations.
"""
import argparse
import json
import time as clock
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from neubach.data import dataset as D

CUT, QUARTER = 347155200.0, 7889400.0
N = D.N_SPEC
S = [f"s_{i:02d}" for i in range(N)]
P = [f"p_{i:02d}" for i in range(N)]
GEO = ["cor", "lat", "lon", "ascending", "elv", "dye_elv", "sun_ang", "sunshine", "t_saa", "tn_saa"]
kev = D.pi_to_kev(D.SPEC_EDGES)
centre = 0.5 * (kev[:-1] + kev[1:])


def geometry(x, names):
    """Inputs of the prompt network from the columns of the cache: bounded, periodic where they are angles."""
    c = {n: x[:, names.index(n)].astype(np.float64) for n in GEO}
    lon = np.deg2rad(c["lon"])
    cols = [np.log(np.clip(c["cor"], 0.5, None)), c["lat"] / 43.0, np.sin(lon), np.cos(lon), np.sin(2 * lon), np.cos(2 * lon), c["ascending"],
            np.clip(c["elv"], -90, 180) / 90.0, np.clip(c["dye_elv"], -90, 180) / 90.0, c["sun_ang"] / 180.0, c["sunshine"],
            np.log1p(np.clip(c["t_saa"], 0, 2e4) / 300.0), np.log1p(np.clip(c["tn_saa"], 0, 2e4) / 300.0)]
    return np.column_stack(cols).astype(np.float32)


class Model(torch.nn.Module):
    def __init__(self, n_geo, n_mon, n_state, mean_rate, width=128):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(n_geo, width), torch.nn.SiLU(), torch.nn.Linear(width, width), torch.nn.SiLU(),
                                       torch.nn.Linear(width, width), torch.nn.SiLU(), torch.nn.Linear(width, N))
        with torch.no_grad():
            self.net[-1].bias.copy_(torch.log(0.6 * mean_rate))
            self.net[-1].weight.mul_(0.1)
        self.gamma = torch.nn.Parameter(torch.zeros(n_mon, N))
        inv = lambda v: torch.log(torch.expm1(v))                       # noqa: E731, inverse of softplus
        self.w = torch.nn.Parameter(inv(0.3 * mean_rate / max(n_state, 1)).repeat(max(n_state, 1), 1))
        self.c = torch.nn.Parameter(inv(0.1 * mean_rate))
        self.n_state = n_state

    def parts(self, geo, mon, states):
        prompt = torch.exp(self.net(geo) + mon @ self.gamma)
        act = states @ torch.nn.functional.softplus(self.w) if self.n_state else torch.zeros_like(prompt)
        const = torch.nn.functional.softplus(self.c).expand_as(prompt)
        return prompt, act, const

    def forward(self, geo, mon, states):
        return sum(self.parts(geo, mon, states))


def score(counts, pred, rows):
    res = counts[rows].sum(0) / pred[rows].sum(0) - 1
    f = counts[rows].sum(1) / pred[rows].sum(1)
    chi = ((counts[rows] - pred[rows]) ** 2 / np.clip(pred[rows], 1, None)).sum(1)
    chi_f = ((counts[rows] - pred[rows] * f[:, None]) ** 2 / np.clip(pred[rows] * f[:, None], 1, None)).sum(1)
    low = centre < 100
    return {"n": int(rows.sum()), "level": float(res[low].mean()), "rms": float(np.std(res)), "largest": float(np.abs(res - res.mean()).max()),
            "chi2": float(np.median(chi)), "chi2_level_free": float(np.median(chi_f)), "level_scatter": float(np.std(f)), "residual": res.tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cache")
    ap.add_argument("out")
    ap.add_argument("--cut", type=float, default=CUT)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--monitors", default="veto_s32,large_evt_s32")
    ap.add_argument("--no-states", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="v0")
    ap.add_argument("--batch", type=int, default=65536)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--lr-linear", type=float, default=3e-2, help="step of the weights of the states, the constants and the exponents of the monitors")
    a = ap.parse_args()
    cache, out = Path(a.cache), Path(a.out) / a.tag
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = clock.time()
    names = json.load(open(cache / "names.json"))
    feats = names["features"]
    meta = pd.read_parquet(cache / "meta.parquet")
    x = np.load(cache / "x.npy", mmap_mode="r")
    geo = geometry(np.asarray(x[:, [feats.index(n) for n in GEO]]), GEO)
    monitors = [m for m in a.monitors.split(",") if m]
    mon = np.log(np.clip(np.asarray(x[:, [feats.index(m) for m in monitors]], dtype=np.float64), 1e-3, None)).astype(np.float32) if monitors else np.zeros((len(meta), 0), np.float32)
    states = np.zeros((len(meta), 0), np.float32) if a.no_states else np.load(cache / "states.npy")
    y = np.load(cache / "y.npy")
    live = meta.live.to_numpy(np.float32)
    time = meta.time.to_numpy(float)
    # blocks of five observations in time; every ninth block before the cut is the validation
    first = meta.groupby("obsid").time.min().sort_values()
    block = pd.Series(np.arange(len(first)) // 5, index=first.index)
    blk = meta.obsid.map(block).to_numpy()
    start = meta.obsid.map(first).to_numpy()
    before = start < a.cut
    valid = before & (blk % 9 == 5)
    train = before & ~valid
    # scales from the training rows only
    g_mu, g_sd = geo[train].mean(0), geo[train].std(0) + 1e-6
    m_mu = mon[train].mean(0) if monitors else np.zeros(0, np.float32)
    s_mu = states[train].mean(0) if states.shape[1] else np.zeros(0, np.float32)
    mean_rate = torch.tensor(y[train].sum(0) / live[train].sum(), dtype=torch.float32)
    T = lambda v: torch.as_tensor(v, dtype=torch.float32, device=dev)   # noqa: E731
    G, M, A, Y, L = T((geo - g_mu) / g_sd), T(mon - m_mu), T(states / s_mu if states.shape[1] else states), torch.as_tensor(y, device=dev), T(live)
    model = Model(G.shape[1], M.shape[1], A.shape[1], mean_rate).to(dev)
    opt = torch.optim.Adam([{"params": model.net.parameters(), "lr": a.lr}, {"params": [model.gamma, model.w, model.c], "lr": a.lr_linear}])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr, a.lr_linear], total_steps=a.epochs * (int(train.sum()) // a.batch + 1))
    tr, va = torch.as_tensor(np.flatnonzero(train), device=dev), torch.as_tensor(np.flatnonzero(valid), device=dev)
    print(f"{len(meta)} s; train {int(train.sum())} s of {meta.obsid[train].nunique()} observations, validation {int(valid.sum())} s of {meta.obsid[valid].nunique()}, "
          f"after the cut {int((~before).sum())} s of {meta.obsid[~before].nunique()}; device {dev}; loaded in {clock.time() - t0:.0f} s", flush=True)

    def nll(rows):
        lam = model(G[rows], M[rows], A[rows]) * L[rows, None]
        return (lam - Y[rows] * torch.log(lam)).sum() / len(rows)

    def evaluate(rows):
        with torch.no_grad():
            return float(sum(nll(rows[i:i + 262144]) * len(rows[i:i + 262144]) for i in range(0, len(rows), 262144)) / len(rows))

    best, history = (np.inf, None, -1), []
    for epoch in range(a.epochs):
        perm = tr[torch.randperm(len(tr), device=dev)]
        model.train()
        for i in range(0, len(perm), a.batch):
            opt.zero_grad(set_to_none=True)
            loss = nll(perm[i:i + a.batch])
            loss.backward()
            opt.step()
            sched.step()
        model.eval()
        v = evaluate(va)
        history.append(v)
        if v < best[0]:
            best = (v, {k: t.detach().clone() for k, t in model.state_dict().items()}, epoch)
        if epoch % max(1, a.epochs // 8) == 0 or epoch == a.epochs - 1:
            print(f"   epoch {epoch:3d}: validation {v:.5f} (best {best[0]:.5f} at {best[2]}), {clock.time() - t0:.0f} s", flush=True)
    model.load_state_dict(best[1])
    model.eval()
    pred = np.zeros((len(meta), N), np.float32)
    share = np.zeros((len(meta), 3), np.float32)
    with torch.no_grad():
        for i in range(0, len(meta), 262144):
            sl = slice(i, i + 262144)
            p, ac, c = model.parts(G[sl], M[sl], A[sl])
            pred[sl] = ((p + ac + c) * L[sl, None]).cpu().numpy()
            share[sl] = torch.stack([p.sum(1), ac.sum(1), c.sum(1)], 1).cpu().numpy()
    torch.save({"state": best[1], "geo_mu": g_mu, "geo_sd": g_sd, "mon_mu": m_mu, "state_mu": s_mu, "monitors": monitors, "args": vars(a)}, out / "model.pt")

    good = meta.mask_good.to_numpy(bool)
    frame = pd.DataFrame(np.column_stack([y[good], pred[good]]), columns=S + P)
    frame["obsid"], frame["live"] = meta.obsid.to_numpy()[good], live[good]
    per = frame.groupby("obsid", sort=False).sum()
    per["start"] = meta[good].groupby("obsid", sort=False).time.min()
    per.to_parquet(out / "per_observation.parquet")
    per = per[per.live > 1000]
    st = per.start.to_numpy()
    groups = {"valid": np.isin(per.index, meta.obsid[valid].unique()), "near": (st >= a.cut) & (st < a.cut + 3 * QUARTER),
              "far": st >= a.cut + 3 * QUARTER, "last": st >= a.cut + 7 * QUARTER, "next two quarters": (st >= a.cut) & (st < a.cut + 2 * QUARTER)}
    result = {"args": vars(a), "best_epoch": best[2], "validation": history, "kev": centre.tolist(), "scores": {}}
    w = torch.nn.functional.softplus(model.w).detach().cpu().numpy() if A.shape[1] else np.zeros((0, N))
    tot = share[train].sum(0) / share[train].sum()
    print(f"share of the three parts in the training seconds: prompt {tot[0]:.2f}, activation {tot[1]:.2f}, constant {tot[2]:.2f}")
    if monitors:
        print("exponents of the monitors, median over the bins:", {m: round(float(np.median(model.gamma.detach().cpu().numpy()[j])), 2) for j, m in enumerate(monitors)})
    if A.shape[1]:
        print("activation by state, share of the mean rate before the cut (26-100 keV | above 100 keV):",
              {n: "%.2f | %.2f" % (w[j][centre < 100].sum() / mean_rate.numpy()[centre < 100].sum(), w[j][centre >= 100].sum() / mean_rate.numpy()[centre >= 100].sum()) for j, n in enumerate(names["states"])})
    for label, rows in groups.items():
        if rows.sum() < 3:
            continue
        result["scores"][label] = {"model": score(per[S].to_numpy(float), per[P].to_numpy(float), rows)}
    if a.cut == CUT:
        for name, root in (("trees, reference", "D:/NeuBacH/y17_22r"), ("trees, 0008", "D:/NeuBacH/y17_22m")):
            import pyarrow.parquet as pq
            cols = ["obsid", "live", "mask_good", "all_on"] + S + P
            held = [str(v) for v in meta.obsid[valid].unique()]                # their cross-predictions inside the training period
            t = pd.concat([pd.read_parquet(root + "/forward/test_predictions.parquet", columns=cols),
                           pq.read_table(root + "/predictions_any_elevation.parquet", columns=[c for c in cols if c != "all_on"],
                                         filters=[("obsid", "in", held)]).to_pandas().assign(all_on=True)], ignore_index=True)
            t = t[t.mask_good & t.all_on & np.isfinite(t[P[0]])]
            t["obsid"] = t.obsid.astype(str)
            t = t.groupby("obsid", sort=False)[S + P].sum().reindex(per.index)
            for label, rows in groups.items():
                k = rows & np.isfinite(t[S[0]].to_numpy(float))
                if label in result["scores"] and k.sum() >= 3:
                    result["scores"][label][name] = score(t[S].to_numpy(float), t[P].to_numpy(float), k)
    for label, d in result["scores"].items():
        print(label)
        for name, v in d.items():
            print(f"  {name:18s} n {v['n']:3d}  level below 100 keV {100 * v['level']:+6.2f}%, profile: rms {100 * v['rms']:5.2f}%, largest {100 * v['largest']:5.2f}%; "
                  f"chi2 per observation, median {v['chi2']:7.0f}, level free {v['chi2_level_free']:7.0f}; scatter of the level {100 * v['level_scatter']:.2f}%")
    json.dump(result, open(out / "log.json", "w"), indent=1)
    print(f"written {out}, {clock.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
