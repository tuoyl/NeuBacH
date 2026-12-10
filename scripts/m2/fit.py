"""Structured model, first version, as a forward test: fitted on the seconds before a cut, scored after it.

    python -I scripts/m2/fit.py <cache dir> <out dir> [--cut 347155200] [--epochs 30] [--monitors veto_s32,large_evt_s32]
                                [--no-states] [--seed 0] [--tag name] [--exclude <predictions.parquet> <fold>] [--no-compare]

Counts of bin i in a second with live time L:

    L * [ exp( f_i(x) + sum_m g_im * log M_m ) + sum_k w_ik * a_k + c_i ]

- prompt part: f is a small network of where the satellite is and how it points (rigidity, latitude, longitude,
  ascending or not, elevation of the pointing above the Earth's limb, Sun angle, time since and until the SAA):
  inputs that do not leave their range when the orbit decays. M are measured prompt rates (anticoincidence shield,
  large events), entering as a power law, so that outside their range the prediction follows them.
- activation: a_k are the states of the measured dose (scripts/physics_study/dose_states.py), w >= 0.
- c >= 0: what neither follows (sky in the aperture, long-lived and intrinsic radioactivity).
The model itself is neubach.models.structured. Poisson likelihood, all 39 bins together, on the usable time
(mask_wide) of a cache (cache.py; one made with --all also holds the other seconds, which are only predicted).
--exclude: the observations that have this number in the column "fold" of a file of cross-predictions (retrain.py)
take no part in the fit; scripts/m2/predict.py then predicts them with this fit. Observations are split in blocks of five in time; every ninth block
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
from neubach.models import structured as M2

GEO, Model, geometry = M2.GEO, M2.Model, M2.geometry

CUT, QUARTER = 347155200.0, 7889400.0
N = D.N_SPEC
S = [f"s_{i:02d}" for i in range(N)]
P = [f"p_{i:02d}" for i in range(N)]
kev = D.pi_to_kev(D.SPEC_EDGES)
centre = 0.5 * (kev[:-1] + kev[1:])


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
    ap.add_argument("--csi-scale", action="store_true", help="CsI rates divided, per observation, by the median of CsI / shield relative to the training (0022)")
    ap.add_argument("--csi-threshold", type=float, default=0.0, help="with --csi-scale: scales within exp(+-this) are left alone (0023)")
    ap.add_argument("--last", action="store_true", help="keep the state of the last epoch instead of the one with the best validation (0024: the best epoch is set by noise)")
    ap.add_argument("--width", type=int, default=128, help="width of the three layers of the prompt network")
    ap.add_argument("--exclude", nargs=2, metavar=("PREDICTIONS", "FOLD"), help="leave out the observations of this fold of a file of cross-predictions")
    ap.add_argument("--no-compare", action="store_true", help="do not score the trees next to the model")
    ap.add_argument("--const-follow", type=float, default=0.0, help="share of the constant term that goes with the longest dose state (fixed; experiment 0033)")
    ap.add_argument("--no-const", action="store_true", help="no constant term: the long dose states carry what the constant carried (experiment 0033)")
    ap.add_argument("--monitor-activation", default="", help="comma list of prefixes: the monitors that start with one are taken as prompt + activation of their own (sum of the dose states), and only the prompt part enters the prompt term")
    ap.add_argument("--keep-flagged", action="store_true", help="fit also the seconds the cache flags as frozen, faulty or doubled (for a comparison)")
    ap.add_argument("--occulted", type=float, default=None, help="also fit the seconds in which the Earth hides the target: all detectors on, pointing at the target, elevation below minus this many degrees (the elevation is an input: the fit then describes the occulted time instead of leaving it to the edge of predict.py --edge)")
    ap.add_argument("--keep", default="", help="comma list of the flags frozen, box_fault, box_doubled, short_state whose seconds are fitted all the same (for a comparison)")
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
    used = sorted({n for m_ in monitors for n in m_.split("/")})
    xm = np.asarray(x[:, [feats.index(n) for n in used]], dtype=np.float64)
    csi_coef = None
    if a.csi_scale:                    # an instrumental change of the CsI is one factor for a whole observation: take it out, keep the variation in time
        first_ = meta.groupby("obsid").time.transform("min").to_numpy()
        wide_ = meta.mask_wide.to_numpy(bool)
        sub = np.zeros(len(meta), bool)
        sub[::7] = True
        csi_coef = M2.csi_fit(x, feats, wide_ & (first_ < a.cut) & sub)
        log_s = M2.csi_log_scale(x, feats, meta.obsid.to_numpy(), csi_coef, wide_, a.csi_threshold)
        per_obs = pd.Series(log_s).groupby(meta.obsid.to_numpy()).first()
        before_ = pd.Series(first_).groupby(meta.obsid.to_numpy()).first() < a.cut
        print(f"CsI scale per observation: before the cut sd {100 * per_obs[before_].std():.1f}%, range {np.exp(per_obs[before_].min()):.2f}-{np.exp(per_obs[before_].max()):.2f}; "
              f"after the cut {int((~before_).sum())} observations, beyond 10%: {int((per_obs[~before_].abs() > 0.1).sum())}", flush=True)
        xm = M2.csi_scaled(xm, used, log_s)
    mon = M2.monitors(xm, used, monitors)
    states = np.zeros((len(meta), 0), np.float32) if a.no_states else np.load(cache / "states.npy")
    y = np.load(cache / "y.npy")
    live = meta.live.to_numpy(np.float32)
    time = meta.time.to_numpy(float)
    # blocks of five observations in time; every ninth block before the cut is the validation
    first = meta.groupby("obsid").time.min().sort_values()
    block = pd.Series(np.arange(len(first)) // 5, index=first.index)
    blk = meta.obsid.map(block).to_numpy()
    start = meta.obsid.map(first).to_numpy()
    # fitted on the usable time with every input there; the other seconds of a cache made with --all are only predicted
    rows = meta.mask_wide.to_numpy(bool)
    if a.occulted is not None:
        hidden = meta.all_on.to_numpy(bool) & (meta.ang_dist.to_numpy(float) <= 0.04) & (np.asarray(x[:, feats.index("elv")], float) < -a.occulted)
        print(f"occulted seconds (elevation below {-a.occulted:.0f} deg): {int(hidden.sum())} next to {int(rows.sum())} in view", flush=True)
        rows = rows | hidden
    use = rows & (live > 0) & np.isfinite(geo).all(1) & np.isfinite(mon).all(1) & np.isfinite(states).all(1)
    # seconds whose counts or inputs are known to be wrong, or were repaired (kept as a check): a cache of the input table has them
    FLAGGED = ("frozen", "box_fault", "box_doubled", "short_state")
    flagged = np.zeros(len(meta), bool)
    for c in FLAGGED:
        if c in meta and not a.keep_flagged and c not in a.keep.split(","):
            flagged |= meta[c].to_numpy().astype(bool)
    if flagged.any():
        print(f"left out of the fit and of its scores: {int((flagged & use).sum())} usable s of {meta.obsid[flagged & use].nunique()} observations (" + ", ".join(
            f"{c} {int((meta[c].to_numpy().astype(bool) & use).sum())}" for c in FLAGGED if c in meta) + ")", flush=True)
    use &= ~flagged
    left_out = np.zeros(len(meta), bool)
    if a.exclude:
        import pyarrow.parquet as pq
        f = pq.read_table(a.exclude[0], columns=["obsid", "fold"]).to_pandas().drop_duplicates()
        left_out = meta.obsid.isin(set(f.obsid[f.fold == int(a.exclude[1])].astype(str))).to_numpy()
    before = (start < a.cut) & use & ~left_out
    valid = before & (blk % 9 == 5)
    if not valid.any():                    # the left-out fold holds exactly these blocks (the same blocks of five, fold = block % 3)
        valid = before & (blk % 9 == 4)
    train = before & ~valid
    after = (start >= a.cut) & use
    # scales from the training rows only
    g_mu, g_sd = geo[train].mean(0), geo[train].std(0) + 1e-6
    m_mu = mon[train].mean(0) if monitors else np.zeros(0, np.float32)
    s_mu = states[train].mean(0) if states.shape[1] else np.zeros(0, np.float32)
    mean_rate = torch.tensor(y[train].sum(0) / live[train].sum(), dtype=torch.float32)
    T = lambda v: torch.as_tensor(v, dtype=torch.float32, device=dev)   # noqa: E731
    G, M, A, Y, L = T((geo - g_mu) / g_sd), T(mon - m_mu), T(states / s_mu if states.shape[1] else states), torch.as_tensor(y, device=dev), T(live)
    act_mon = tuple(j for j, m_ in enumerate(monitors) if a.monitor_activation and any(m_.startswith(p_) for p_ in a.monitor_activation.split(",")))
    model = Model(G.shape[1], M.shape[1], A.shape[1], mean_rate, width=a.width, const=not a.no_const, follow=a.const_follow, act_mon=act_mon).to(dev)
    opt = torch.optim.Adam([{"params": model.net.parameters(), "lr": a.lr}, {"params": [model.gamma, model.w, model.c] + ([model.v] if model.v is not None else []), "lr": a.lr_linear}])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr, a.lr_linear], total_steps=a.epochs * (int(train.sum()) // a.batch + 1))
    tr, va = torch.as_tensor(np.flatnonzero(train), device=dev), torch.as_tensor(np.flatnonzero(valid), device=dev)
    print(f"{len(meta)} s; train {int(train.sum())} s of {meta.obsid[train].nunique()} observations, validation {int(valid.sum())} s of {meta.obsid[valid].nunique()}, "
          f"after the cut {int(after.sum())} s of {meta.obsid[after].nunique()}, left out {int((left_out & use).sum())} s of {meta.obsid[left_out & use].nunique()}; device {dev}; loaded in {clock.time() - t0:.0f} s", flush=True)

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
    if a.last:
        best = (history[-1], {k: t.detach().clone() for k, t in model.state_dict().items()}, a.epochs - 1)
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
    torch.save({"state": best[1], "geo_mu": g_mu, "geo_sd": g_sd, "mon_mu": m_mu, "state_mu": s_mu, "monitors": monitors, "args": vars(a), "csi_coef": csi_coef, "csi_threshold": a.csi_threshold, "act_mon": list(act_mon)}, out / "model.pt")

    good = meta.mask_good.to_numpy(bool) & use
    # inside an observation: 26-100 keV in bins of 128 s of the good time, scatter beyond counting noise about the observation's own level
    lo21 = slice(0, 21)
    lc = pd.DataFrame({"obsid": meta.obsid.to_numpy()[good], "bin": (time[good] // 128).astype(np.int64), "c": y[good][:, lo21].sum(1), "p": pred[good][:, lo21].sum(1)})
    lc = lc.groupby(["obsid", "bin"], sort=False).sum()
    lc = lc[lc.p > 0]
    def inside(g):
        if len(g) < 8:
            return pd.Series({"lc_excess": np.nan, "lc_bins": 0.0, "lc_beyond": 0.0})
        r = (g.c / g.p) / (g.c.sum() / g.p.sum()) - 1
        return pd.Series({"lc_excess": float(np.sqrt(max(r.var() - (1 / np.clip(g.c, 1, None)).mean(), 0.0))), "lc_bins": float(len(g)), "lc_beyond": float((r.abs() > 0.03).sum())})
    lcs = lc.groupby(level=0, sort=False).apply(inside)
    frame = pd.DataFrame(np.column_stack([y[good], pred[good]]), columns=S + P)
    frame["obsid"], frame["live"] = meta.obsid.to_numpy()[good], live[good]
    per = frame.groupby("obsid", sort=False).sum()
    per["start"] = meta[good].groupby("obsid", sort=False).time.min()
    per.to_parquet(out / "per_observation.parquet")
    per = per[per.live > 1000]
    st = per.start.to_numpy()
    groups = {"valid": np.isin(per.index, meta.obsid[valid].unique()), "left out": np.isin(per.index, meta.obsid[left_out & (start < a.cut)].unique()), "near": (st >= a.cut) & (st < a.cut + 3 * QUARTER),
              "far": st >= a.cut + 3 * QUARTER, "last": st >= a.cut + 7 * QUARTER, "next two quarters": (st >= a.cut) & (st < a.cut + 2 * QUARTER)}
    result = {"args": vars(a), "best_epoch": best[2], "validation": history, "kev": centre.tolist(), "scores": {}}
    w = torch.nn.functional.softplus(model.w).detach().cpu().numpy() if A.shape[1] else np.zeros((0, N))
    tot = share[train].sum(0) / share[train].sum()
    print(f"share of the three parts in the training seconds: prompt {tot[0]:.2f}, activation {tot[1]:.2f}, constant {tot[2]:.2f}")
    if model.v is not None:
        print("activation share of the monitors at their mean rate (sum over the states):", {monitors[j]: round(float(torch.nn.functional.softplus(model.v).sum(0)[k]), 3) for k, j in enumerate(act_mon)})
    if monitors:
        print("exponents of the monitors, median over the bins:", {m: round(float(np.median(model.gamma.detach().cpu().numpy()[j])), 2) for j, m in enumerate(monitors)})
    if A.shape[1]:
        print("activation by state, share of the mean rate before the cut (26-100 keV | above 100 keV):",
              {n: "%.2f | %.2f" % (w[j][centre < 100].sum() / mean_rate.numpy()[centre < 100].sum(), w[j][centre >= 100].sum() / mean_rate.numpy()[centre >= 100].sum()) for j, n in enumerate(names["states"])})
    for label, rows in groups.items():
        if rows.sum() < 3:
            continue
        result["scores"][label] = {"model": score(per[S].to_numpy(float), per[P].to_numpy(float), rows)}
        l_ = lcs.reindex(per.index[rows])
        result["scores"][label]["model"] |= {"lc_excess": float(np.nanmedian(l_.lc_excess)), "lc_beyond_3": float(l_.lc_beyond.sum() / max(l_.lc_bins.sum(), 1))}
    if a.cut == CUT and not a.no_compare:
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
                  f"chi2 per observation, median {v['chi2']:7.0f}, level free {v['chi2_level_free']:7.0f}; scatter of the level {100 * v['level_scatter']:.2f}%"
                  + (f"; inside an observation: excess {100 * v['lc_excess']:.2f}%, bins beyond 3% {100 * v['lc_beyond_3']:.1f}%" if "lc_excess" in v else ""))
    json.dump(result, open(out / "log.json", "w"), indent=1)
    print(f"written {out}, {clock.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
