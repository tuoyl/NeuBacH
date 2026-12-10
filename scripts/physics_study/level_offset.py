"""What the level offset of an observation is (line L9, a diagnosis: no card, no fit of the model).

    python -I scripts/physics_study/level_offset.py [--run D:/NeuBacH/runs/0052-unified-against-trees] [--out out/harness/level_offset]

On blank sky the direct output of the unified model is off by a common factor per observation whose first direction over
the 39 bins is not flat (strong at 160 - 210 keV, weak in the 63 - 76 keV lines). The user rejected a level set from a
band of the observation itself, so only information no source reaches counts. This script reads, per observation and per
stretch of good time inside an observation:

  1  the amplitude a of that first direction; whether it is constant inside an observation; its correlation time
  2  how much of the variance of a(obs) source-free quantities explain, cross-validated by batch (ridge, no trees)
  3  why the residual of the blind detector wanders, and whether, once cleaned, it shares a(obs)
  4  whether a is a bias that depends on the conditions of a stretch, averaged differently per observation

Thresholds, written before the script was run on the data:
  PROMISING  a group of regressors is a handle worth a card at a cross-validated explained share of 0.30 or more
  CONSTANT   a is "of the observation" if the stretches inside an observation carry at most 0.25 of the variance of the
             stretch amplitudes beyond counting
  SHARED     the blind detector shares the activation if its cleaned high band correlates with a(obs) at 0.30 or more

Inputs: the cross-predictions of the baseline (per second), the table (monitors, activation states, housekeeping), the
all-day particle-monitor telemetry (doses of the SAA passages, from 2019 on), scorecard.json of the run (the unflagged
blank-sky observations of the two suites and the product's level). Direct output: no tie, no occultation correction.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from neubach.data import dataset as D  # noqa: E402

PROMISING, CONSTANT, SHARED = 0.30, 0.25, 0.30
GAP, MIN_STRETCH = 300, 300                       # s: a stretch ends at a gap longer than this; shorter stretches are not read alone
PRED = Path("E:/NeuBacH/m2_allm1/cross_live/test_predictions.parquet")
TABLE = Path("D:/NeuBacH/y17_25r/table.parquet")
HK = Path("D:/NeuBacH/hk_server")
NB = 39
KEV = D.pi_to_kev(D.SPEC_EDGES)
MID = np.sqrt(KEV[:-1] * KEV[1:])
LOW = np.arange(NB) < 21
S, P, SB = [f"s_{i:02d}" for i in range(NB)], [f"p_{i:02d}" for i in range(NB)], [f"sb_{i:02d}" for i in range(NB)]
PCOLS = ["live", "live_blind", "t_saa", "tn_saa", "cor", "elv", "blind_lo", "blind_lo_pred", "blind_hi", "blind_hi_pred"]
ACT = [f"act_{i:02d}" for i in range(12)]
CSI = [f"csi_b{i}" for i in range(5, 9)] + [f"csia_b{i}" for i in range(5, 9)]          # 125 - 220 keV
TCOLS = ACT + CSI + ["pm", "veto", "large_evt", "temp_det", "temp_veto", "hv_det", "lat", "alt", "ascending", "sunshine", "live_blind", "live",
                     "blind_100-150", "blind_50-80", "blind_30-50"]


def observations(run: Path) -> tuple[list, dict]:
    card = json.loads((run / "scorecard.json").read_text(encoding="utf-8"))
    suites = card.get("suites") or card.get("details") or card
    ids, product, trees = [], {}, {}
    for name in ("blank", "blank_new"):
        for r in suites[name]["cases"]["trees"]["observations"]:
            if not r["flags"] and r["obsid"] not in trees:
                ids.append(r["obsid"]); trees[r["obsid"]] = 100 * r["residual"]["26-100"]
        for r in suites[name]["cases"]["product"]["observations"]:
            if not r["flags"]:
                product[r["obsid"]] = 100 * r["residual"]["26-100"]
    return ids, {"product": product, "trees": trees}


def stretches(ids: list) -> dict:
    """Per observation the first and last second of every stretch of good time, and the index of its first stretch."""
    code = {o: i for i, o in enumerate(ids)}
    parts = []
    for b in pq.ParquetFile(PRED).iter_batches(batch_size=1_000_000, columns=["obsid", "time", "mask_good", "short_state", "box_fault"]):
        d = b.to_pandas()
        d = d[d.mask_good & ~d.short_state & ~d.box_fault]
        c = d.obsid.map(code)
        parts.append(pd.DataFrame({"c": c[c.notna()].astype(int), "time": d.time[c.notna()]}))
    d = pd.concat(parts).sort_values(["c", "time"])
    out, base = {}, 0
    for c, t in d.groupby("c").time:
        t = t.to_numpy()
        cut = np.flatnonzero(np.diff(t) > GAP)
        start, end = t[np.r_[0, cut + 1]], t[np.r_[cut, len(t) - 1]]
        out[int(c)] = (start, end, base)
        base += len(start)
    out["n"] = base
    return out


def assign(c: np.ndarray, time: np.ndarray, st: dict) -> np.ndarray:
    g = np.full(len(c), -1)
    for k in np.unique(c):
        if k < 0 or k not in st:
            continue
        s = c == k
        start, end, base = st[k]
        i = np.searchsorted(start, time[s], "right") - 1
        ok = (i >= 0) & (time[s] <= end[np.clip(i, 0, None)])
        g[s] = np.where(ok, base + i, -1)
    return g


def aggregate(ids: list, st: dict) -> dict:
    code = {o: i for i, o in enumerate(ids)}
    n = st["n"]
    cols = PCOLS + S + P + SB
    tot = np.zeros((n, len(cols))); cnt = np.zeros(n); tsum = np.zeros(n)
    pf = pq.ParquetFile(PRED)
    for k in range(pf.metadata.num_row_groups):
        d = pf.read_row_group(k, columns=["obsid", "time", "mask_good", "short_state", "box_fault"] + cols).to_pandas()
        d = d[d.mask_good & ~d.short_state & ~d.box_fault]
        c = d.obsid.map(code).fillna(-1).astype(int).to_numpy()
        g = assign(c, d.time.to_numpy(), st)
        x = d[cols].to_numpy(float)
        ok = (g >= 0) & np.isfinite(x).all(1)
        np.add.at(tot, g[ok], x[ok]); np.add.at(cnt, g[ok], 1); np.add.at(tsum, g[ok], d.time.to_numpy(float)[ok])
        print(f"  predictions, row group {k + 1} of {pf.metadata.num_row_groups}", flush=True)
    r = {c_: tot[:, i] for i, c_ in enumerate(PCOLS)}
    r.update(s=tot[:, len(PCOLS):len(PCOLS) + NB], p=tot[:, len(PCOLS) + NB:len(PCOLS) + 2 * NB], sb=tot[:, len(PCOLS) + 2 * NB:], seconds=cnt,
             tmean=tsum / np.maximum(cnt, 1))
    tt = np.zeros((n, len(TCOLS))); tc = np.zeros((n, len(TCOLS)))
    pf = pq.ParquetFile(TABLE)
    for k in range(pf.metadata.num_row_groups):
        d = pf.read_row_group(k, columns=["obsid", "time", "mask_good"] + TCOLS).to_pandas()
        d = d[d.mask_good]
        c = d.obsid.map(code).fillna(-1).astype(int).to_numpy()
        g = assign(c, d.time.to_numpy(), st)
        x = d[TCOLS].to_numpy(float)
        ok = g >= 0
        fin = np.isfinite(x)
        np.add.at(tt, g[ok], np.where(fin, x, 0.0)[ok]); np.add.at(tc, g[ok], fin[ok].astype(float))
        print(f"  table, row group {k + 1} of {pf.metadata.num_row_groups}", flush=True)
    for i, c_ in enumerate(TCOLS):
        r["t_" + c_] = tt[:, i]; r["n_" + c_] = tc[:, i]
    obs = np.empty(n, int); start = np.empty(n); end = np.empty(n)
    for c, v in st.items():
        if c == "n":
            continue
        a, b, base = v
        obs[base:base + len(a)] = c; start[base:base + len(a)] = a; end[base:base + len(a)] = b
    r.update(obs=obs, start=start, end=end)
    return r


def saa_passages() -> pd.DataFrame:
    """End time and dose (particle-monitor counts, summed) of every passage of the SAA in the all-day telemetry."""
    T, PM, IN = [], [], []
    for f in sorted(glob.glob(str(HK / "*.parquet"))):
        d = pq.read_table(f, columns=["t", "pm0", "pm1", "pm2", "saa"]).to_pandas()
        T.append(d.t.to_numpy(float)); PM.append(d[["pm0", "pm1", "pm2"]].to_numpy(float).mean(1)); IN.append(d.saa.to_numpy(float) > 0.5)
    t, pm, inside = np.concatenate(T), np.concatenate(PM), np.concatenate(IN)
    o = np.argsort(t, kind="stable"); t, pm, inside = t[o], pm[o], inside[o]
    dt = np.clip(np.diff(t, append=t[-1] + 10), 0, 30)
    t, pm, dt = t[inside], pm[inside], dt[inside]
    label = np.cumsum(np.r_[0, np.diff(t) > 600])
    g = pd.DataFrame({"l": label, "t": t, "dose": pm * dt}).groupby("l").agg(end=("t", "max"), begin=("t", "min"), dose=("dose", "sum"))
    return g[g.dose > 0].reset_index(drop=True)


# ---------------------------------------------------------------- small statistics

def first_direction(F: np.ndarray, V: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    C = np.cov(F.T) - np.diag(V.mean(0))
    w, U = np.linalg.eigh(C)
    u = U[:, -1] * np.sign(U[:, -1].sum())
    return u / u.mean(), float(w[-1] / np.trace(C)), w[::-1] / np.trace(C)


def project(F: np.ndarray, V: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    w = (u * u / V).sum(1)
    return (F * u / V).sum(1) / w, 1 / np.sqrt(w)


def corr(x, y, groups=None, rounds=400, seed=3) -> dict:
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = np.asarray(x)[ok], np.asarray(y)[ok]
    if len(x) < 8:
        return {"r": None, "error": None, "n": int(len(x))}
    r = float(np.corrcoef(x, y)[0, 1])
    if groups is None:
        return {"r": r, "error": float((1 - r * r) / np.sqrt(len(x) - 2)), "n": int(len(x))}
    g = np.asarray(groups)[ok]
    ug, inv = np.unique(g, return_inverse=True)
    rng = np.random.default_rng(seed)
    members = [np.flatnonzero(inv == k) for k in range(len(ug))]
    rs = []
    for _ in range(rounds):
        i = np.concatenate([members[k] for k in rng.integers(0, len(ug), len(ug))])
        rs.append(np.corrcoef(x[i], y[i])[0, 1])
    return {"r": r, "error": float(np.nanstd(rs)), "n": int(len(x)), "batches": int(len(ug))}


def cv_share(X: np.ndarray, y: np.ndarray, groups: np.ndarray, alphas=(0.003, 0.03, 0.3, 3.0), folds: int = 8, seed: int = 1) -> dict:
    """Share of the variance of y explained out of fold (folds made of whole batches), ridge on standardised columns; the
    best of four strengths is reported (slightly optimistic). Error: batches resampled."""
    X = np.atleast_2d(X.T).T
    ok = np.isfinite(X).all(1) & np.isfinite(y)
    X, y, g = X[ok], y[ok], np.asarray(groups)[ok]
    if len(y) < 40:
        return {"share": None, "error": None, "n": int(len(y))}
    ug, inv = np.unique(g, return_inverse=True)
    rng = np.random.default_rng(seed)
    f = (rng.permutation(len(ug)) % folds)[inv]
    best = None
    for al in alphas:
        pred, base = np.empty(len(y)), np.empty(len(y))
        for j in range(folds):
            tr, te = f != j, f == j
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-12
            A, ym = (X[tr] - mu) / sd, y[tr].mean()
            w = np.linalg.solve(A.T @ A + al * len(A) * np.eye(A.shape[1]), A.T @ (y[tr] - ym))
            pred[te], base[te] = ((X[te] - mu) / sd) @ w + ym, ym
        share = 1 - ((y - pred) ** 2).sum() / ((y - base) ** 2).sum()
        if best is None or share > best[0]:
            best = (share, al, pred, base)
    share, al, pred, base = best
    em = np.bincount(inv, (y - pred) ** 2, len(ug)); eb = np.bincount(inv, (y - base) ** 2, len(ug))
    bs = []
    for _ in range(400):
        i = rng.integers(0, len(ug), len(ug))
        bs.append(1 - em[i].sum() / eb[i].sum())
    return {"share": float(share), "error": float(np.std(bs)), "n": int(len(y)), "batches": int(len(ug)), "columns": int(X.shape[1]), "ridge": al}


def random_effects(v: np.ndarray, sig: np.ndarray, g: np.ndarray) -> dict:
    """Variance of v beyond its counting error sig, split between groups and inside them (groups of two or more)."""
    ug, inv, n = np.unique(g, return_inverse=True, return_counts=True)
    keep = n[inv] >= 2
    v, sig, inv = v[keep], sig[keep], inv[keep]
    ug2, inv, n = np.unique(inv, return_inverse=True, return_counts=True)
    m = np.bincount(inv, v) / n
    within = ((v - m[inv]) ** 2).sum() / (len(v) - len(n)) - (sig ** 2).mean()
    n0 = (len(v) - (n ** 2).sum() / len(v)) / (len(n) - 1)
    between = ((n * (m - v.mean()) ** 2).sum() / (len(n) - 1) - ((v - m[inv]) ** 2).sum() / (len(v) - len(n))) / n0
    within, between = max(within, 0.0), max(between, 0.0)
    return {"stretches": int(len(v)), "observations": int(len(n)), "sd_between": float(np.sqrt(between)), "sd_inside_beyond_counting": float(np.sqrt(within)),
            "counting_sd": float(np.sqrt((sig ** 2).mean())), "share_inside": float(within / (within + between)) if within + between > 0 else None}


def running(t: np.ndarray, v: np.ndarray, days: float = 15.0, least: int = 5) -> np.ndarray:
    """Median of v over the other observations within +-days."""
    out = np.full(len(v), np.nan)
    for i in range(len(v)):
        s = (np.abs(t - t[i]) < days * 86400) & np.isfinite(v)
        s[i] = False
        if s.sum() >= least:
            out[i] = np.median(v[s])
    return out


def by_group(key: np.ndarray, n: int, *arrays) -> list:
    return [np.bincount(key, a, n) if a.ndim == 1 else np.stack([np.bincount(key, a[:, j], n) for j in range(a.shape[1])], 1) for a in arrays]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, default=Path("D:/NeuBacH/runs/0052-unified-against-trees"))
    ap.add_argument("--out", type=Path, default=Path("out/harness/level_offset"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    ids, card = observations(a.run)
    cache = a.out / "stretches.npz"
    if cache.exists():
        r = dict(np.load(cache, allow_pickle=False))
    else:
        st = stretches(ids)
        r = aggregate(ids, st)
        np.savez_compressed(cache, **r)
    n_obs = len(ids)
    out = {"thresholds": {"promising": PROMISING, "constant": CONSTANT, "shared": SHARED, "gap_s": GAP, "least_stretch_s": MIN_STRETCH},
           "sample": {"run": str(a.run), "observations_listed": n_obs, "rows": "mask_good, not in the state of short pulses, box not at fault, prediction finite",
                      "stretches": int(len(r["obs"])), "seconds": float(r["seconds"].sum()), "first_second": float(r["start"].min()), "last_second": float(r["end"].max())}}

    # ------------------------------------------------------------ per observation and per stretch
    ob = r["obs"]
    so, po, sbo, sec, live_b = by_group(ob, n_obs, r["s"], r["p"], r["sb"], r["seconds"], r["live_blind"])
    have = (sec > 500) & (po > 0).all(1)
    oi = np.flatnonzero(have)
    F, V = 100 * (so[oi] / po[oi] - 1), 1e4 * so[oi] / po[oi] ** 2
    u, share1, shares = first_direction(F, V)
    amp, amp_err = project(F, V, u)
    level = 100 * (so[oi][:, LOW].sum(1) / po[oi][:, LOW].sum(1) - 1)
    t_obs = (np.bincount(ob, r["tmean"] * r["seconds"], n_obs) / np.maximum(sec, 1))[oi]
    order = np.argsort(t_obs)
    batch = np.empty(len(oi), int); batch[order] = np.cumsum(np.r_[0, np.diff(t_obs[order]) > 86400.0])
    names = [ids[i] for i in oi]
    sc = np.array([card["trees"].get(o, np.nan) for o in names]); prod = np.array([card["product"].get(o, np.nan) for o in names])
    out["direction"] = {"observations": int(len(oi)), "batches": int(batch.max() + 1), "share_of_variance_beyond_counting": share1, "next_two": [float(x) for x in shares[1:3]],
                        "by_bin": {f"{m:.0f}": float(v) for m, v in zip(MID, u)}, "mean_26-100": float(u[LOW].mean()), "mean_100-258": float(u[~LOW].mean()),
                        "amplitude_sd": float(amp.std(ddof=1)), "amplitude_counting_error_median": float(np.median(amp_err)),
                        "level_26-100_sd": float(level.std(ddof=1)), "correlation_amplitude_level": float(np.corrcoef(amp, level)[0, 1]),
                        "check_against_the_scorecard_direct_output": {"correlation": float(np.corrcoef(level[np.isfinite(sc)], sc[np.isfinite(sc)])[0, 1]),
                                                                    "rms_difference": float(np.sqrt(np.nanmean((level - sc) ** 2)))}}
    print("first direction", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out["direction"].items() if k != "by_bin"})

    pos = np.full(n_obs, -1); pos[oi] = np.arange(len(oi))
    sk = (r["seconds"] >= MIN_STRETCH) & (pos[ob] >= 0) & (r["p"] > 0).all(1)
    Fs, Vs = 100 * (r["s"][sk] / r["p"][sk] - 1), 1e4 * np.maximum(r["s"][sk], 1) / r["p"][sk] ** 2
    a_s, e_s = project(Fs, Vs, u)
    o_s = pos[ob[sk]]
    tsaa_s, tn_s, cor_s = (r[c][sk] / r["seconds"][sk] for c in ("t_saa", "tn_saa", "cor"))
    tm_s, sec_s = r["tmean"][sk], r["seconds"][sk]

    def tmean(c):
        return (r["t_" + c] / np.maximum(r["n_" + c], 1))

    asc_s = tmean("ascending")[sk]
    q1 = {"stretches": int(sk.sum()), "per_observation_median": float(np.median(np.bincount(o_s, minlength=len(oi))))}
    q1["variance"] = random_effects(a_s, e_s, o_s)
    q1["constant_inside_an_observation"] = bool(q1["variance"]["share_inside"] is not None and q1["variance"]["share_inside"] <= CONSTANT)
    wmean = np.bincount(o_s, a_s / e_s ** 2, len(oi)) / np.maximum(np.bincount(o_s, 1 / e_s ** 2, len(oi)), 1e-12)
    many = np.bincount(o_s, minlength=len(oi))[o_s] >= 2
    dev = (a_s - wmean[o_s])[many]

    def slope(x):
        x = x[many] - (np.bincount(o_s[many], x[many], len(oi)) / np.maximum(np.bincount(o_s[many], minlength=len(oi)), 1))[o_s[many]]
        w = 1 / (e_s[many] ** 2 + q1["variance"]["sd_inside_beyond_counting"] ** 2 + 1e-9)
        b = (w * x * dev).sum() / (w * x * x).sum()
        return float(b), float(1 / np.sqrt((w * x * x).sum()))

    first = np.full(len(oi), np.inf); np.minimum.at(first, o_s, tm_s)
    q1["slope_inside_per_1000_s_since_saa"] = dict(zip(("value", "error"), slope(tsaa_s / 1000)))
    q1["slope_inside_per_hour_into_the_observation"] = dict(zip(("value", "error"), slope((tm_s - first[o_s]) / 3600)))
    last = np.full(len(oi), -np.inf); np.maximum.at(last, o_s, tm_s)
    q1["span_hours_median"] = float(np.median((last - first)[np.isfinite(last - first)] / 3600))
    edges = [0, 1500, 3000, 6000, 12000, 1e9]
    q1["amplitude_by_time_since_saa"] = []
    for lo_, hi_ in zip(edges[:-1], edges[1:]):
        s = (tsaa_s >= lo_) & (tsaa_s < hi_)
        per = np.bincount(o_s[s], a_s[s], len(oi)) / np.maximum(np.bincount(o_s[s], minlength=len(oi)), 1)
        k = np.bincount(o_s[s], minlength=len(oi)) > 0
        q1["amplitude_by_time_since_saa"].append({"from_s": lo_, "to_s": hi_, "stretches": int(s.sum()), "mean": float(per[k].mean()) if k.any() else None,
                                                  "error": float(per[k].std(ddof=1) / np.sqrt(k.sum())) if k.sum() > 2 else None})
    gaps = [0, 6, 12, 24, 72, 240, 720, 2400]
    d0 = amp - amp.mean()
    i, j = np.triu_indices(len(oi), 1)
    gap_h = np.abs(t_obs[i] - t_obs[j]) / 3600
    q1["correlation_against_gap"] = []
    for lo_, hi_ in zip(gaps[:-1], gaps[1:]):
        s = (gap_h >= lo_) & (gap_h < hi_)
        if s.sum() < 10:
            continue
        rr = float((d0[i[s]] * d0[j[s]]).mean() / d0.var())
        k = len(np.unique(np.r_[i[s], j[s]]))
        q1["correlation_against_gap"].append({"from_h": lo_, "to_h": hi_, "pairs": int(s.sum()), "r": rr, "error": float(1 / np.sqrt(min(s.sum(), k)))})
    out["q1_inside_and_between"] = q1
    print("q1", json.dumps({k: v for k, v in q1.items() if k not in ("amplitude_by_time_since_saa", "correlation_against_gap")})[:900])
    print("   by time since the SAA", [(x["from_s"], round(x["mean"], 3), round(x["error"], 3)) for x in q1["amplitude_by_time_since_saa"] if x["mean"] is not None])
    print("   against gap", [(x["from_h"], x["pairs"], round(x["r"], 2), round(x["error"], 2)) for x in q1["correlation_against_gap"]])

    # ------------------------------------------------------------ regressors per observation
    def obs_mean(c):                                             # mean over the seconds of the observation
        return (np.bincount(ob, r["t_" + c], n_obs) / np.maximum(np.bincount(ob, r["n_" + c], n_obs), 1))[oi]

    def obs_sum(c):
        return np.bincount(ob, r[c], n_obs)[oi]

    act = np.stack([obs_mean(c) for c in ACT], 1)
    act_f = np.hstack([act, np.log(np.clip(act, 1e-12, None))])
    csi = np.log(np.clip(np.stack([obs_mean(c) for c in CSI], 1), 1e-9, None))
    blind_hi = obs_sum("blind_hi") / obs_sum("blind_hi_pred") - 1
    blind_lo = obs_sum("blind_lo") / obs_sum("blind_lo_pred") - 1
    blind_rate = obs_sum("blind_hi") / np.maximum(obs_sum("live_blind"), 1)
    blind_run = blind_rate / running(t_obs, blind_rate) - 1
    cond = np.stack([obs_sum("t_saa") / sec[oi], obs_sum("tn_saa") / sec[oi], obs_sum("cor") / sec[oi], obs_mean("ascending"), np.abs(obs_mean("lat")), obs_mean("alt")], 1)
    inst = np.stack([obs_mean("temp_det"), obs_mean("hv_det"), obs_mean("temp_veto"), obs_sum("live_blind") / sec[oi], obs_sum("live") / sec[oi]], 1)
    rates = np.log(np.clip(np.stack([obs_mean("pm"), obs_mean("veto"), obs_mean("large_evt")], 1), 1e-9, None))
    try:
        pas = saa_passages()
        deep = pas[pas.dose >= pas.dose.quantile(0.75)]
        st_t = r["start"]
        k = np.searchsorted(pas.end.to_numpy(), st_t) - 1                 # last passage that ended before the stretch began
        cum = np.r_[0, np.cumsum(pas.dose.to_numpy())]
        inside = (st_t > pas.end.to_numpy()[0] + 10 * 86400) & (st_t < pas.end.to_numpy()[-1] + 86400) & (k >= 10)
        kk = np.clip(k, 10, None)
        dose = np.stack([np.log(cum[kk + 1] - cum[kk + 1 - m]) for m in (1, 3, 10)] +
                        [(st_t - pas.end.to_numpy()[kk]) / 3600, (st_t - deep.end.to_numpy()[np.clip(np.searchsorted(deep.end.to_numpy(), st_t) - 1, 0, None)]) / 86400], 1)
        dose[~inside] = np.nan
        w = r["seconds"][:, None] * np.isfinite(dose)
        dose_o = (np.stack([np.bincount(ob, np.nan_to_num(dose[:, c_]) * w[:, c_], n_obs) for c_ in range(dose.shape[1])], 1) /
                  np.maximum(np.stack([np.bincount(ob, w[:, c_], n_obs) for c_ in range(dose.shape[1])], 1), 1e-12))[oi]
        full = (np.bincount(ob, w[:, 0], n_obs) / np.maximum(np.bincount(ob, r["seconds"], n_obs), 1))[oi] > 0.99
        dose_o[~full] = np.nan
        out["saa_passages"] = {"passages": int(len(pas)), "from": float(pas.begin.min()), "to": float(pas.end.max()), "observations_covered": int(full.sum()),
                               "dose_median": float(pas.dose.median()), "deep_from_dose": float(pas.dose.quantile(0.75))}
    except Exception as e:                                           # the telemetry is not part of the model's data
        dose_o = np.full((len(oi), 5), np.nan)
        out["saa_passages"] = {"failed": repr(e)}
    print("saa passages", out["saa_passages"])

    groups = {"activation states (12, with logarithms)": act_f, "doses of the last 1, 3, 10 SAA passages, hours since the last, days since the last deep one": dose_o,
              "blind detector, 154-258 keV observed / predicted": blind_hi, "blind detector, 154-258 keV against its 30-day running median": blind_run,
              "blind detector, low band observed / predicted": blind_lo, "CsI of the science detectors, 125-220 keV (8 rates)": csi,
              "conditions of the observation (time since and to the SAA, rigidity, ascending, |latitude|, altitude)": cond,
              "instrument (temperatures, high voltage, live fractions)": inst, "shield, particle monitor, large events (rates)": rates}
    no_dose = [k for k in groups if not k.startswith("doses")]
    everything = np.hstack([np.atleast_2d(groups[k].T).T for k in no_dose])
    no_blind = np.hstack([np.atleast_2d(groups[k].T).T for k in no_dose if not k.startswith("blind")])
    groups["all of the above without the doses"] = everything
    groups["the same without the blind detector"] = no_blind
    groups["all with the doses (2019 on)"] = np.hstack([everything, dose_o])
    q2 = {}
    for target, y in (("amplitude of the first direction, direct output", amp), ("level of 26-100 keV, default product", prod)):
        q2[target] = {"sd": float(np.nanstd(y, ddof=1)), "observations": int(np.isfinite(y).sum()), "groups": {}}
        for k, X in groups.items():
            q2[target]["groups"][k] = cv_share(X, y, batch)
            x = q2[target]["groups"][k]
            print(f"q2 {target[:22]:22s} | {k[:70]:70s} share {x['share'] if x['share'] is None else round(x['share'], 3)} +- {x['error'] if x['error'] is None else round(x['error'], 3)}  n {x['n']}")
        g_ = q2[target]["groups"]
        q2[target]["partial_share_of_the_blind_detector"] = (None if g_["all of the above without the doses"]["share"] is None else
                                                             float(g_["all of the above without the doses"]["share"] - g_["the same without the blind detector"]["share"]))
        best = max(((k, v["share"]) for k, v in g_.items() if v["share"] is not None), key=lambda t: t[1])
        q2[target]["best"] = {"group": best[0], "share": float(best[1]), "promising": bool(best[1] >= PROMISING)}
    out["q2_explained"] = q2

    # ------------------------------------------------------------ the blind detector
    cnt_hi, cnt_lo = obs_sum("blind_hi"), obs_sum("blind_lo")
    q3 = {"high": {"sd": float(100 * np.nanstd(blind_hi, ddof=1)), "counting": float(100 * np.median(1 / np.sqrt(cnt_hi)))},
          "low": {"sd": float(100 * np.nanstd(blind_lo, ddof=1)), "counting": float(100 * np.median(1 / np.sqrt(cnt_lo)))},
          "low_with_high": corr(blind_lo, blind_hi, batch)}
    labels = ("temp_det", "hv_det", "temp_veto", "live_blind fraction", "live fraction")
    q3["high_with"] = {lb: corr(blind_hi, inst[:, k], batch) for k, lb in enumerate(labels)}
    q3["low_with"] = {lb: corr(blind_lo, inst[:, k], batch) for k, lb in enumerate(labels)}
    q3["explained"] = {"high by the instrument": cv_share(inst, blind_hi, batch), "low by the instrument": cv_share(inst, blind_lo, batch),
                       "high by the activation states": cv_share(act_f, blind_hi, batch), "high by the conditions": cv_share(cond, blind_hi, batch),
                       "high by all of these": cv_share(np.hstack([inst, act_f, cond, rates]), blind_hi, batch)}
    bi, bj = np.triu_indices(len(oi), 1)
    bd = blind_hi - np.nanmean(blind_hi)
    q3["high_correlation_against_gap"] = []
    for lo_, hi_ in zip(gaps[:-1], gaps[1:]):
        s = (gap_h >= lo_) & (gap_h < hi_) & np.isfinite(bd[bi]) & np.isfinite(bd[bj])
        if s.sum() >= 10:
            q3["high_correlation_against_gap"].append({"from_h": lo_, "to_h": hi_, "pairs": int(s.sum()), "r": float((bd[bi[s]] * bd[bj[s]]).mean() / np.nanvar(bd))})
    slow = running(t_obs, blind_hi)
    X = np.hstack([inst, np.ones((len(oi), 1))])
    okb = np.isfinite(X).all(1) & np.isfinite(blind_hi)
    coef = np.linalg.lstsq(X[okb], blind_hi[okb], rcond=None)[0]
    clean1 = blind_hi - X @ coef
    clean2 = blind_hi - slow
    clean3 = clean1 - running(t_obs, clean1)
    sbr = sbo[oi] / np.maximum(live_b[oi], 1)[:, None]
    dev_b = sbr / np.stack([running(t_obs, sbr[:, k]) for k in range(NB)], 1) - 1
    vb = 1 / np.maximum(sbo[oi], 1)
    blind_u = (dev_b * u / vb).sum(1) / (u * u / vb).sum(1)
    q3["with_the_science_amplitude"] = {"high band, as it is": corr(blind_hi, amp, batch), "low band, as it is": corr(blind_lo, amp, batch),
                                        "high band, instrument taken out": corr(clean1, amp, batch), "high band, its 30-day running median taken out": corr(clean2, amp, batch),
                                        "high band, both taken out": corr(clean3, amp, batch), "blind spectrum against its running median, along the first direction": corr(blind_u, amp, batch)}
    q3["sd_after"] = {"instrument taken out": float(100 * np.nanstd(clean1, ddof=1)), "running median taken out": float(100 * np.nanstd(clean2, ddof=1)),
                      "both": float(100 * np.nanstd(clean3, ddof=1))}
    best_r = max((abs(v["r"]) for v in q3["with_the_science_amplitude"].values() if v["r"] is not None), default=0.0)
    q3["shared"] = bool(best_r >= SHARED)
    out["q3_blind"] = q3
    print("q3", json.dumps({k: v for k, v in q3.items() if k in ("high", "low", "low_with_high", "sd_after", "shared")})[:700])
    print("   with", {k: (None if v["r"] is None else round(v["r"], 3), None if v["error"] is None else round(v["error"], 3)) for k, v in q3["with_the_science_amplitude"].items()})
    print("   high with", {k: (round(v["r"], 3), round(v["error"], 3)) for k, v in q3["high_with"].items() if v["r"] is not None})
    print("   explained", {k: (None if v["share"] is None else round(v["share"], 3), None if v["error"] is None else round(v["error"], 3)) for k, v in q3["explained"].items()})
    print("   gap", [(x["from_h"], x["pairs"], round(x["r"], 2)) for x in q3["high_correlation_against_gap"]])

    # ------------------------------------------------------------ conditions of a stretch
    lat_s, alt_s = np.abs(tmean("lat"))[sk], tmean("alt")[sk]
    cls = {"ascending": asc_s > 0.5, "descending": asc_s <= 0.5, "orbit of an SAA passage (less than 5700 s since it)": tsaa_s < 5700, "other orbits": tsaa_s >= 5700,
           "rigidity below 10 GV": cor_s < 10, "rigidity 10 GV and more": cor_s >= 10, "|latitude| below 15 deg": lat_s < 15, "|latitude| 15 - 30 deg": (lat_s >= 15) & (lat_s < 30),
           "|latitude| 30 deg and more": lat_s >= 30, "less than 1500 s to the next SAA": tn_s < 1500, "1500 s and more to the next SAA": tn_s >= 1500}
    q4 = {"classes": {}}
    for k, s in cls.items():
        per = np.bincount(o_s[s], a_s[s] * sec_s[s], len(oi)) / np.maximum(np.bincount(o_s[s], sec_s[s], len(oi)), 1e-12)
        kk = np.bincount(o_s[s], minlength=len(oi)) > 0
        q4["classes"][k] = {"stretches": int(s.sum()), "observations": int(kk.sum()), "mean": float(per[kk].mean()), "error": float(per[kk].std(ddof=1) / np.sqrt(kk.sum())),
                            "mean_minus_observation": float((per[kk] - amp[kk]).mean()), "error_of_that": float((per[kk] - amp[kk]).std(ddof=1) / np.sqrt(kk.sum()))}
    Xs = np.stack([asc_s, tsaa_s / 1e4, np.minimum(tsaa_s, 5700) / 5700, tn_s / 1e4, cor_s, lat_s, alt_s / 1e5, (tsaa_s < 5700).astype(float)], 1)
    oks = np.isfinite(Xs).all(1)
    ug = np.unique(batch)
    rng = np.random.default_rng(5)
    fold_b = rng.permutation(len(ug)) % 8
    fs = fold_b[batch[o_s]]
    pred_s = np.full(len(a_s), np.nan)
    for jf in range(8):
        tr, te = oks & (fs != jf), oks & (fs == jf)
        mu, sd = Xs[tr].mean(0), Xs[tr].std(0) + 1e-12
        A = np.hstack([(Xs[tr] - mu) / sd, np.ones((tr.sum(), 1))])
        w = np.linalg.lstsq(A, a_s[tr], rcond=None)[0]
        pred_s[te] = np.hstack([(Xs[te] - mu) / sd, np.ones((te.sum(), 1))]) @ w
    okp = np.isfinite(pred_s)
    pred_o = np.bincount(o_s[okp], pred_s[okp] * sec_s[okp], len(oi)) / np.maximum(np.bincount(o_s[okp], sec_s[okp], len(oi)), 1e-12)
    got = np.bincount(o_s[okp], minlength=len(oi)) > 0
    em, eb = (amp[got] - pred_o[got]) ** 2, (amp[got] - amp[got].mean()) ** 2
    q4["explained_by_the_mix_of_conditions"] = {"share": float(1 - em.sum() / eb.sum()), "observations": int(got.sum()),
                                                "correlation": corr(pred_o[got], amp[got], batch[got]), "sd_of_the_predicted_part": float(pred_o[got].std(ddof=1))}
    out["q4_conditions"] = q4
    for k, v in q4["classes"].items():
        print(f"q4 {k:55s} mean {v['mean']:+.3f} +- {v['error']:.3f}   against its observation {v['mean_minus_observation']:+.3f} +- {v['error_of_that']:.3f}  ({v['observations']} obs)")
    print("   mix of conditions", q4["explained_by_the_mix_of_conditions"])
    (a.out / "readings.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")

    # ------------------------------------------------------------ figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    BLUE, ORANGE, GREY = "#0B5CAD", "#D97706", "#6B7280"
    fig, ax = plt.subplots(2, 2, figsize=(13, 7.6), gridspec_kw={"hspace": 0.34, "wspace": 0.22})
    ax[0, 0].step(KEV, np.r_[u, u[-1]], where="post", color=BLUE, lw=1.8)
    ax[0, 0].axhline(1, color=GREY, lw=0.8, ls="--")
    ax[0, 0].set_xscale("log"); ax[0, 0].set_xticks([30, 50, 100, 200], ["30", "50", "100", "200"]); ax[0, 0].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax[0, 0].set_xlabel("能量 (keV)"); ax[0, 0].set_ylabel("各道幅度 / 平均")
    ax[0, 0].set_title(f"(a) 逐次观测残差的第一主方向（占计数涨落之外方差的 {100 * share1:.0f}%；1 = 纯归一化）", fontsize=10, loc="left")
    ax[0, 1].errorbar(np.arange(len(oi)), amp[order], amp_err[order], fmt="o", ms=2.5, lw=0.6, color=BLUE)
    ax[0, 1].axhline(0, color="#16A34A", lw=0.9)
    ax[0, 1].set_xlabel("观测（按时间排序）"); ax[0, 1].set_ylabel("幅度 a (%)")
    ax[0, 1].set_title(f"(b) 每次观测的幅度：弥散 {amp.std(ddof=1):.2f}%，计数误差 {np.median(amp_err):.2f}%", fontsize=10, loc="left")
    v_ = q1["variance"]
    ax[1, 0].scatter(tsaa_s[many] / 1000, dev, s=5, color=BLUE, alpha=0.35, lw=0)
    ax[1, 0].axhline(0, color="#16A34A", lw=0.9); ax[1, 0].set_xlim(0, 20); ax[1, 0].set_ylim(-3, 3)
    ax[1, 0].set_xlabel("离开 SAA 的时间 (ks)"); ax[1, 0].set_ylabel("一段的幅度 − 本次观测的幅度 (%)")
    ax[1, 0].set_title(f"(c) 观测之内：各段之间 {v_['sd_inside_beyond_counting']:.2f}%（计数之外），观测之间 {v_['sd_between']:.2f}%", fontsize=10, loc="left")
    g_ = q1["correlation_against_gap"]
    ax[1, 1].errorbar([np.sqrt(max(x["from_h"], 1.5) * x["to_h"]) for x in g_], [x["r"] for x in g_], [x["error"] for x in g_], fmt="o-", color=BLUE, lw=1.4, label="科学探测器的幅度 a")
    gb = q3["high_correlation_against_gap"]
    ax[1, 1].plot([np.sqrt(max(x["from_h"], 1.5) * x["to_h"]) for x in gb], [x["r"] for x in gb], "s--", color=ORANGE, lw=1.2, label="盲探测器 154–258 keV 的残差")
    ax[1, 1].axhline(0, color=GREY, lw=0.8); ax[1, 1].set_xscale("log"); ax[1, 1].set_xlabel("两次观测相隔 (小时)"); ax[1, 1].set_ylabel("相关系数")
    ax[1, 1].set_title("(d) 相隔多久还相关", fontsize=10, loc="left"); ax[1, 1].legend(fontsize=9)
    for q in ax.ravel():
        q.grid(color="#E5E7EB", lw=0.6); q.set_axisbelow(True)
        for side in ("top", "right"):
            q.spines[side].set_visible(False)
    fig.savefig(a.out / "level_offset.png", dpi=170, bbox_inches="tight"); plt.close(fig)

    short = {"activation states (12, with logarithms)": "活化状态量（12 个）", "doses of the last 1, 3, 10 SAA passages, hours since the last, days since the last deep one": "最近几次 SAA 的剂量（2019 年起）",
             "blind detector, 154-258 keV observed / predicted": "盲探测器高能段 实测/预言", "blind detector, 154-258 keV against its 30-day running median": "盲探测器高能段 对 30 天中位数",
             "blind detector, low band observed / predicted": "盲探测器低能段 实测/预言", "CsI of the science detectors, 125-220 keV (8 rates)": "CsI 125–220 keV",
             "conditions of the observation (time since and to the SAA, rigidity, ascending, |latitude|, altitude)": "观测的轨道条件", "instrument (temperatures, high voltage, live fractions)": "仪器状态",
             "shield, particle monitor, large events (rates)": "屏蔽、粒子监测器、大事例", "all of the above without the doses": "以上全部（不含剂量）",
             "the same without the blind detector": "同上，去掉盲探测器", "all with the doses (2019 on)": "全部加剂量"}
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"wspace": 0.08}, sharey=True)
    for q, (target, title) in zip(ax, (("amplitude of the first direction, direct output", "直接输出：第一主方向的幅度"), ("level of 26-100 keV, default product", "默认产品：26–100 keV 的水平"))):
        ks = [k for k in short if q2[target]["groups"][k]["share"] is not None]
        y = np.arange(len(ks))[::-1]
        q.barh(y, [100 * q2[target]["groups"][k]["share"] for k in ks], xerr=[100 * q2[target]["groups"][k]["error"] for k in ks], color=BLUE, height=0.62, error_kw={"lw": 1, "ecolor": "#1F2937"})
        q.axvline(100 * PROMISING, color="#DC2626", lw=1, ls="--"); q.axvline(0, color=GREY, lw=0.8)
        q.set_yticks(y, [short[k] for k in ks], fontsize=9.5); q.set_xlabel("交叉验证下能解释的方差份额 (%)"); q.set_xlim(-25, 60)
        q.set_title(f"{title}（{q2[target]['observations']} 次，弥散 {q2[target]['sd']:.2f}%）", fontsize=10.5, loc="left")
        q.grid(axis="x", color="#E5E7EB", lw=0.6); q.set_axisbelow(True)
        for side in ("top", "right"):
            q.spines[side].set_visible(False)
    fig.savefig(a.out / "level_offset_explained.png", dpi=170, bbox_inches="tight"); plt.close(fig)
    print("written", a.out / "readings.json")


if __name__ == "__main__":
    main()
