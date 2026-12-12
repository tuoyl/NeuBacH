"""Sensitivity of the predicted level of an observation to a fractional wander of each monitor input.

    python -I scripts/physics_study/monitor_sensitivity.py [--out out/harness/monitor_sensitivity]

One reading without a card (mentor review 26; line L9 stays stop). Registered in
docs/readings/2026-12-12-monitor-sensitivity.json before this script was run: perturbations, what is read, controls,
verdicts and consequences are there and are applied here. Same data and fold fits as level_inputs.py (E1a).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import level_offset as L  # noqa: E402
from neubach.models import structured as M  # noqa: E402

W, LOW, SEEDS = 0.002, slice(0, 21), ["", "_s1", "_s2", "_s3"]
FLAGGED = ("frozen", "box_fault", "box_doubled", "short_state")
SHARE, POSSIBLE, EXCLUDED, CONTROL = 0.30, 0.2, 0.5, 0.98


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("E:/NeuBacH/m2_allm1"))
    ap.add_argument("--cache", type=Path, default=Path("E:/NeuBacH/inputs_v1/cache_all_lcs2"))
    ap.add_argument("--run", type=Path, default=Path("D:/NeuBacH/runs/base-0050-rules7"))
    ap.add_argument("--out", type=Path, default=Path("out/harness/monitor_sensitivity"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    ids, card = L.observations(a.run)
    fold = pq.read_table(a.root / "cross_live" / "test_predictions.parquet", columns=["obsid", "fold"]).to_pandas().drop_duplicates().set_index("obsid")["fold"]
    fold.index = fold.index.astype(str)
    names = [o for o in ids if o in fold.index]
    code = {o: i for i, o in enumerate(names)}
    n_obs = len(names)
    feats = json.load(open(a.cache / "names.json"))["features"]

    store = a.out / "sums.npz"
    if store.exists():
        z = np.load(store, allow_pickle=False)
        P0, PV, S0, start, variants = z["p0"], z["pv"], z["s0"], z["start"], [str(v) for v in z["variants"]]
    else:
        have = pq.ParquetFile(a.cache / "meta.parquet").schema_arrow.names
        meta = pq.read_table(a.cache / "meta.parquet", columns=["obsid", "time", "live", "mask_good", "mask_wide"] + [c for c in FLAGGED if c in have],
                             read_dictionary=["obsid"]).to_pandas()
        x = np.load(a.cache / "x.npy", mmap_mode="r"); y = np.load(a.cache / "y.npy", mmap_mode="r"); st = np.load(a.cache / "states.npy", mmap_mode="r")
        oc = np.array([code.get(str(c), -1) for c in meta.obsid.cat.categories])[meta.obsid.cat.codes.to_numpy()]
        live = meta.live.to_numpy(float)
        good = meta.mask_good.to_numpy(bool)
        use = (oc >= 0) & meta.mask_wide.to_numpy(bool) & (live > 0)
        for c in FLAGGED:
            if c in meta:
                use &= ~meta[c].to_numpy().astype(bool)
        rows = np.flatnonzero(use)
        fo = fold.loc[names].to_numpy(int)[oc[rows]]
        time = meta.time.to_numpy(float)
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        fits = {(k, s): M.Saved(a.root / "fits" / f"fold_{k}{s}" / "model.pt", str(dev)) for k in range(3) for s in SEEDS}
        mons = list(fits[(0, "")].monitors)
        csi = [i for i, m in enumerate(mons) if "csi" in m]
        # a variant: (name, monitor columns, factor of the rate)
        var = [(f"{m} +", [i], 1 + W) for i, m in enumerate(mons)] + [(f"{m} -", [i], 1 - W) for i, m in enumerate(mons)] + \
              [("all CsI +", csi, 1 + W), ("all CsI ++", csi, 1 + 2 * W)]
        variants = [v[0] for v in var]
        print("rows", len(rows), "| observations", n_obs, "| monitors", len(mons), "| CsI monitors", len(csi), "| variants", len(var), "| device", dev, flush=True)
        gi = [feats.index(n) for n in M.GEO]
        # second axis: 0 = good time, 1 = usable time
        P0, PV, S0 = np.zeros((n_obs, 2)), np.zeros((n_obs, 2, len(var))), np.zeros((n_obs, 2))
        start = np.full(n_obs, np.inf)
        np.minimum.at(start, oc[rows], time[rows])
        T = lambda v: torch.as_tensor(v, dtype=torch.float32, device=dev)   # noqa: E731
        step = 200000
        with torch.no_grad():
            for i in range(0, len(rows), step):
                r = rows[i:i + step]; f = fo[i:i + step]; o = oc[r]
                part = np.asarray(x[r.min():r.max() + 1])[r - r.min()]
                sta = np.asarray(st[r.min():r.max() + 1], np.float32)[r - r.min()]
                yy = np.asarray(y[r.min():r.max() + 1])[r - r.min()][:, LOW].sum(1).astype(float)
                lv, gd = live[r], good[r]
                geo = M.geometry(part[:, gi], M.GEO)
                p0, pv = np.zeros(len(r)), np.zeros((len(r), len(var)))
                for (k, s), sv in fits.items():
                    m = f == k
                    if not m.any():
                        continue
                    g = T((geo[m] - sv.geo_mu) / sv.geo_sd); mo = T(M.monitors(part[m], feats, sv.monitors) - sv.mon_mu); sa = T(sta[m] / sv.state_mu)
                    tot = lambda m_: (sum(sv.model.parts(g, m_, sa))[:, LOW].sum(1)).double().cpu().numpy()   # noqa: E731
                    p0[m] += tot(mo) / len(SEEDS)
                    for j, (_, cols, fac) in enumerate(var):
                        m2 = mo.clone(); m2[:, cols] += float(np.log(fac))
                        pv[m, j] += tot(m2) / len(SEEDS)
                ok = np.isfinite(p0) & np.isfinite(pv).all(1)
                for q, sel in enumerate((ok & gd, ok)):
                    np.add.at(P0[:, q], o[sel], (p0 * lv)[sel]); np.add.at(S0[:, q], o[sel], yy[sel])
                    for j in range(len(var)):
                        np.add.at(PV[:, q, j], o[sel], (pv[:, j] * lv)[sel])
                print(f"  rows {i + len(r)} of {len(rows)}", flush=True)
        np.savez_compressed(store, p0=P0, pv=PV, s0=S0, start=start, variants=np.array(variants))

    ok = (P0 > 0).all(1) & (PV > 0).all((1, 2))
    R = 100 * np.log(np.where(PV > 0, PV, np.nan) / np.where(P0 > 0, P0, np.nan)[:, :, None])       # response, per cent
    R[~ok] = np.nan
    direct = np.array([card["trees"][o] for o in names])
    product = np.array([card["product"].get(o, np.nan) for o in names])
    order = np.argsort(start)
    batch = np.empty(n_obs, int); batch[order] = np.cumsum(np.r_[0, np.diff(start[order]) > 86400.0])
    col = {v: j for j, v in enumerate(variants)}
    mons = [v[:-2] for v in variants if v.endswith(" +") and v != "all CsI +"]
    rms = lambda v: float(np.sqrt(np.nanmean(np.square(v))))   # noqa: E731
    out = {"registration": "docs/readings/2026-12-12-monitor-sensitivity.json", "sample": {"observations": int(ok.sum()), "batches": int(batch.max() + 1), "monitors": mons}}

    # controls
    level0 = 100 * (S0[:, 0] / np.where(P0[:, 0] > 0, P0[:, 0], np.nan) - 1)
    c = L.corr(level0, direct)
    anti = {m: rms(R[:, q, col[m + " +"]] + R[:, q, col[m + " -"]]) / max(rms(R[:, q, col[m + " +"]]), 1e-12) for q in (0, 1) for m in mons
            if rms(R[:, q, col[m + " +"]]) / (100 * W) >= 0.01}
    lin = [rms(R[:, q, col["all CsI ++"]]) / rms(R[:, q, col["all CsI +"]]) for q in (0, 1)]
    out["controls"] = {"zero": {**c, "passed": bool(c["r"] is not None and c["r"] >= CONTROL)},
                       "antisymmetry": {"largest": float(max(anti.values())), "passed": bool(max(anti.values()) <= 0.10)},
                       "linearity": {"ratios": lin, "passed": bool(all(1.8 <= v <= 2.2 for v in lin))}}
    print("controls", json.dumps(out["controls"]))
    if not all(v["passed"] for v in out["controls"].values()):
        (a.out / "readings.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
        print("a control failed: the reading is void, nothing else is read"); return

    members = [np.flatnonzero(batch == b) for b in range(batch.max() + 1)]
    rng = np.random.default_rng(26)
    draws = [np.concatenate([members[b] for b in rng.integers(0, len(members), len(members))]) for _ in range(500)]

    def read(q: int, level: np.ndarray, i: np.ndarray) -> dict:
        s = np.array([rms(R[i, q, col[m + " +"]]) for m in mons]) / (100 * W)
        s_all = rms(R[i, q, col["all CsI +"]]) / (100 * W)
        v = float(np.nanvar(level[i]))
        return {"S": s, "S_all": s_all, "V": v, "w_ind": float(np.sqrt(SHARE * v) / np.sqrt((s ** 2).sum())), "w_coh": float(np.sqrt(SHARE * v) / s_all)}

    every = np.arange(n_obs)
    for q, (label, level) in enumerate((("direct output, good time", direct), ("default product, usable time", product))):
        r0 = read(q, level, every)
        bs = [read(q, level, i) for i in draws]
        top = np.argsort(r0["S"])[::-1]
        out[label] = {"S": {mons[j]: float(r0["S"][j]) for j in top}, "S_all_CsI": r0["S_all"], "level_sd_percent": float(np.sqrt(r0["V"])),
                      "w_ind_percent": r0["w_ind"], "w_ind_error": float(np.std([b["w_ind"] for b in bs])),
                      "w_coh_percent": r0["w_coh"], "w_coh_error": float(np.std([b["w_coh"] for b in bs])),
                      "three largest": [mons[j] for j in top[:3]]}
        print(label, json.dumps({k: v for k, v in out[label].items() if k != "S"}))
    p = out["default product, usable time"]
    small, err = min((p["w_ind_percent"], p["w_ind_error"]), (p["w_coh_percent"], p["w_coh_error"]))
    if small <= POSSIBLE and err <= 0.5 * (POSSIBLE - small):
        verdict = "possible"
    elif p["w_ind_percent"] >= EXCLUDED and p["w_coh_percent"] >= EXCLUDED:
        verdict = "excluded"
    else:
        verdict = "unknown"
    out["verdict"] = verdict
    print("verdict", verdict)
    (a.out / "readings.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
