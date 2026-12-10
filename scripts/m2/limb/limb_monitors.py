"""Per-second rates around every passage of the target through the Earth's limb: the CsI bands of the science detectors
(common scale, as the monitors csi_b0..b8), their CsI total, the CsI bands of the blind detector and three NaI bands.

    python -I scripts/m2/limb/limb_monitors.py <out.npz> <model root with csi_peaks/csi_gain> <cache (for the list of exposures)> [<csi_peaks of a source> ...] -- <reduced dir> ...

An edge: ELV crosses 0 between two consecutive seconds; kept if the 601 s around it are contiguous, the science
detectors are all on, and the pointing is within 0.04 deg. Nothing is smoothed."""
import os, sys
from multiprocessing import Pool
from pathlib import Path
import h5py, numpy as np, pandas as pd
from neubach.data import csi_gain as G
from neubach.data import dataset as D
from neubach.data import hxmt_he as H
HALF = 300
SCI, B = list(D.SCIENCE_DET), H.BLIND_DET
NAI = {"26-100": slice(0, 21), "102-154": slice(21, 30), "154-258": slice(30, 39)}
BL = list(D.BANDS.items())
HKM = {"pm": ("HE_PM.HE_Cnt_PM.Cnt_PM_{}", list(range(3))), "veto": ("HE_Cnts.HE_Cnt_VetoDet.Cnt_VetoDet_{}", list(range(18))), "large_evt": ("HE_Cnts.HE_Cnt_LarEvt.Cnt_LarEvt_{}", SCI)}
NAMES = [f"csia_b{k}" for k in range(D.N_CSI)] + [f"blind_{b}" for b, _ in BL] + list(HKM) + ["nai_102-154", "live", "live_blind", "elv"]

def one(arg):
    path, gain = arg
    hk = pd.read_parquet(str(path).replace("_he.h5", "_hk.parquet"))
    with h5py.File(path) as f:
        time = f["time"][:]
        on = (f["gti/evt"][:] >= 1) if os.environ.get("EDGE_NO_HV") else f["gti/hv"][:].astype(bool) & (f["gti/evt"][:] >= 1)   # the reduction of the second source folds ELV > 0 into gti/hv
        elv = hk["EHK.ELV"].to_numpy(float)
        if len(elv) != len(time):
            return None
        ok = on[:, SCI].all(axis=1) & (hk["EHK.ANG_DIST"].to_numpy(float) <= 0.04) & np.isfinite(elv)
        c = np.flatnonzero((np.sign(elv[1:]) != np.sign(elv[:-1])) & (np.diff(time) == 1))
        c = [k for k in c if k - HALF >= 0 and k + HALF < len(time) and time[k + HALF] - time[k - HALF] == 2 * HALF and ok[k - HALF:k + HALF + 1].all()]
        if not c:
            return None
        g = D._gain_per_second(path, hk, gain, on)
        if g is None:
            return None
        live = f["live"][:].astype(float)
        name = "csi_all" if "csi_all" in f["rates"] else "csi"
        tot = f[f"rates/{name}"][:].astype(float)
        hkm = np.column_stack([hk[[pat.format(i) for i in idx]].to_numpy(float).mean(axis=1) for pat, idx in HKM.values()])
        rows, meta = [], []
        for k in c:
            s = slice(k - HALF, k + HALF + 1)
            bands = G.band_counts(f["counts/csi_acd"][s], g[s], D.CSI_EDGES)
            raw = f["counts/nai"][s]; nai = raw[:, SCI, :].sum(axis=1, dtype=np.int64)
            cum = np.concatenate([np.zeros((nai.shape[0], 1), np.int64), np.cumsum(nai, axis=1)], axis=1)
            spec = np.diff(cum[:, D.SPEC_EDGES], axis=1)
            cols = [bands[:, SCI, :].sum(axis=1), np.column_stack([raw[:, B, lo:hi + 1].sum(axis=1, dtype=np.int64) for _, (lo, hi) in BL]), hkm[s], spec[:, NAI["102-154"]].sum(axis=1)[:, None], live[s][:, SCI].mean(axis=1)[:, None], live[s][:, B][:, None], elv[s][:, None]]
            rows.append(np.column_stack(cols).astype(np.float32))
            meta.append((str(f.attrs["exp_id"]), int(time[k]), bool(elv[k + 1] > elv[k]), float(hk["EHK.COR"].to_numpy(float)[k]), float(hk["EHK.T_SAA"].to_numpy(float)[k]), float(hk["EHK.TN_SAA"].to_numpy(float)[k]),
                         float(np.abs(np.diff(elv[k - 5:k + 6])).mean())))
    return np.stack(rows), meta

def main():
    a = sys.argv[1:]; cut = a.index("--")
    out, root, cache, extra, dirs = Path(a[0]), Path(a[1]), Path(a[2]), a[3:cut], a[cut + 1:]
    if out.exists():
        raise SystemExit(f"{out} exists")
    want = set(pd.read_parquet(cache / "meta.parquet", columns=["exp_id"]).exp_id.unique()) if str(cache) != "-" else {p.name.split("_he.h5")[0] for d_ in dirs for p in Path(d_).glob("*/*_he.h5")}
    peaks = pd.concat([pd.read_parquet(root / "csi_peaks.parquet")] + [pd.read_parquet(p) for p in extra], ignore_index=True)
    gain = G.gain_table(peaks)
    gain["hv_coefficient"] = float(pd.read_parquet(root / "csi_gain.parquet").hv_coefficient.iloc[0])
    files = {}
    for d in dirs:
        for p in sorted(Path(d).glob("*/*_he.h5")):
            e = p.name.split("_he.h5")[0]
            if e in want and e not in files and (p.parent / "DONE").exists():
                files[e] = p
    print(f"{len(want)} exposures in the cache, {len(files)} found", flush=True)
    jobs = [(p, gain[gain.exp_id == e]) for e, p in sorted(files.items())]
    prof, meta = [], []
    with Pool(4) as pool:
        for n, r in enumerate(pool.imap(one, jobs, chunksize=2)):
            if r is not None:
                prof.append(r[0]); meta += r[1]
            if n % 50 == 0:
                print(n, len(meta), flush=True)
    m = pd.DataFrame(meta, columns=["exp_id", "time", "rise", "cor", "t_saa", "tn_saa", "elv_rate"])
    np.savez_compressed(out, profile=np.concatenate(prof), names=np.array(NAMES))
    m.to_parquet(str(out).replace(".npz", ".parquet"))
    print("edges", len(m), "written", out)

if __name__ == "__main__":
    main()
