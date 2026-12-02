"""Full-resolution NaI spectra of every exposure in cells of cut-off rigidity and time
since the SAA, for the 17 science detectors together and for the blind detector.
Usage: python -I cells.py <reduced dir> <out npz>"""
import glob
import sys
from multiprocessing import Pool

import h5py
import numpy as np
import pandas as pd

COR = np.array([0, 5, 7, 9, 11, 13, 20.0])
TSAA = np.array([0, 600, 1500, 3000, 6000, 1e9])
BLIND = 16
SCI = np.array([d for d in range(18) if d != BLIND])


def one(path):
    hk = pd.read_parquet(path.replace("_he.h5", "_hk.parquet"),
                         columns=["time", "EHK.COR", "EHK.T_SAA", "EHK.ELV", "EHK.ANG_DIST"] +
                                 [f"HE_Cnts.HE_Cnt_VetoDet.Cnt_VetoDet_{i}" for i in range(18)] +
                                 [f"HE_PM.HE_Cnt_PM.Cnt_PM_{i}" for i in range(3)])
    with h5py.File(path, "r") as f:
        time = f["time"][:]
        nai = f["counts/nai"][:]
        acd = f["counts/nai_acd"][:]
        on = f["gti/hv"][:].astype(bool) & (f["gti/evt"][:] >= 1)
        live = f["live"][:].astype(float)
    assert np.array_equal(hk["time"].to_numpy(), time)
    cor, tsaa = hk["EHK.COR"].to_numpy(float), hk["EHK.T_SAA"].to_numpy(float)
    veto = hk[[c for c in hk.columns if "VetoDet" in c]].to_numpy(float).mean(axis=1)
    pm = hk[[c for c in hk.columns if "Cnt_PM" in c]].to_numpy(float).mean(axis=1)
    all_on = on[:, SCI].all(axis=1) & np.isfinite(live[:, SCI]).all(axis=1)
    wide = all_on & (hk["EHK.ANG_DIST"].to_numpy(float) <= 0.04) & (hk["EHK.ELV"].to_numpy(float) > 10)
    wide &= on[:, BLIND] & np.isfinite(live[:, BLIND])
    ci, ti = np.digitize(cor, COR) - 1, np.digitize(tsaa, TSAA) - 1
    nc, nt = len(COR) - 1, len(TSAA) - 1
    counts = np.zeros((nc, nt, 3, 256))        # science, blind, science veto-tagged
    expo = np.zeros((nc, nt, 2))
    aux = np.zeros((nc, nt, 4))                # seconds, sum veto, sum pm, sum cor
    for c in range(nc):
        for t in range(nt):
            m = wide & (ci == c) & (ti == t)
            if not m.any():
                continue
            counts[c, t, 0] = nai[m][:, SCI].sum(axis=(0, 1), dtype=np.int64)
            counts[c, t, 1] = nai[m][:, BLIND].sum(axis=0, dtype=np.int64)
            counts[c, t, 2] = acd[m][:, SCI].sum(axis=(0, 1), dtype=np.int64)
            expo[c, t] = live[m][:, SCI].mean(axis=1).sum(), live[m][:, BLIND].sum()
            aux[c, t] = m.sum(), veto[m].sum(), pm[m].sum(), cor[m].sum()
    return path.replace("\\", "/").split("/")[-1][:13], float(time[wide].mean()) if wide.any() else float(time.mean()), counts, expo, aux


if __name__ == "__main__":
    files = sorted(glob.glob(sys.argv[1] + "/**/*_he.h5", recursive=True))
    with Pool(10) as pool:
        res = pool.map(one, files, chunksize=2)
    np.savez_compressed(sys.argv[2], exp_id=np.array([r[0] for r in res]), time=np.array([r[1] for r in res]),
                        counts=np.stack([r[2] for r in res]), expo=np.stack([r[3] for r in res]),
                        aux=np.stack([r[4] for r in res]), cor=COR, tsaa=TSAA)
    print("exposures", len(res), "science counts", sum(r[2][:, :, 0].sum() for r in res))
