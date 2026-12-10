"""Instrument diagnostics of every detector and exposure: pulse-width distribution, temperature, high voltage.

    python -I scripts/cross_year/diagnostics.py <root> <id lists...>   -> <root>/diagnostics.parquet

The NaI events are selected by pulse width (54-70). The histogram of the pulse widths of all
events of an exposure is kept per detector; from it: position and width of the NaI peak, position
of the CsI peak, and the level of the valley between them relative to the NaI peak.
"""

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

REDUCED = Path("D:/NeuBacH/reduced2")


def _moments(h, lo, hi):
    x = np.arange(lo, hi + 1)
    w = h[lo:hi + 1].astype(float)
    m = (w * x).sum() / w.sum()
    return m, np.sqrt((w * (x - m) ** 2).sum() / w.sum()), w.sum()


def _one(path):
    import h5py
    with h5py.File(path) as f:
        pw = f["pulse_width"][:].astype(float)
        on = f["gti/hv"][:].astype(bool)
        exp_id = f.attrs["exp_id"]
        t0 = float(f["time"][0])
    hk = pd.read_parquet(str(path).replace("_he.h5", "_hk.parquet"))
    rows = []
    for d in range(18):
        h = pw[d]
        peak = int(np.argmax(h[50:75])) + 50
        nai, nai_w, n_nai = _moments(h, peak - 4, peak + 4)
        cpk = int(np.argmax(h[85:125])) + 85
        csi, csi_w, n_csi = _moments(h, cpk - 8, cpk + 8)
        use = on[:, d]
        col = lambda c: float(np.nanmean(hk[c].to_numpy(float)[use])) if use.any() else np.nan  # noqa: E731
        rows.append({"exp_id": exp_id, "obsid": exp_id[:11], "t0": t0, "det": d, "pw_nai": nai, "pw_nai_w": nai_w, "pw_csi": csi, "pw_csi_w": csi_w,
                     "valley": h[66:73].sum() / n_nai, "lowtail": h[50:56].sum() / n_nai, "in_window": h[54:71].sum() / h.sum(), "csi_to_nai": n_csi / n_nai,
                     "edge_lo": h[54] / n_nai, "edge_hi": h[70] / n_nai, "events": h.sum(),
                     "temp_p": col(f"HE_TH.TH_HE_PHODet.TH_HE_PHODet_{d}P"), "temp_r": col(f"HE_TH.TH_HE_PHODet.TH_HE_PHODet_{d}R"),
                     "hv": col(f"HE_HV.HE_HV_PHODet.HV_PHODet_{d}"), "temp_ooc": col(f"HE_TH.TH_HE_OOCDet.TH_HE_OOCDet_{d}")})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    ids = [i for f in sys.argv[2:] for i in Path(f).read_text().split()]
    files = [p for i in ids if (REDUCED / i / "DONE").exists() for p in sorted((REDUCED / i).glob("*_he.h5"))]
    with Pool(8) as pool:
        parts = pool.map(_one, files, chunksize=1)
    df = pd.concat(parts, ignore_index=True)
    df.to_parquet(root / "diagnostics.parquet", index=False)
    print(f"{len(files)} exposures -> {root / 'diagnostics.parquet'}", flush=True)
