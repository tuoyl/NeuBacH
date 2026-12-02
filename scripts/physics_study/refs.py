"""References of science and blind detector from the place in the orbit only (no quantity
that follows the date), all 39 bins. Usage: refs.py <split>"""
import sys, time
import numpy as np
import pandas as pd
from neubach.data import dataset as D
from neubach.models import baseline as B, slow as S

mode = sys.argv[1]
GEO = ["cor", "lat", "lon", "t_saa", "tn_saa", "ascending"]
cols = ["time", "obsid", "live", "live_blind", "blind_on", "mask_wide", "mask_good"] + GEO
cols += [f"s_{i:02d}" for i in range(D.N_SPEC)] + S.BLIND_BINS
df = pd.read_parquet("D:/NeuBacH/m1_csi/table.parquet", columns=cols)
split = D.split_obsids(df, mode)
S.REFERENCE_FEATURES = GEO
t0 = time.time()
fb = S.reference(df, split, S.BLIND_BINS)
np.save(f"D:/NeuBacH/m2/{mode}_ref_blind.npy", fb.astype(np.float32))
print("blind", time.time() - t0, flush=True)
fs = S.reference(df, split, [f"s_{i:02d}" for i in range(D.N_SPEC)], live="live", on="mask_wide")
np.save(f"D:/NeuBacH/m2/{mode}_ref_sci.npy", fs.astype(np.float32))
print("science", time.time() - t0, flush=True)
