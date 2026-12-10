"""What do the remaining per-observation residuals of the current model follow?"""
import numpy as np
import pandas as pd
from neubach.data import dataset as D

pd.set_option("display.width", 250)
LAUNCH = 172_108_800.0
cols = ["time", "obsid", "live", "mask_good", "cor", "t_saa", "tn_saa", "elv", "dye_elv", "sun_ang", "alt", "lat", "lon", "veto", "pm", "large_evt", "hv_det", "temp_det",
        "self_csi", "self_acd", "self_hi", "self_short", "ascending", "sunshine"]
df = pd.read_parquet("D:/NeuBacH/m1_csi/table.parquet", columns=cols + [f"sb_{i:02d}" for i in range(D.N_SPEC)] + ["live_blind"])
h = pd.read_parquet("D:/NeuBacH/m2/history.parquet")
df = df.merge(h, on="time", how="left")
df["blind_tot"] = df[[f"sb_{i:02d}" for i in range(D.N_SPEC)]].sum(axis=1) / df.live_blind.clip(lower=0.1)
for c in ("self_csi", "self_acd", "self_hi", "self_short"):
    df[c] = df[c] / df.live.clip(lower=0.1)
g = df[df.mask_good].groupby("obsid")
feat = g[cols[4:] + ["histm_0.6h", "histm_3h", "histm_20h", "histm_6d", "blind_tot"]].mean()
feat["day"] = (g.time.mean() - LAUNCH) / 86400
feat["lon_w"] = g.lon.apply(lambda x: np.mean((x + 180) % 360 - 180))
feat["hour_span"] = (g.time.max() - g.time.min()) / 3600
rows = []
for split in ("forward", "random"):
    for name, root in (("old", "D:/NeuBacH/m1_csi/spectra"), ("new", "D:/NeuBacH/m1_slow/spectra")):
        o = pd.read_csv(f"{root}/{split}/observations.csv").set_index("obsid")
        t = feat.loc[o.index].copy()
        t["res"] = 100 * o.res_26_100
        c = t.corr()["res"].drop("res")
        rows.append(c.rename(f"{split} {name}"))
        if name == "new":
            lv = np.load(f"D:/NeuBacH/m2/{split}_excess.npz", allow_pickle=True)
            d = pd.DataFrame({"d_own": lv["d_own"], "d_slow": lv["d_slow"], "d_10": lv["d_10"]}, index=lv["ids"]).loc[o.index]
            print(split, "new: correlation of the residual with blind amplitude own-slow", round(float(np.corrcoef(d.d_own - d.d_slow, t.res)[0, 1]), 2), " own-10d", round(float(np.corrcoef(d.d_own - d.d_10, t.res)[0, 1]), 2),
                  " 10d-slow", round(float(np.corrcoef(d.d_10 - d.d_slow, t.res)[0, 1]), 2), "| residual rms", round(float(t.res.std()), 2))
print(pd.concat(rows, axis=1).round(2).to_string())
# pooled over both splits for the new model: the largest correlations
