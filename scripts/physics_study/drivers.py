"""Is the production of activation itself rising? (1) particle-monitor dose inside the SAA
against date, (2) the excess right after the SAA early and late, (3) line and continuum bands
against date."""
import numpy as np
import pandas as pd

np.set_printoptions(linewidth=250, suppress=True, precision=3)
pd.set_option("display.width", 250)
LAUNCH = 172_108_800.0

# ---- (1) particle monitor inside the SAA ----------------------------------------------
df = pd.read_parquet("D:/NeuBacH/m1_csi/table.parquet", columns=["time", "obsid", "pm", "lat", "lon", "alt", "saa_flag", "cor", "veto", "t_saa", "mask_wide"])
df["day"] = (df.time - LAUNCH) / 86400; df["lon"] = (df.lon + 180) % 360 - 180
print("seconds", len(df), " with saa_flag", int((df.saa_flag > 0).sum()), " pm finite", int(np.isfinite(df.pm).sum()))
hot = df[np.isfinite(df.pm) & (df.pm > 30)]
print("seconds with pm > 30:", len(hot), " lat range", hot.lat.min().round(1), hot.lat.max().round(1), " lon range", hot.lon.min().round(1), hot.lon.max().round(1))
saa = df[np.isfinite(df.pm) & (df.lon > -100) & (df.lon < 40) & (df.lat < 5)].copy()
saa["ilat"], saa["ilon"] = np.floor(saa.lat / 2).astype(int), np.floor(saa.lon / 3).astype(int)
cell = saa.groupby(["ilat", "ilon"]).pm.agg(["mean", "size"])
saa = saa.join(cell.rename(columns={"mean": "map", "size": "n"}), on=["ilat", "ilon"])
saa = saa[(saa.n >= 300) & (saa["map"] > 100)]
print("seconds inside the mapped SAA:", len(saa), " mean pm", saa.pm.mean().round(1))
edges = np.linspace(df.day.min(), df.day.max() + 1e-6, 9)
saa["tb"] = np.digitize(saa.day, edges)
g = saa.groupby("tb")
t = pd.DataFrame({"day": g.day.mean(), "seconds": g.size(), "observations": g.obsid.nunique(), "pm_sum": g.pm.sum(), "map_sum": g["map"].sum(), "alt": g.alt.mean()})
t["dose_ratio"] = t.pm_sum / t.map_sum
print(t.round(3).to_string())
# same inside a fixed core of the SAA only
core = saa[saa["map"] > 500]
g = core.groupby("tb")
print("core (map > 500/s): ratio by time bin", (g.pm.sum() / g["map"].sum()).round(3).to_numpy(), " seconds", g.size().to_numpy())
# altitude dependence inside the SAA
saa["ab"] = pd.qcut(saa.alt, 5)
g = saa.groupby("ab", observed=True)
print("ratio by altitude", (g.pm.sum() / g["map"].sum()).round(3).to_numpy(), [round(float(i.mid), 1) for i in g.size().index])
# outside the SAA, PM at matched rigidity
out = df[df.mask_wide & np.isfinite(df.pm)].copy()
out["cb"] = np.digitize(out.cor, [0, 5, 7, 9, 11, 13, 20]); out["tb"] = np.digitize(out.day, edges)
m = out.groupby(["cb", "tb"]).pm.mean().unstack()
print("PM outside the SAA by rigidity (rows) and time (columns), relative to the row mean\n", (m.div(m.mean(axis=1), axis=0)).round(3).to_string())
m = out.groupby(["cb", "tb"]).veto.mean().unstack()
print("veto the same\n", (m.div(m.mean(axis=1), axis=0)).round(3).to_string())

# ---- (2), (3) spectra ---------------------------------------------------------------
z = np.load("D:/NeuBacH/m2/cells.npz")
day = (z["time"] - LAUNCH) / 86400.0
C, X = z["counts"], z["expo"]
E0 = 15.0 + np.arange(257) * 370.0 / 256.0
bands = {"29-35": (29.5, 35), "38-43": (38, 43.5), "55-61": (55, 61), "64-72": (64, 72), "84-92": (84, 92), "100-140": (100, 140), "141-151": (141, 151),
         "160-175": (160, 175), "182-200": (182, 200), "210-235": (210, 235), "240-256": (240, 256), "256-300": (256, 300)}
bidx = {k: (np.searchsorted(E0, lo), np.searchsorted(E0, hi)) for k, (lo, hi) in bands.items()}
tb = np.digitize(day, edges)
print("\n(2) excess right after the SAA (<600 s minus >6000 s, same rigidity), science detectors, counts/s per band, by time bin; then relative to the first two bins")
for g, name in ((0, "science"), (1, "blind")):
    rows = {}
    for k, (a, b) in bidx.items():
        val = []
        for i in range(1, 9):
            m = tb == i
            n, x = C[m][:, :, :, g, a:b].sum((0, 3)), X[m][:, :, :, g].sum(0)
            num = wsum = 0
            for c in range(n.shape[0]):
                if x[c, 0] > 300 and x[c, 4] > 300:
                    w = min(x[c, 0], x[c, 4]); num += w * (n[c, 0] / x[c, 0] - n[c, 4] / x[c, 4]); wsum += w
            val.append(num / wsum if wsum else np.nan)
        rows[k] = np.array(val)
    t2 = pd.DataFrame(rows, index=[f"{edges[i - 1]:.0f}-{edges[i]:.0f}" for i in range(1, 9)]).T
    print(name); print((t2.div(t2.iloc[:, :2].mean(axis=1), axis=0)).round(2).to_string())

print("\n(3) rate far from the SAA (>3000 s) relative to the year mean of the same rigidity cell, by time bin")
for g, name in ((0, "science"), (1, "blind")):
    rows = {}
    for k, (a, b) in bidx.items():
        n, x = C[:, :, 3:, g, a:b].sum((2, 3)), X[:, :, 3:, g].sum(2)       # [exp, cor]
        mean = n.sum(0) / x.sum(0)
        rows[k] = np.array([n[tb == i].sum() / (x[tb == i] * mean).sum() for i in range(1, 9)])
    t3 = pd.DataFrame(rows, index=[f"{edges[i - 1]:.0f}-{edges[i]:.0f}" for i in range(1, 9)]).T
    print(name); print((100 * (t3.div(t3.iloc[:, 0], axis=0) - 1)).round(1).to_string())
print("exposures per time bin", np.bincount(tb)[1:])
