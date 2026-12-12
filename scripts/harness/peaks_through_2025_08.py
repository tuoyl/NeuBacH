"""The CsI peaks the gain trend of sealed_forward_2 is weighed against: development blank sky plus the released 61.

    python -I scripts/harness/peaks_through_2025_08.py

Writes E:/NeuBacH/peaks_2025_08/csi_peaks.parquet = the peaks of D:/NeuBacH/y17_25r (729 exposures to 2025-02-11) and of
E:/NeuBacH/fwd25/work/root (the 61 exposures released by split v2, 2025-03 to 08), and beside it a copy of
D:/NeuBacH/y17_25r/csi_gain.parquet (build.py --peaks-with takes the high-voltage coefficient from the gain table next
to the peaks). No sealed exposure is in it; sealed peaks are never written here (docs/harness.md section 5, rule 8).
"""
import hashlib
import shutil
from pathlib import Path

import pandas as pd

DEV, REL, OUT = Path("D:/NeuBacH/y17_25r"), Path("E:/NeuBacH/fwd25/work/root"), Path("E:/NeuBacH/peaks_2025_08")
split = pd.read_csv("harness/split_v3.csv", dtype=str)
sealed = set(split.obs_id[split.role.str.startswith("sealed")])
a, b = pd.read_parquet(DEV / "csi_peaks.parquet"), pd.read_parquet(REL / "csi_peaks.parquet")
assert list(a.columns) == list(b.columns) and not set(a.exp_id) & set(b.exp_id)
both = pd.concat([a, b], ignore_index=True)
assert not {e[:11] for e in both.exp_id} & sealed, "a sealed observation among the peaks"
OUT.mkdir(exist_ok=False)
both.to_parquet(OUT / "csi_peaks.parquet", index=False)
shutil.copyfile(DEV / "csi_gain.parquet", OUT / "csi_gain.parquet")
h = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(OUT.iterdir())}
print(f"{both.exp_id.nunique()} exposures ({a.exp_id.nunique()} + {b.exp_id.nunique()}), {len(both)} rows; last {sorted(both.exp_id)[-1]}")
for k, v in h.items():
    print(k, v)
