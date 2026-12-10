"""The CsI gain an exposure gets when it is processed alone, against the gain it got in its batch (a reading before a
card of L6: the gain of a late single exposure).

    python -I scripts/physics_study/late_exposure_gain.py [--peaks E:/NeuBacH/fwd25/work/root/csi_peaks.parquet]
            [--batch E:/NeuBacH/fwd25/work/root/csi_gain.parquet] [--with D:/NeuBacH/y17_25r/csi_peaks.parquet]
            [--out out/harness/late_exposure_gain]

What the delivered command does for a list of observations (scripts/cross_year/build.py --peaks-with): the gain of
an exposure is its own measurement weighed against a local linear trend (30 days) through the other exposures, those
of the development blank sky included, and a measurement more than 5 sigma from the trend is replaced by the trend.
Here every exposure of --peaks is put through that alone (the development peaks and this exposure, nothing else),
as a user with one new observation would, and compared with the gain of the batch it was judged in (--batch).

Per exposure: days since the last development peak, days to the nearest other exposure of the trend, the number of
detectors whose measurement was replaced by the trend, and the rms and the largest difference of the adopted gain
from the batch's. Also, on the development peaks alone: how many exposures have fewer than three others within 30 and
60 days (what a rule "no neighbours, keep the own measurement" would touch in the fit itself).
No threshold: this measures the size of a known fault and names where it starts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from neubach.data import csi_gain as CG


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--peaks", type=Path, default=Path("E:/NeuBacH/fwd25/work/root/csi_peaks.parquet"))
    ap.add_argument("--batch", type=Path, default=Path("E:/NeuBacH/fwd25/work/root/csi_gain.parquet"))
    ap.add_argument("--with", dest="other", type=Path, default=Path("D:/NeuBacH/y17_25r/csi_peaks.parquet"))
    ap.add_argument("--out", type=Path, default=Path("out/harness/late_exposure_gain"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    peaks, batch, other = pd.read_parquet(a.peaks), pd.read_parquet(a.batch), pd.read_parquet(a.other)
    other = other[~other.exp_id.isin(set(peaks.exp_id))]
    t_other = np.sort(other.groupby("exp_id").time.first().to_numpy(float)) / 86400.0
    rows = []
    for exp, own in peaks.groupby("exp_id", sort=True):
        g = CG.gain_table(pd.concat([own, other[own.columns]], ignore_index=True))
        g = g[g.exp_id == exp].merge(batch[batch.exp_id == exp][["det", "gain"]], on="det", suffixes=("", "_batch"))
        d = 100 * (g.gain / g.gain_batch - 1).to_numpy(float)
        day = float(own.time.iloc[0]) / 86400.0
        rows.append({"exp_id": exp, "date": str(pd.Timestamp("2012-01-01") + pd.Timedelta(days=day))[:10], "days_after_last": day - t_other.max(),
                     "days_to_nearest": float(np.abs(t_other - day).min()), "replaced": int(g.outlier.sum()), "detectors": len(g),
                     "rms": float(np.sqrt(np.nanmean(d ** 2))), "worst": float(np.nanmax(np.abs(d)))})
    r = pd.DataFrame(rows)
    r.to_csv(a.out / "alone.csv", index=False)
    # the development exposures themselves: neighbours in time
    t = np.sort(pd.read_parquet(a.other).groupby("exp_id").time.first().to_numpy(float)) / 86400.0
    near = {w: np.array([(np.abs(t - x) < w).sum() - 1 for x in t]) for w in (30, 60)}
    wrong = r.replaced > 0
    out = {"exposures": len(r), "with": str(a.other), "exposures_of_the_trend": int(len(t_other)), "last_development_peak": str(pd.Timestamp("2012-01-01") + pd.Timedelta(days=float(t_other.max())))[:10],
           "replaced_in_any_detector": int(wrong.sum()), "replaced_in_all_detectors": int((r.replaced == r.detectors).sum()),
           "first_replaced": None if not wrong.any() else {"date": r.date[wrong].min(), "days_after_last": float(r.days_after_last[wrong].min())},
           "last_not_replaced": None if wrong.all() else {"date": r.date[~wrong].max(), "days_after_last": float(r.days_after_last[~wrong].max())},
           "gain_rms_where_replaced": None if not wrong.any() else float(np.sqrt((r.rms[wrong] ** 2).mean())), "gain_worst": float(r.worst.max()),
           "gain_rms_where_not_replaced": None if wrong.all() else float(np.sqrt((r.rms[~wrong] ** 2).mean())),
           "development": {"exposures": int(len(t)), **{f"fewer_than_3_others_within_{w}_days": int((near[w] < 3).sum()) for w in near}}}
    (a.out / "readings.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.0), gridspec_kw={"wspace": 0.25})
    ax[0].scatter(r.days_after_last, r.replaced, s=22, color="#0B5CAD")
    ax[0].set_ylabel("测量值被趋势替换的探测器数（共 18）"); ax[0].set_title("(a) 单独处理时，自己的增益测量被丢掉的探测器", fontsize=10.5, loc="left")
    ax[1].scatter(r.days_after_last, r.rms, s=22, color="#D97706", label="18 个探测器的均方根")
    ax[1].scatter(r.days_after_last, r.worst, s=14, color="#9CA3AF", label="最差的探测器")
    ax[1].set_yscale("log"); ax[1].axhline(0.2, color="#6B7280", lw=0.8, ls=":")
    ax[1].set_ylabel("采用的增益与成批处理时之差 (%)"); ax[1].set_title("(b) 增益差多少", fontsize=10.5, loc="left"); ax[1].legend(fontsize=8.5)
    for q in ax:
        q.set_xlabel("距开发集最后一个峰位的天数"); q.grid(color="#E5E7EB", lw=0.6); q.set_axisbelow(True)
        [q.spines[s].set_visible(False) for s in ("top", "right")]
    fig.savefig(a.out / "late_exposure_gain.png", dpi=170, bbox_inches="tight")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
