"""Blank-sky packages in the Insight-HXMT archive after the ones on disk: the download list and its size.

    python -I scripts/cross_year/archive_list.py            query the archive, write the lists and the figure
    python -I scripts/cross_year/archive_list.py --cached   use data/archive_blank.json from an earlier query

The public search of archive.hxmt.cn (POST /iapi/data, the same query its web page sends for the target
"BLANK") returns every observation with its level-1 file name, size and the token of the open download link
http://archive.hxmt.cn/iapi/downloadopen/1L/<token>; nothing is downloaded here. The blank-sky proposals
(P0101293, P0202041 and P0301293 - P0901293 with one per year) hold only blank fields apart from Crab, Cas A, M87
and Tycho in P0202041, which the target name leaves out.

Writes
    data/archive_blank.json               the answer of the archive
    data/urls_blank_sky_2020_2025.txt     wget lines of the packages not on disk, in the form neubach.data.prepare
                                          reads, ordered so that any first part covers the whole period evenly
    data/blank_sky_2020_2025.csv          one row per package: dates, field, duration, size, pass (1 = every tenth)
    out/report/figs/blank_sky_archive.png size per quarter: on disk, to download, not public yet
"""

import argparse
import json
import re
import sys
import urllib.request
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).parents[1] / "report"))
from figures import GREY, OURS, ROOT, save  # noqa: E402

API = "http://archive.hxmt.cn/iapi/data"
LINK = "http://archive.hxmt.cn/iapi/downloadopen/1L/{}"
DATA = Path("data")
ON_DISK = ROOT / "reduced2"
FIRST_PASS = 10            # every tenth package in time first
RED = "#b8312f"


def query() -> dict:
    body = {"currentPage": 1, "pageSize": 2000, "target": "BLANK", "ra": "", "dec": "", "radius": 1, "start_utc": "",
            "stop_utc": "", "isopen": False, "ptype": "", "obs_mode": "", "schedule_id": "", "tstart": "", "tstop": "",
            "obs_id": "", "isarchived": False, "operation": 1, "proposal": ""}
    req = urllib.request.Request(API, data=json.dumps(body).encode(), headers={"Content-Type": "application/json;charset=UTF-8"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)


def gigabytes(s) -> float:
    m = re.match(r"([\d.]+)\s*(GB|MB|KB)", s) if isinstance(s, str) else None
    return float(m[1]) * {"GB": 1, "MB": 1e-3, "KB": 1e-6}[m[2]] if m else np.nan


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--cached", action="store_true")
    args = ap.parse_args()
    raw = DATA / "archive_blank.json"
    if not args.cached:
        raw.write_text(json.dumps(query(), ensure_ascii=False), encoding="utf-8")
    answer = json.loads(raw.read_text(encoding="utf-8"))["data"]
    d = pd.DataFrame(answer["list"])
    assert len(d) == answer["total"], "the archive returned only part of the list"
    d["start"] = pd.to_datetime(d.start_utc, format="mixed")
    d["stop"] = pd.to_datetime(d.stop_utc, format="mixed")
    d["gb"] = d.l1_filelength.map(gigabytes)
    d["public"] = (d.isopen == 1) & d.l1_filename.notna() & d.auth_code.notna()
    d["on_disk"] = d.obs_id.isin({p.name for p in ON_DISK.iterdir()})
    d = d.sort_values("start").reset_index(drop=True)

    new = d[d.public & ~d.on_disk & (d.start > d[d.on_disk].start.max())].copy()
    new["pass"] = 2
    new.iloc[::FIRST_PASS, new.columns.get_loc("pass")] = 1
    new = new.sort_values(["pass", "start"])
    with open(DATA / "urls_blank_sky_2020_2025.txt", "w", encoding="utf-8", newline="\n") as f:
        for r in new.itertuples():
            f.write(f"wget -c -t 0 -O {r.l1_filename} {LINK.format(r.auth_code)}\n")
    cols = ["obs_id", "proposal", "target", "ra", "dec", "start_utc", "stop_utc", "duration", "gb", "l1_filename", "pass"]
    new[cols].to_csv(DATA / "blank_sky_2020_2025.csv", index=False)

    late = d[d.start > d[d.on_disk].start.max()]
    print(f"archive: {len(d)} blank-sky observations, {d.on_disk.sum()} on disk (last {d[d.on_disk].start.max():%Y-%m-%d})")
    print(f"to download: {len(new)} packages, {new.gb.sum():.0f} GB, {new.duration.sum() / 1e6:.2f} Ms, "
          f"{new.start.min():%Y-%m-%d} to {new.start.max():%Y-%m-%d}; first pass {(new['pass'] == 1).sum()} packages {new[new['pass'] == 1].gb.sum():.0f} GB")
    print(f"not public yet: {(~late.public).sum()} ({late[~late.public].start.min():%Y-%m-%d} onward, "
          f"{(~late.public & (late.start < '2025-09-01')).sum()} of them earlier, held back one by one)")
    print(new.groupby(new.start.dt.year).agg(n=("obs_id", "size"), gb=("gb", "sum"), ks=("duration", lambda s: s.sum() / 1e3)).to_string())

    q = d.assign(quarter=d.start.dt.to_period("Q").dt.start_time)
    kind = np.where(q.on_disk, "disk", np.where(q.obs_id.isin(new.obs_id), "new", np.where(q.public, "other", "closed")))
    est = q.gb.fillna(new.gb.median())                       # packages not public have no size yet
    g = q.assign(kind=kind, est=est).pivot_table(index="quarter", columns="kind", values="est", aggfunc="sum").fillna(0.0)
    crab = pd.read_parquet(ROOT / "crab_r" / "predictions.parquet", columns=["time", "obsid"]).groupby("obsid").time.min()
    crab = pd.Timestamp("2012-01-01") + pd.to_timedelta(crab.values, unit="s")
    crab = crab[crab > d[d.on_disk].stop.max()]

    fig, ax = plt.subplots(figsize=(7.6, 3.0))
    width = pd.Timedelta(days=80)
    bottom = np.zeros(len(g))
    for k, color, hatch, label in (("disk", GREY, None, f"已在盘上（{d.on_disk.sum()} 个包）"),
                                   ("new", OURS, None, f"可下载（{len(new)} 个包，{new.gb.sum():.0f} GB）"),
                                   ("closed", "white", "////", f"未公开（{(~late.public).sum()} 个，大小按中位数估）")):
        if k not in g:
            continue
        v = g[k].values
        ax.bar(g.index + width / 2, v, width=width, bottom=bottom, color=color, hatch=hatch,
               edgecolor=GREY if hatch else "white", linewidth=0.6 if hatch else 1.0, label=label)
        bottom += v
    top = bottom.max()
    ax.plot(crab, np.full(len(crab), 1.06 * top), "v", ms=5, color=RED, clip_on=False, label=f"冻结检验的 {len(crab)} 次 Crab")
    ax.axvline(d[d.on_disk].start.max(), color=RED, lw=0.8, ls="--")
    ax.text(d[d.on_disk].start.max(), 0.03 * top, "训练数据止于此 ", color=RED, fontsize=7.5, ha="right", va="bottom",
            bbox=dict(facecolor="white", edgecolor="none", pad=1.0))
    ax.set_ylabel("每季度 1L 数据量（GB）")
    ax.set_ylim(0, 1.1 * top)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(frameon=False, fontsize=7.2, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4)
    ax.set_title("存档里的空天区观测：每年约 110 个、约 300 GB；2025-09 以后的还没公开", fontsize=8.5, loc="left")
    save(fig, "blank_sky_archive")


if __name__ == "__main__":
    main()
