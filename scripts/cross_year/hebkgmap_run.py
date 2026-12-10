"""Run the hebkgmap script of HXMTSOFT itself, unchanged, and our re-implementation on the same events.

    python -I scripts/cross_year/hebkgmap_run.py <predictions or table .parquet> <raw directory> <CALDB>
           <path of hebkgmap> <output directory> <mask column> <processes> <exposure id> [<exposure id> ...]

hebkgmap is a Python script; the tools before it in hpipeline (hepical, hegtigen, hescreen, hespecgen,
helcgen) are compiled and are not run here. Their outputs are written in the layout hebkgmap reads:

  screened events   the level-1 events selected as hepical + hescreen do (neubach.data.reduce: spike
                    removal, pulse width 54-70, Event_Type 0, no anticoincidence, a valid PI), inside
                    the good time; columns Time, Det_ID, Channel, Pulse_Width, ACD, Event_Type, Flag, PI
  GTI               the runs of the seconds of the mask, edges a quarter of a second outside the first
                    and last second so that exactly these EHK rows are taken
  EHK, dead time    the level-1 files as they are
  spectrum, curve   only the header and the list of detectors (0-15 and 17) are read by hebkgmap

hebkgmap is then called as ``hebkgmap spec|lc evt ehk gti dtime list chmin chmax prefix`` with CALDB
pointing at the calibration data base. It needs numpy before 2 (it stores arrays of one element in single
elements); the interpreter that runs it is taken from the environment variable HEBKGMAP_PYTHON. Written per exposure: its spectrum (RATE, STAT_ERR), its light
curve of 26-100 keV, and what official_bkg.official / official_lc give for the same seconds and events.
So this checks the re-implementation of the algorithm, not the event selection or the good time.

Run on 2026-11-24 with the user's go-ahead (two Crab exposures; docs/plan.md 8.19).
"""

import os
import shutil
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits

sys.path.insert(0, str(Path(__file__).parent))
import official_bkg as O  # noqa: E402

from neubach.data import dataset as D  # noqa: E402
from neubach.data import hxmt_he as H  # noqa: E402
from neubach.data import reduce as R  # noqa: E402
from neubach.io import archive as A  # noqa: E402

kev = D.pi_to_kev(D.SPEC_EDGES)
LC_PI = (int(D.SPEC_EDGES[0]), int(D.SPEC_EDGES[int(np.flatnonzero(kev <= 102.5)[-1])]))    # 26-100 keV, PI lo .. hi - 1
SCI = np.array(O.SCI)
KEYS = {"TELESCOP": "HXMT", "INSTRUME": "HE", "OBS_MODE": "POINTING", "OBJECT": "NONE", "RA_OBJ": 0.0, "DEC_OBJ": 0.0,
        "MJDREFI": 55927, "MJDREFF": 0.00076601852, "TIMEUNIT": "s", "TIMEZERO": 0.0, "DETCHANS": 256}


def screened(evt_path: Path, chan2pi, seconds: np.ndarray, chunk: int = 20_000_000):
    """Events hescreen would keep, in the given seconds: structured level-1 rows and their PI."""
    ev, meta = R.open_events(evt_path)
    t0 = int(seconds.min())
    want = np.zeros(int(seconds.max()) - t0 + 1, bool)
    want[seconds - t0] = True
    rng = np.random.default_rng(0)
    rows, pis = [], []
    for start in range(0, len(ev), chunk):
        a, b = max(0, start - R.GLITCH_OVERLAP), min(len(ev), start + chunk + R.GLITCH_OVERLAP)
        ext = np.asarray(ev[a:b])
        ext_ok = ext["Det_ID"] < R.N_DET
        glitch = H.flag_glitches(ext["Time"].astype(float), np.where(ext_ok, ext["Det_ID"], 0), ext_ok & (ext["Event_Type"] != 1))
        core = slice(start - a, start - a + min(chunk, len(ev) - start))
        e, glitch = ext[core], glitch[core]
        sec = np.floor(e["Time"]).astype(np.int64) - t0
        inside = (sec >= 0) & (sec < len(want)) & (e["Det_ID"] < R.N_DET)
        inside[inside] = want[sec[inside]]
        e, glitch = e[inside], glitch[inside]
        if not len(e):
            continue
        pi = H.chan_to_pi(e["Det_ID"].astype(np.int64), e["Channel"].astype(np.int64), chan2pi, rng).astype(np.int64)
        keep = R._classify(e, glitch, (pi >= 0) & (pi < R.N_CHAN))["nai"]
        rows.append(e[keep]), pis.append(pi[keep])
    return np.concatenate(rows), np.concatenate(pis), meta


def runs(seconds):
    cut = np.flatnonzero(np.diff(seconds) > 1)
    return seconds[np.r_[0, cut + 1]], seconds[np.r_[cut, len(seconds) - 1]]


def gti_hdu(seconds, name):
    a, b = runs(seconds)
    return fits.BinTableHDU.from_columns([fits.Column("START", "D", array=a - 0.25), fits.Column("STOP", "D", array=b + 0.25)], name=name)


def write_inputs(work: Path, ev, pi, meta, seconds):
    fits.conf.extension_name_case_sensitive = True          # hebkgmap looks for the extension "GTIDesc" as spelled
    cols = [fits.Column("Time", "D", array=ev["Time"]), fits.Column("Det_ID", "B", array=ev["Det_ID"]), fits.Column("Channel", "B", array=ev["Channel"]),
            fits.Column("Pulse_Width", "B", array=ev["Pulse_Width"]), fits.Column("ACD", "3B", array=ev["ACD"]),
            fits.Column("Event_Type", "B", array=ev["Event_Type"]), fits.Column("Flag", "B", array=ev["Flag"]), fits.Column("PI", "I", array=pi)]
    fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU.from_columns(cols, name="Events"), gti_hdu(seconds, "GTI0")]).writeto(work / "screen.fits", overwrite=True)
    fits.HDUList([fits.PrimaryHDU(), gti_hdu(seconds, "GTI0")]).writeto(work / "gti.fits", overwrite=True)
    head = dict(KEYS, **{"TSTART": float(seconds[0]), "TSTOP": float(seconds[-1] + 1), "DATE-OBS": str(meta["DATE-OBS"]), "DATE-END": str(meta["DATE-END"])})
    ids = fits.BinTableHDU.from_columns([fits.Column("ID", "J", array=SCI)], name="GTIDesc")
    spec = fits.BinTableHDU.from_columns([fits.Column("CHANNEL", "J", array=np.arange(256)), fits.Column("COUNTS", "D", array=np.zeros(256))], name="SPECTRUM")
    lc_t = seconds + 0.5
    lc = fits.BinTableHDU.from_columns([fits.Column("Time", "D", array=lc_t), fits.Column("Counts", "D", array=np.zeros(len(lc_t))),
                                        fits.Column("Stat_err", "D", array=np.zeros(len(lc_t))), fits.Column("Rate", "D", array=np.zeros(len(lc_t))),
                                        fits.Column("DeadC", "D", array=np.ones(len(lc_t)))], name="RATE")
    for hdu, extra in ((spec, {"EXPOSURE": float(len(seconds))}), (lc, {"TIMEDEL": 1.0})):
        for k, v in {**head, **extra}.items():
            hdu.header[k] = v
    fits.HDUList([fits.PrimaryHDU(), spec, ids]).writeto(work / "spec.pha", overwrite=True)
    fits.HDUList([fits.PrimaryHDU(), lc, ids.copy()]).writeto(work / "src.lc", overwrite=True)
    for name, target in (("spec.txt", "spec.pha"), ("lc.txt", "src.lc")):
        (work / name).write_text(str(work / target) + "\n", newline="\n")
    return lc_t


def call(hebkgmap: Path, caldb: Path, work: Path, mode: str, lo: int, hi: int):
    env = dict(os.environ, CALDB=str(caldb).replace("\\", "/"), MPLBACKEND="Agg")
    cmd = [os.environ.get("HEBKGMAP_PYTHON", sys.executable), "-I", str(hebkgmap), mode, str(work / "screen.fits"), str(work / "ehk.fits"), str(work / "gti.fits"), str(work / "dtime.fits"),
           str(work / ("spec.txt" if mode == "spec" else "lc.txt")), str(lo), str(hi), str(work / f"bkg_{mode}")]
    r = subprocess.run(cmd, env=env, cwd=work, capture_output=True, text=True)
    (work / f"hebkgmap_{mode}.log").write_text(r.stdout[-20000:] + "\n--- stderr ---\n" + r.stderr[-20000:], encoding="utf-8")
    if r.returncode != 0:
        raise RuntimeError(f"hebkgmap {mode} failed: {r.stderr[-800:]}")


def one(job):
    exp_id, seconds, raw, caldb, hebkgmap, out = job
    obsid = exp_id[:11]
    done = out / f"{exp_id}.npz"
    if done.exists():
        return exp_id, "skipped"
    work = out / "work" / exp_id
    try:
        archives = sorted(raw.glob(f"HXMT_{obsid}_L1_*.taz"))
        if not archives:
            return exp_id, "no archive"
        files = A.extract(archives[-1], work / "l1", patterns=(f"*/{exp_id}*/HE/*_HE-Evt_*", f"*/{exp_id}*/HE/*_HE-DTime_*", "*/AUX/*_EHK_*", f"*/{exp_id}*/AUX/*_EHK_*"))
        evt = next(f for f in files if "_HE-Evt_" in f.name)
        dtime = next(f for f in files if "_HE-DTime_" in f.name)
        ehks = [f for f in files if "_EHK_" in f.name]
        ehk = next((f for f in ehks if exp_id in str(f.parent)), ehks[0])
        shutil.copy(ehk, work / "ehk.fits"), shutil.copy(dtime, work / "dtime.fits")
        cal = H.load_chan2pi(sorted((caldb / "data/hxmt/he/bcf").glob("hxmt_he_e2p_*.fits"))[-1])
        ev, pi, meta = screened(evt, cal, seconds)
        lc_t = write_inputs(work, ev, pi, meta, seconds)
        call(hebkgmap, caldb, work, "spec", 0, 255)
        call(hebkgmap, caldb, work, "lc", LC_PI[0], LC_PI[1] - 1)
        with fits.open(work / "bkg_spec.pha") as f:
            heb_rate, heb_err, heb_expo = np.array(f[1].data["RATE"], float), np.array(f[1].data["STAT_ERR"], float), float(f[1].header["EXPOSURE"])
        with fits.open(work / "bkg_lc_all.lc") as f:
            heb_lc_t, heb_lc, heb_lc_err = (np.array(f[1].data[k], float) for k in ("Time", "Rate", "Error"))
        assert np.array_equal(heb_lc_t, lc_t)
        # the same seconds and events through the re-implementation
        with fits.open(work / "ehk.fits") as f:
            names = f[1].columns.names
            t_ehk, lon_all, lat_all = (np.array(f[1].data.field(k), float) for k in (0, 8, 9))
        with fits.open(work / "dtime.fits") as f:
            t_dt, cyc = np.array(f[1].data.field(0), float), np.array(f[1].data.field(1), float)
            dead = np.stack([np.array(f[1].data.field(d + 2), float) / cyc[:, 2] for d in range(18)], axis=1)
        desc = np.r_[np.diff(lat_all) < 0, False]
        desc[-1] = desc[-2]
        i, j = np.searchsorted(t_ehk, seconds), np.searchsorted(t_dt, seconds)
        assert np.array_equal(t_ehk[i], seconds) and np.array_equal(t_dt[j], seconds), "EHK or dead-time rows do not sit on the seconds"
        sec = np.searchsorted(seconds, np.floor(ev["Time"]).astype(np.int64))
        det = ev["Det_ID"].astype(np.int64)
        shape = (len(seconds), 18, 256)
        pha = np.bincount((sec * 18 + det) * 256 + ev["Channel"], minlength=np.prod(shape)).reshape(shape).astype(np.uint16)
        obs_pi = np.bincount(det * 256 + pi, minlength=18 * 256).reshape(18, 256)
        ref = O.Reference(caldb / "data/hxmt/bkg/hebkg")
        t = seconds.astype(float)
        mine = O.official(ref, t, lon_all[i], lat_all[i], desc[i], dead[j, 16], pha)[0]
        r = O.official_lc(ref, t, lon_all[i], lat_all[i], dead[j, 16], pha, [LC_PI], centre=False)
        mine_lc = r[0][0, 0] if r is not None else np.full(len(t), np.nan)
        covered = r[1] if r is not None else np.zeros(len(t), bool)
        live = 1 - dead[j]
        err_stat, err_sys = O.official_error(ref, t, lon_all[i], lat_all[i], desc[i], dead[j, 16], pha, float(live[:, SCI].mean(1).sum()))
        obs_lc = np.bincount(sec[np.isin(det, SCI) & (pi >= LC_PI[0]) & (pi < LC_PI[1])], minlength=len(seconds)).astype(float)
        np.savez_compressed(done, seconds=seconds, ehk_columns=np.array(names[:10]), heb_rate=heb_rate, heb_err=heb_err, heb_expo=heb_expo, heb_lc=heb_lc,
                            heb_lc_err=heb_lc_err, mine_pi=mine[SCI].sum(0), mine_lc=mine_lc, covered=covered, obs_pi=obs_pi[SCI].sum(0),
                            obs_pi_blind=obs_pi[16], mine_blind=mine[16], mine_err_stat=err_stat, mine_err_sys=err_sys, live=live[:, SCI].mean(1), obs_lc=obs_lc, lon=lon_all[i], lat=lat_all[i])
        lo = slice(*LC_PI)
        live_s = live[:, SCI].mean(1).sum()
        return exp_id, (f"{len(seconds)} s, {len(ev)} events; 26-100 keV per live second: observed {obs_pi[SCI].sum(0)[lo].sum() / live_s:.2f}, "
                        f"hebkgmap {heb_rate[lo].sum():.2f}, re-implementation {mine[SCI].sum(0)[lo].sum() / live_s:.2f}; "
                        f"light curve hebkgmap / re-implementation - 1: mean {100 * np.nanmean(heb_lc[covered] / mine_lc[covered] - 1):+.3f}%, "
                        f"rms {100 * np.nanstd(heb_lc[covered] / mine_lc[covered] - 1):.3f}%")
    except Exception as exc:  # noqa: BLE001
        shutil.rmtree(work / "l1", ignore_errors=True)       # the inputs written for hebkgmap stay, to look at the failure
        return exp_id, f"failed {exc!r}"
    finally:
        if done.exists():
            for name in ("l1", "screen.fits"):
                p = work / name
                shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)


def main():
    table, raw, caldb, hebkgmap, out = (Path(a) for a in sys.argv[1:6])
    mask, procs, wanted = sys.argv[6], int(sys.argv[7]), sys.argv[8:]
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(table, columns=["time", "exp_id", mask])
    df = df[df[mask] & df.exp_id.isin(wanted)]
    jobs = [(e, np.sort(g.time.to_numpy(np.int64)), raw, caldb, hebkgmap, out) for e, g in df.groupby("exp_id")]
    print(f"{len(jobs)} exposures", flush=True)
    with Pool(procs) as pool:
        for exp_id, status in pool.imap_unordered(one, jobs):
            print(exp_id, status, flush=True)


if __name__ == "__main__":
    main()
