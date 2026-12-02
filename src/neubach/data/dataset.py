"""Per-second training table for the HE band-wise baseline (M1).

Reads the reduced exposures (``<exp>_he.h5`` and ``<exp>_hk.parquet``) and builds
one row per second with band counts and a binned spectrum summed over the 17
non-blind detectors, the blind-detector counts, live time, selection masks and the
covariates. With a table of CsI gains (``neubach.data.csi_gain``) the CsI counts
are added in bands of the common channel scale. Adjacent exposures overlap by a
few minutes; duplicated seconds are dropped.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from neubach.data import csi_gain as G
from neubach.data import hxmt_he as H
from neubach.physics.activation import activation_states, log_spaced_taus

# PI = (E - 15 keV) * 256 / 370 (EBOUNDS of the CALDB response). Inclusive PI ranges.
BANDS = {"26-30": (8, 10), "30-50": (11, 24), "50-80": (25, 44), "80-100": (45, 58), "100-150": (59, 93)}
HIGH_PI = (94, 255)  # NaI above 150 keV
SCIENCE_DET = np.array([d for d in range(H.N_DET) if d != H.BLIND_DET])
SMOOTH = (32, 256)  # seconds, centred running windows
# Spectral bins of the NaI counts: PI edges, bin i holds PI SPEC_EDGES[i] .. SPEC_EDGES[i+1]-1
# (26.6 - 258 keV; 2.9 keV wide below 73 keV, 5.8 keV to 154 keV, 11.6 keV above).
SPEC_EDGES = np.concatenate([np.arange(8, 40, 2), np.arange(40, 96, 4), np.arange(96, 169, 8)])
N_SPEC = len(SPEC_EDGES) - 1
WIDE_DET = (2, 9)        # detectors with the 5.7 x 5.7 degree field of view
WIDE_BINS = 21           # spectral bins of 26 - 100 keV
# Bands of the CsI spectra on the common channel scale (all detectors cover 31 - 221).
CSI_EDGES = (32, 45, 60, 80, 100, 125, 150, 175, 200, 220)
N_CSI = len(CSI_EDGES) - 1


def pi_to_kev(pi) -> np.ndarray:
    """Lower energy bound of a PI channel (EBOUNDS of the CALDB response)."""
    return 15.0 + np.asarray(pi, float) * 370.0 / 256.0


def _csi_bands(h5_path: Path, hk: pd.DataFrame, gain: pd.DataFrame, on: np.ndarray) -> dict[str, np.ndarray] | None:
    """Counts of the clean and the veto-tagged CsI events in the bands of the common
    scale, summed over the science detectors: {"csi": [second, band], "csia": ...}."""
    rows = gain[gain.exp_id == Path(h5_path).name.split("_he.h5")[0]].sort_values("det")
    if len(rows) != H.N_DET:
        return None
    hv = hk[[G.HV_COLUMN.format(d) for d in range(H.N_DET)]].to_numpy(float)
    hv_ref = rows.hv.to_numpy(float)
    hv = np.where(on & np.isfinite(hv), hv, hv_ref[None, :])
    coefficient = float(rows.hv_coefficient.iloc[0]) if "hv_coefficient" in rows else G.HV_COEFFICIENT
    g = G.gain_per_second(rows.gain.to_numpy(float), hv, hv_ref, coefficient)
    out = {}
    with h5py.File(h5_path) as f:
        for name, key in (("csi", "counts/csi"), ("csia", "counts/csi_acd")):
            if key not in f:
                return None
            cube = f[key]
            parts = [G.band_counts(cube[a:a + 2048], g[a:a + 2048], CSI_EDGES)[:, SCIENCE_DET].sum(axis=1)
                     for a in range(0, cube.shape[0], 2048)]
            out[name] = np.concatenate(parts)
    return out

_HK = {
    "cor": "EHK.COR", "lat": "EHK.SAT_LAT", "lon": "EHK.SAT_LON", "alt": "EHK.SAT_ALT",
    "elv": "EHK.ELV", "dye_elv": "EHK.DYE_ELV", "t_saa": "EHK.T_SAA", "tn_saa": "EHK.TN_SAA",
    "sun_ang": "EHK.SUN_ANG", "sunshine": "EHK.SUNSHINE", "ang_dist": "EHK.ANG_DIST",
    "saa_flag": "EHK.SAA_FLAG",
}


def _mean_cols(hk: pd.DataFrame, fmt: str, idx) -> np.ndarray:
    return hk[[fmt.format(i) for i in idx]].to_numpy(float).mean(axis=1)


def _running_mean(x: np.ndarray, weight: np.ndarray, width: int) -> np.ndarray:
    """Centred weighted running mean; NaN where the window holds no weight."""
    num = pd.Series(x * weight).rolling(width, center=True, min_periods=1).sum().to_numpy()
    den = pd.Series(weight.astype(float)).rolling(width, center=True, min_periods=1).sum().to_numpy()
    return np.where(den > 0, num / np.maximum(den, 1e-12), np.nan)


def load_exposure(h5_path: Path, gain: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per second of an exposure. ``gain``: table of CsI gains; without it
    (or without a row for this exposure) the CsI band columns are left out."""
    hk = pd.read_parquet(str(h5_path).replace("_he.h5", "_hk.parquet"))
    with h5py.File(h5_path) as f:
        time = f["time"][:]
        nai, acd = f["counts/nai"][:], f["counts/nai_acd"][:]
        good = f["gti/good"][:].astype(bool)
        on = f["gti/hv"][:].astype(bool) & (f["gti/evt"][:] >= 1)
        live = f["live"][:].astype(float)
        # the CsI total was called "csi" before the CsI cubes were added
        csi_name = "csi_all" if "csi_all" in f["rates"] else "csi"
        rates = {"csi": f[f"rates/{csi_name}"][:], "short_pw": f["rates/short_pw"][:]}
        exp_id = f.attrs["exp_id"]
    if not np.array_equal(hk["time"].to_numpy(), time):
        raise ValueError(f"time axes differ in {h5_path}")
    sci, blind = SCIENCE_DET, H.BLIND_DET
    df = pd.DataFrame({"time": time})
    df["exp_id"], df["obsid"] = exp_id, exp_id[:11]
    for name, col in _HK.items():
        df[name] = hk[col].to_numpy(float)
    df["ascending"] = (np.gradient(df["lat"].to_numpy()) > 0).astype(float)
    # exposure of the summed science detectors, in units of one detector-second
    df["live"] = np.nanmean(live[:, sci], axis=1)
    df["live_blind"] = live[:, blind]
    blind_on = on[:, blind] & np.isfinite(live[:, blind])
    df["blind_on"] = blind_on
    all_on = on[:, sci].all(axis=1) & np.isfinite(live[:, sci]).all(axis=1)
    df["all_on"] = all_on
    df["mask_good"] = good[:, sci].all(axis=1) & all_on
    # everything the detectors recorded while pointed and above the Earth limb:
    # the official cuts on COR, SAA timers and the geographic map are not applied
    df["mask_wide"] = all_on & (df["ang_dist"] <= 0.04) & (df["elv"] > 10)
    for band, (lo, hi) in BANDS.items():
        per_det = nai[:, :, lo:hi + 1].sum(axis=2, dtype=np.int64)
        df[f"y_{band}"] = per_det[:, sci].sum(axis=1)
        df[f"blind_{band}"] = per_det[:, blind]
        df[f"acd_{band}"] = acd[:, sci, lo:hi + 1].sum(axis=(1, 2), dtype=np.int64)
        for w in SMOOTH:
            df[f"blind_{band}_s{w}"] = _running_mean(
                per_det[:, blind] / np.where(blind_on, live[:, blind], 1.0), blind_on, w)
    # Channels of the science detectors themselves that a celestial source does not
    # reach (CsI, veto-tagged NaI, short pulse width) or reaches only if its spectrum
    # is hard (NaI above 150 keV). Counts summed over the science detectors.
    own = {
        "self_csi": rates["csi"][:, sci].sum(axis=1),
        "self_short": rates["short_pw"][:, sci].sum(axis=1),
        "self_acd": acd[:, sci].sum(axis=(1, 2), dtype=np.int64),
        "self_hi": nai[:, sci, HIGH_PI[0]:HIGH_PI[1] + 1].sum(axis=(1, 2), dtype=np.int64),
    }
    for name, counts in own.items():
        df[name] = counts
        for w in SMOOTH:
            df[f"{name}_s{w}"] = _running_mean(counts / np.where(all_on, df["live"].to_numpy(), 1.0), all_on, w)
    # binned spectrum of the science detectors and of the blind detector
    cum = np.concatenate([np.zeros((len(time), H.N_DET, 1), np.int64), np.cumsum(nai, axis=2, dtype=np.int64)], axis=2)
    binned = np.diff(cum[:, :, SPEC_EDGES], axis=2)
    spec = {f"s_{i:02d}": binned[:, sci, i].sum(axis=1) for i in range(N_SPEC)}
    spec |= {f"sb_{i:02d}": binned[:, blind, i] for i in range(N_SPEC)}
    # the two wide-field detectors at 26 - 100 keV (neubach.products.aperture)
    spec["wide_lo"] = binned[:, list(WIDE_DET), :WIDE_BINS].sum(axis=(1, 2))
    csi = _csi_bands(h5_path, hk, gain, on) if gain is not None else None
    if csi is not None:
        live_all = np.where(all_on, df["live"].to_numpy(), 1.0)
        for name, counts in csi.items():
            for k in range(N_CSI):
                spec[f"{name}_b{k}"] = counts[:, k]
                for w in SMOOTH:
                    spec[f"{name}_b{k}_s{w}"] = _running_mean(counts[:, k] / live_all, all_on, w)
    df = pd.concat([df, pd.DataFrame(spec)], axis=1)
    df["pm"] = _mean_cols(hk, "HE_PM.HE_Cnt_PM.Cnt_PM_{}", range(3))
    df["veto"] = _mean_cols(hk, "HE_Cnts.HE_Cnt_VetoDet.Cnt_VetoDet_{}", range(18))
    df["large_evt"] = _mean_cols(hk, "HE_Cnts.HE_Cnt_LarEvt.Cnt_LarEvt_{}", sci)
    ones = np.ones(len(df))
    for name in ("pm", "veto", "large_evt"):
        df[f"{name}_s32"] = _running_mean(np.nan_to_num(df[name].to_numpy()), ones, 32)
    df["temp_det"] = _mean_cols(hk, "HE_TH.TH_HE_PHODet.TH_HE_PHODet_{}P", sci)
    df["temp_veto"] = _mean_cols(hk, "HE_TH.TH_HE_VetoDet.TH_HE_VetoDet_{}", range(18))
    df["hv_det"] = _mean_cols(hk, "HE_HV.HE_HV_PHODet.HV_PHODet_{}", sci)
    return df


def add_activation(df: pd.DataFrame, taus: np.ndarray | None = None) -> pd.DataFrame:
    """Activation states driven by the particle-monitor rate along the whole timeline.

    Between observations nothing is recorded: the states decay freely over a gap and
    the dose received there is missing, so states with time constants longer than the
    typical observation are lower limits.
    """
    taus = log_spaced_taus() if taus is None else taus
    dose = np.nan_to_num(df["pm"].to_numpy(float))
    a = activation_states(df["time"].to_numpy(float), dose, taus, max_dt=2.0)
    for k, tau in enumerate(taus):
        df[f"act_{k:02d}"] = a[:, k] / tau
    df.attrs["taus"] = [float(t) for t in taus]
    return df


def _load(args) -> pd.DataFrame:
    return load_exposure(*args)


def build_table(reduced: Path, gain: pd.DataFrame | None = None, processes: int = 1) -> pd.DataFrame:
    files = sorted(Path(reduced).glob("*/*_he.h5"))
    if not files:
        raise FileNotFoundError(f"no *_he.h5 under {reduced}")
    jobs = [(p, gain) for p in files]
    if processes > 1:
        from multiprocessing import Pool

        with Pool(processes) as pool:
            parts = pool.map(_load, jobs, chunksize=1)
    else:
        parts = [_load(j) for j in jobs]
    with_csi = [("csi_b0" in part) for part in parts]
    if gain is not None and not all(with_csi):
        missing = [str(p) for p, ok in zip(files, with_csi) if not ok]
        raise ValueError(f"no CsI gain or CsI spectra for {len(missing)} exposures, first: {missing[0]}")
    df = pd.concat(parts, ignore_index=True)
    df = df.sort_values("time", kind="stable").drop_duplicates("time", keep="first").reset_index(drop=True)
    return add_activation(df)


def split_obsids(df: pd.DataFrame, mode: str = "forward", frac=(0.7, 0.1, 0.2), seed: int = 0) -> pd.Series:
    """Assign every ObsID to train / valid / test.

    ``forward``: chronological, the latest ObsIDs are the test set. ``random``: shuffled.
    """
    obs = df.groupby("obsid")["time"].min().sort_values().index.to_numpy()
    if mode == "random":
        obs = np.random.default_rng(seed).permutation(obs)
    elif mode != "forward":
        raise ValueError(mode)
    n_train, n_valid = int(round(frac[0] * len(obs))), int(round(frac[1] * len(obs)))
    label = {o: "train" for o in obs[:n_train]}
    label |= {o: "valid" for o in obs[n_train:n_train + n_valid]}
    label |= {o: "test" for o in obs[n_train + n_valid:]}
    return df["obsid"].map(label)
