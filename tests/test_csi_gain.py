import numpy as np
import pytest

pytest.importorskip("scipy")

from neubach.data import csi_gain as G


def synthetic_spectrum(gain, rng, scale=40_000):
    """Falling continuum with three peaks at gain * (54, 130, 180) channels."""
    x = np.arange(256, dtype=float)
    y = scale * np.exp(-x / (90 * gain)) + 0.15 * scale
    for pos, amp, width in ((54, 0.5, 0.16), (130, 0.25, 0.07), (180, 0.12, 0.06)):
        mu = gain * pos
        y += scale * amp * np.exp(-0.5 * ((x - mu) / (width * mu)) ** 2)
    y[:20] = 0.1 * scale
    return rng.poisson(y)


@pytest.mark.parametrize("gain", [0.95, 1.0, 1.08, 1.2])
def test_peak_positions_follow_the_gain(gain):
    rng = np.random.default_rng(1)
    fits = G.fit_spectrum(synthetic_spectrum(gain, rng))
    assert fits["p2"].ok and fits["p3"].ok
    assert fits["p2"].mu == pytest.approx(130 * gain, abs=0.6)
    assert fits["p3"].mu == pytest.approx(180 * gain, abs=1.0)
    assert fits["p2"].mu_err < 0.5


def test_gain_ratio_between_two_spectra_is_recovered():
    rng = np.random.default_rng(2)
    a = G.fit_spectrum(synthetic_spectrum(1.0, rng))
    b = G.fit_spectrum(synthetic_spectrum(1.06, rng))
    assert b["p2"].mu / a["p2"].mu == pytest.approx(1.06, abs=0.006)


def test_featureless_or_empty_spectrum_is_not_a_measurement():
    assert not G.fit_peak(np.zeros(256, int), 100, 160, 130).ok
    flat = np.full(256, 10_000)
    assert not G.fit_peak(flat, 100, 160, 130).ok


def test_cor_selection_keeps_the_rigidity_interval_outside_the_saa(tmp_path):
    pd = pytest.importorskip("pandas")
    hk = pd.DataFrame({"EHK.COR": [4.0, 6.0, 8.0, 8.0, 10.0, 12.0], "EHK.SAA_FLAG": [0, 0, 0, 1, 0, 0]})
    hk.to_parquet(tmp_path / "x_hk.parquet")
    sel = G.cor_selection(tmp_path / "x_he.h5")
    assert sel.tolist() == [False, True, True, False, True, False]
    assert G.cor_selection(tmp_path / "x_he.h5", (11, 13)).tolist() == [False] * 5 + [True]


def test_band_counts_conserve_counts_and_follow_the_gain():
    rng = np.random.default_rng(3)
    counts = rng.poisson(50, size=(4, 18, 256))
    # unit gain and whole-channel edges are plain sums
    assert np.allclose(G.band_counts(counts, 1.0, [10, 20, 256]), np.stack(
        [counts[..., 10:20].sum(-1), counts[..., 20:].sum(-1)], axis=-1))
    gain = rng.uniform(0.9, 1.15, size=(4, 18))
    full = G.band_counts(counts, gain, [0, 256 / 0.9])
    assert np.allclose(full[..., 0], counts.sum(-1))
    # a band [a, b) of the common scale is the raw range [gain a, gain b)
    flat = np.ones((1, 256))
    assert G.band_counts(flat, np.array([1.1]), [100, 150])[0, 0] == pytest.approx(55.0)
    assert G.band_counts(flat, np.array([1.1]), [100.5, 100.75])[0, 0] == pytest.approx(0.275)


def test_rebinned_spectra_of_different_gains_line_up():
    rng = np.random.default_rng(4)
    gains = np.array([0.93, 1.0, 1.12])
    spectra = np.stack([synthetic_spectrum(g, rng, scale=400_000) for g in gains])
    common = G.to_common(spectra, gains)
    # the top raw channels of the low-gain spectrum fall beyond common channel 256
    assert common[1:].sum() == pytest.approx(spectra[1:].sum(), rel=1e-9)
    assert common[0].sum() == pytest.approx(spectra[0, :238].sum() + 0.08 * spectra[0, 238], rel=1e-9)
    positions = [G.fit_peak(c, 105, 160, 130).mu for c in common]
    assert positions == pytest.approx([130.0] * 3, abs=0.35)
    lo, hi = G.common_range(gains)
    assert lo == pytest.approx(G.FIRST_CHANNEL / 0.93) and hi == pytest.approx(255 / 1.12)


def synthetic_peaks(rng, n_exp=60, n_det=3, jitter=0.001, err=0.0008):
    pd = pytest.importorskip("pandas")
    rows, truth = [], {}
    for det in range(n_det):
        g0, drift = 0.95 + 0.08 * det, 0.01 * (det + 1)
        for i in range(n_exp):
            day = 6.0 * i
            g = g0 * (1 + drift * day / 365) * np.exp(jitter * rng.standard_normal())
            truth[(f"e{i:03d}", det)] = g
            row = {"exp_id": f"e{i:03d}", "time": day * 86400.0, "det": det, "seconds": 3000, "sel": "ref", "hv": -1000.0}
            for key, ref in G.REFERENCE.items():
                row[key] = ref * g * np.exp(err * rng.standard_normal())
                row[key + "_err"] = err * ref * g
                row[key + "_chi2"] = 1.0
            rows.append(row)
    return pd.DataFrame(rows), truth


def test_gain_table_recovers_gains_and_replaces_bad_measurements():
    rng = np.random.default_rng(5)
    peaks, truth = synthetic_peaks(rng)
    bad = (peaks.exp_id == "e030") & (peaks.det == 1)
    peaks.loc[bad, list(G.REFERENCE)] *= 1.03                     # a wrong fit
    missing = (peaks.exp_id == "e040") & (peaks.det == 2)
    peaks.loc[missing, list(G.REFERENCE)] = np.nan                 # a failed fit
    table = G.gain_table(peaks)
    true = np.array([truth[(e, d)] for e, d in zip(table.exp_id, table.det)])
    rel = table.gain.to_numpy() / true - 1
    assert table.attrs["jitter"] == pytest.approx(0.001, abs=0.0006)
    assert table.outlier.sum() == 1 and bool(table.outlier[(table.exp_id == "e030") & (table.det == 1)].iloc[0])
    assert np.isfinite(rel).all()
    assert rel.std() < 0.0008                    # better than one peak alone
    assert abs(rel[((table.exp_id == "e030") & (table.det == 1)).to_numpy()][0]) < 0.004
    assert abs(rel[((table.exp_id == "e040") & (table.det == 2)).to_numpy()][0]) < 0.004


def test_hv_coefficient_and_gain_per_second():
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(6)
    rows = []
    for i in range(40):
        for det in range(3):
            for sel, hv in (("lo", -998.0 + 0.3 * rng.standard_normal()), ("hi", -1000.0)):
                g = np.exp(-0.005 * (hv + 1000.0))
                row = {"exp_id": f"e{i}", "det": det, "seconds": 2000, "sel": sel, "hv": hv}
                row.update({k: ref * g * np.exp(2e-4 * rng.standard_normal()) for k, ref in G.REFERENCE.items()})
                rows.append(row)
    assert G.hv_coefficient(pd.DataFrame(rows)) == pytest.approx(-0.005, abs=2e-4)
    hv = np.full((500, 2), -1000.0)
    hv[250:, 0] = -998.0
    g = G.gain_per_second([1.0, 1.1], hv, [-1000.0, -1000.0], coefficient=-0.005, smooth=1)
    assert g[0] == pytest.approx([1.0, 1.1]) and g[-1] == pytest.approx([np.exp(-0.01), 1.1])


def _exposures(days):
    import pandas as pd
    return pd.DataFrame({"exp_id": [f"e{i:03d}" for i in range(len(days))], "time": np.asarray(days, float) * 86400.0})


def test_sparse_exposures_synthetic():
    from neubach.data.csi_gain import sparse_exposures
    history = _exposures(np.arange(0, 700, 2.0)).assign(exp_id=lambda d: "h" + d.exp_id)
    assert sparse_exposures(history) == []                                          # a dense history is not sparse
    assert sparse_exposures(_exposures([900.0]), history) == []                     # one exposure alone after the history
    assert sparse_exposures(_exposures([900.0, 900.1, 900.2, 900.3]), history) == []   # four of one day
    assert len(sparse_exposures(_exposures([760, 820, 870, 920]), history)) == 4    # four, months apart
    assert sparse_exposures(_exposures([720, 790, 850, 900]), history) == ["e001", "e002", "e003"]   # the first is within 30 days of the history
    assert sparse_exposures(_exposures([100.5, 300.5, 500.5]), history) == []       # far apart but inside the history
    assert sparse_exposures(_exposures([900.0, 960.0]), history) == ["e000", "e001"]


@pytest.mark.parametrize("path, other, sparse", [
    ("D:/NeuBacH/y17_25r/csi_peaks.parquet", None, False),                               # the 729 development exposures
    ("E:/NeuBacH/fwd25/work/root/csi_peaks.parquet", "D:/NeuBacH/y17_25r/csi_peaks.parquet", False),   # the batch of 61
    ("E:/NeuBacH/deliver_check/gain_a/root/csi_peaks.parquet", "D:/NeuBacH/y17_25r/csi_peaks.parquet", False),   # four of one day
    ("E:/NeuBacH/deliver_check/work/root/csi_peaks.parquet", "D:/NeuBacH/y17_25r/csi_peaks.parquet", True),      # four, months apart
])
def test_sparse_exposures_on_the_lists_that_were_run(path, other, sparse):
    import os
    import pandas as pd
    from neubach.data.csi_gain import sparse_exposures
    if not os.path.exists(path) or (other and not os.path.exists(other)):
        pytest.skip("data not on this machine")
    listed = pd.read_parquet(path, columns=["exp_id", "time"])
    hist = pd.read_parquet(other, columns=["exp_id", "time"]) if other else None
    assert bool(sparse_exposures(listed, hist)) is sparse
