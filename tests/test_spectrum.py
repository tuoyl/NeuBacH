import numpy as np
import pandas as pd
import pytest

pytest.importorskip("lightgbm")

from neubach.data import dataset as D
from neubach.models import spectrum as S
from tests.test_baseline import synthetic_table


def spectral_table(seed=0):
    """The band table of the baseline tests with a binned spectrum that follows the
    same tracer, and the source-free columns the spectral model reads."""
    rng = np.random.default_rng(seed)
    df = synthetic_table(n_obs=24, n_sec=900, seed=seed)
    shape = 1.0 + 0.5 * df["veto"].to_numpy() / 500 + 0.8 * df["act_00"].to_numpy()
    extra = {}
    for i in range(D.N_SPEC):
        extra[f"s_{i:02d}"] = rng.poisson(30.0 / (1 + 0.05 * i) * shape * 0.97)
    for c in ("csi", "short", "acd"):
        for w in D.SMOOTH:
            extra[f"self_{c}_s{w}"] = shape + rng.normal(0, 0.01, len(df))
    for c in ("csi", "csia"):
        for k in range(D.N_CSI):
            for w in D.SMOOTH:
                extra[f"{c}_b{k}_s{w}"] = shape * (1 + 0.1 * k)
    return pd.concat([df, pd.DataFrame(extra)], axis=1)


def test_bins_cover_26_to_258_keV_without_gaps():
    t = S.bin_table()
    assert len(t) == D.N_SPEC == 39
    assert (t.pi_lo.to_numpy()[1:] == t.pi_hi.to_numpy()[:-1] + 1).all()
    assert t.e_lo.iloc[0] == pytest.approx(26.56, abs=0.01) and t.e_hi.iloc[-1] == pytest.approx(257.8, abs=0.1)
    assert (t.e_hi.to_numpy()[:-1] == t.e_lo.to_numpy()[1:]).all()


def test_features_hold_no_channel_a_source_reaches():
    df = spectral_table()
    feats = S.features(df)
    assert not any(f.startswith(("self_hi", "s_", "y_", "acd_")) for f in feats)
    assert all(f in df for f in feats)
    assert sum(f.startswith("blind_") for f in feats) == len(D.BANDS) * len(D.SMOOTH)


def test_spectrum_table_errors_and_residuals():
    obs, prd = np.full(D.N_SPEC, 10_400.0), np.full(D.N_SPEC, 10_000.0)
    t = S.spectrum_table(obs, prd, 2000.0, np.full(D.N_SPEC, 0.03))
    width = (t.e_hi - t.e_lo).to_numpy()
    assert np.allclose(t.obs_rate, 10_400 / 2000 / width)
    assert np.allclose(t.obs_rate_err / t.obs_rate, 1 / np.sqrt(10_400))
    assert np.allclose(t.bkg_rate_err / t.bkg_rate, 0.03)
    assert np.allclose(t.res_frac, 0.04)
    # Poisson error of the expected counts and systematic error in quadrature
    assert np.allclose(t.res_frac_err, np.hypot(0.01, 0.03))
    assert np.allclose(t.chi, 0.04 / np.hypot(0.01, 0.03))
    assert (t.bias_frac == 0).all()
    assert np.allclose(S.spectrum_table(obs, prd, 2000.0, np.full(D.N_SPEC, 0.03), np.full(D.N_SPEC, 0.02)).bias_frac, 0.02)


def test_model_error_keeps_bias_and_scatter_apart_and_leaves_one_out():
    rng = np.random.default_rng(1)
    prd = np.full((400, 2), 1e6)
    obs = prd * (1 + np.array([0.02, 0.0]) + rng.normal(0, [0.01, 0.03], size=(400, 2)))
    err, bias = S.model_error(obs, prd)
    assert err == pytest.approx([0.01, 0.03], rel=0.1)
    assert bias == pytest.approx([0.02, 0.0], abs=0.003)
    obs[0] = prd[0] * 3.0                                   # one observation far off
    assert S.model_error(obs, prd, leave_out=0)[0] == pytest.approx(err, rel=0.02)
    assert S.model_error(obs, prd)[0][1] > 2 * err[1]


def test_end_to_end_predicts_unseen_observations_and_writes_products(tmp_path):
    pytest.importorskip("matplotlib")
    df = spectral_table()
    split = D.split_obsids(df, "forward")
    # the offset: an expected blind-detector rate per row and bin, here a constant
    blind = np.full((len(df), D.N_SPEC), 1.5)
    pred = S.predict_test(df, split, S.features(df), log=lambda s: None, rounds=250, blind_rate=blind)
    assert set(pred.obsid) == set(df.loc[split == "test", "obsid"])
    info, obs, prd = S.observation_counts(pred)
    assert len(info) == 5 and obs.shape == (5, D.N_SPEC)
    assert np.abs(prd.sum() / obs.sum() - 1) < 0.01
    metrics = S.write_products(pred, tmp_path, "test", log=lambda s: None)
    assert metrics.obs_sys.max() < 0.05
    obsid = info.index[0]
    t = pd.read_csv(tmp_path / f"{obsid}_spectrum.csv")
    assert {"e_lo", "e_hi", "obs_rate", "obs_rate_err", "bkg_rate", "bkg_rate_err", "res_rate", "res_rate_err"} <= set(t)
    assert (tmp_path / f"{obsid}_spectrum.png").stat().st_size > 10_000
    assert (tmp_path / "spectra.pdf").exists() and (tmp_path / "summary.png").exists()
    assert (tmp_path / "trend.png").stat().st_size > 5_000
    assert len(pd.read_csv(tmp_path / "observations.csv")) == 5
