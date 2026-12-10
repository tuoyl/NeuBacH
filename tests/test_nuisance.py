import numpy as np

from neubach.models import nuisance as N

EDGES = np.concatenate([np.arange(26.0, 74.0, 3.0), np.arange(74.0, 160.0, 6.0), np.arange(160.0, 262.0, 12.0)])


def simulate(rng, n, level=0.01, line=0.3, exposure=3000.0):
    """Blank-sky spectra whose background level and 67 keV line change from spectrum to spectrum."""
    mid = 0.5 * (EDGES[:-1] + EDGES[1:])
    rate = 40.0 * (mid / 30.0) ** -1.2 * np.diff(EDGES) / 3.0 + 12.0 * N.line_shape(EDGES, 67.3) * 8
    prd = np.tile(rate * exposure, (n, 1))
    true = prd * (1 + level * rng.standard_normal((n, 1))) + line * rng.standard_normal((n, 1)) * N.line_shape(EDGES, 67.3)[None, :] * exposure
    return rng.poisson(true).astype(float), prd, np.full(n, exposure)


def test_shapes_have_one_column_per_term_and_lines_sum_to_their_strength():
    rate = np.full(len(EDGES) - 1, 5.0)
    names, A = N.shapes(EDGES, rate)
    assert A.shape == (len(rate), 3 + len(N.LINES_KEV)) and names[0] == "level"
    # a line of 1% of the total rate: its counts add up to 1% of the rate (the part inside the range)
    k = names.index("line 67.3 keV")
    assert abs((A[:, k] * rate).sum() - 0.01 * rate.sum()) < 1e-3 * rate.sum()


def test_gain_shape_is_the_shift_of_a_power_law():
    mid = 0.5 * (EDGES[:-1] + EDGES[1:])
    rate = mid ** -2.0 * np.diff(EDGES)
    # counts between E1 and E2 of E^-2 change by +1 per unit of gain: N ~ g^(gamma - 1)
    g = N.gain_shape(EDGES, rate)
    assert np.allclose(g[3:-3], 1.0, atol=0.08)


def test_error_model_recovers_level_and_line_scatter():
    rng = np.random.default_rng(1)
    obs, prd, expo = simulate(rng, 400)
    m = N.build(obs, prd, expo, EDGES)
    sd = np.sqrt(np.diag(m.C))
    assert abs(sd[m.names.index("level")] - 0.01) < 0.002
    # line strength in percent of the total rate
    total = prd[0].sum() / expo[0]
    assert abs(sd[m.names.index("line 67.3 keV")] - 100 * 0.3 / total) < 0.25 * 100 * 0.3 / total
    assert np.median(m.rest) < 0.003


def test_significance_on_blank_sky_is_calibrated_and_an_injected_line_is_recovered():
    rng = np.random.default_rng(2)
    obs, prd, expo = simulate(rng, 300)
    m = N.build(obs, prd, expo, EDGES)
    new_obs, new_prd, new_expo = simulate(rng, 300)
    shape = N.line_shape(EDGES, 120.0) * new_expo[0]            # counts per count/s
    z, naive = [], []
    for o, p in zip(new_obs, new_prd):
        a, e = N.amplitude(o, p * (1 + m.bias), shape, m)
        z.append(a / e)
        naive.append((shape @ ((o - p) / p)) / np.sqrt(shape @ (shape / p)))
    assert 0.85 < np.std(z) < 1.15
    assert np.std(naive) > 2.0                                   # counting noise alone calls the level change a line
    chi = [N.chi2(o, p * (1 + m.bias), m) for o, p in zip(new_obs, new_prd)]
    assert abs(np.mean(chi) / (len(EDGES) - 1) - 1) < 0.15
    got = [N.amplitude(o + rng.poisson(2.0 * shape), p * (1 + m.bias), shape, m)[0] for o, p in zip(new_obs, new_prd)]
    assert abs(np.mean(got) - 2.0) < 0.1


def test_remainder_is_recovered_by_the_likelihood_and_too_small_from_the_fitted_amplitudes():
    rng = np.random.default_rng(3)
    obs, prd, expo = simulate(rng, 80, exposure=20000.0)
    obs = rng.poisson(prd * (1 + 0.01 * rng.standard_normal((80, 1)) + 0.006 * rng.standard_normal(prd.shape))).astype(float)
    ml, moments = N.build(obs, prd, expo, EDGES), N.build(obs, prd, expo, EDGES, method="moments")
    assert abs(np.median(ml.rest) - 0.006) < 0.001
    assert np.median(moments.rest) < 0.0052       # the fit of the amplitudes took part of the scatter with it


def test_scaling_on_blocks_left_out_brings_chi2_of_new_spectra_to_the_number_of_bins():
    rng = np.random.default_rng(4)
    obs, prd, expo = simulate(rng, 60)
    plain, scaled = N.build(obs, prd, expo, EDGES), N.build(obs, prd, expo, EDGES, blocks=6)
    assert scaled.inflation > 1.0 and np.allclose(scaled.C, plain.C * scaled.inflation)
    new_obs, new_prd, _ = simulate(rng, 400)
    chi = lambda m: np.mean([N.chi2(o, p, m) for o, p in zip(new_obs, new_prd)]) / (len(EDGES) - 1)  # noqa: E731
    assert chi(plain) > chi(scaled) and abs(chi(scaled) - 1) < 0.1


def test_error_model_is_kept_as_a_file(tmp_path):
    rng = np.random.default_rng(6)
    obs, prd, expo = simulate(rng, 40)
    m = N.build(obs, prd, expo, EDGES, method="moments")
    N.save(m, tmp_path / "m.npz", spectra=40)
    back = N.load(tmp_path / "m.npz")
    assert back.names == m.names and np.allclose(back.covariance, m.covariance) and back.inflation == m.inflation


def test_extra_shapes_of_the_environment_follow_the_fixed_ones(tmp_path, monkeypatch):
    edges = np.linspace(20.0, 250.0, 40)
    rate = np.linspace(5.0, 1.0, 39)
    names, A = N.shapes(edges, rate)
    comp = np.vstack([np.exp(-0.5 * ((np.arange(39) - 10) / 3.0) ** 2), np.ones(39)])
    np.savez(tmp_path / "extra.npz", names=np.array(["activation a", "activation b"]), rate=comp)
    monkeypatch.setenv(N.EXTRA, str(tmp_path / "extra.npz"))
    names2, A2 = N.shapes(edges, rate)
    assert names2 == names + ["activation a", "activation b"]
    assert np.array_equal(A2[:, :len(names)], A)
    assert np.allclose(A2[:, -2:].mean(0), 1.0)
    assert np.allclose(A2[:, -1] * rate, (1.0 / rate).mean() ** -1)          # a flat component is 1 / rate, scaled
    monkeypatch.delenv(N.EXTRA)
    assert N.shapes(edges, rate)[0] == names
