import numpy as np

from neubach.products import line as L

NB = 39


def toy(n=200, seed=0, seconds=6000.0):
    """Blank-sky observations whose line (bins 10-15) is stronger or weaker by an amplitude that follows a state
    and also jitters; the blind detector has the same line at 6% of the rate."""
    rng = np.random.default_rng(seed)
    base = np.full(NB, 15.0)
    shape = np.zeros(NB)
    shape[10:16] = [0.4, 0.5, 0.8, 1.0, 1.1, 0.9]
    state = rng.uniform(-0.15, 0.15, n)
    amp = 0.1 * state + rng.normal(0, 0.008, n)
    truth = seconds * base * (1 + amp[:, None] * shape)
    predicted = np.tile(seconds * base, (n, 1))
    observed = rng.poisson(truth).astype(float)
    blind = rng.poisson(0.06 * truth).astype(float)
    return observed, predicted, blind, state, amp, shape


def test_contrast_reads_the_line_and_its_counting_error():
    expected = np.full(NB, 600.0)
    blind = expected.copy()
    blind[10:17] *= 1.05
    m, e = L.contrast(blind, expected)
    assert abs(m - 0.05) < 1e-12
    assert abs(e - np.sqrt(1 / blind[10:17].sum() + 1 / (23 * 600.0))) < 1e-12


def test_fit_recovers_shape_and_dependence_on_the_state():
    observed, predicted, blind, state, amp, shape = toy()
    cal = L.fit(observed, predicted, blind, state)
    q = np.asarray(cal["q"])
    assert np.all(q[:10] == 0) and np.all(q[16:] == 0)
    # the amplitude of the shape per unit state: 0.1 for a shape of unit amplitude; q is per unit contrast, about 0.8 of the amplitude
    scale = q[13] / shape[13]
    assert np.allclose(q[10:16] / scale, shape[10:16], atol=0.25)
    assert abs(cal["kappa"] * scale - 0.1) < 0.02
    assert 0.3 * 0.008 < np.sqrt(cal["variance"]) * scale < 2.0 * 0.008


def test_correction_reduces_the_residual_of_the_line_on_new_observations():
    observed, predicted, blind, state, amp, shape = toy(seed=1)
    cal = L.fit(observed, predicted, blind, state)
    o2, p2, b2, s2, a2, _ = toy(n=100, seed=2)
    before, after = [], []
    for j in range(len(o2)):
        f, left, info = L.correction(b2[j], p2[j], cal, s2[j])
        assert left < cal["variance"] and 0 < info["weight"] < 1
        before.append(o2[j, 12:16].sum() / p2[j, 12:16].sum() - 1)
        after.append(o2[j, 12:16].sum() / (p2[j] * f)[12:16].sum() - 1)
        assert np.all(f[:10] == 1) and np.all(f[16:] == 1)
    assert np.std(after) < 0.6 * np.std(before)


def test_without_blind_counts_the_state_alone_is_used():
    observed, predicted, blind, state, amp, shape = toy(seed=3)
    cal = L.fit(observed, predicted, blind, state)
    f, left, info = L.correction(None, predicted[0], cal, 0.1)
    assert info["contrast"] is None and info["weight"] == 0.0 and left == cal["variance"]
    assert np.allclose(f, 1 + np.asarray(cal["q"]) * cal["kappa"] * 0.1)
    f0, _, info0 = L.correction(np.zeros(NB), predicted[0], cal, None)          # too few counts, no state: nothing is changed
    assert np.all(f0 == 1) and info0["state"] is None


def test_state_table():
    step = 10.0
    dose = np.ones(200000)
    s = L.state_series(dose, step, mean_life=86400.0)
    assert abs(s[-1] - 1.0) < 1e-6 and abs(s[8640] - (1 - np.exp(-1))) < 1e-3     # saturates; one mean life after the start
    cal = {"state": {"t0": 1000.0, "step": 86400.0, "values": [0.0, 0.1, 0.2]}}
    assert abs(L.state_at(np.array([1000.0 + 43200.0]), cal) - 0.05) < 1e-12
    assert L.state_at(np.array([0.0]), cal) is None and L.state_at(np.array([1000.0 + 3 * 86400.0]), cal) is None
    assert L.state_at(np.array([5000.0]), {}) is None
