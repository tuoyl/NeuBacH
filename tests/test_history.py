import numpy as np
import pytest

pytest.importorskip("scipy")

from neubach.physics import history as H


def orbit(seed=0):
    period = 5722.0
    return np.array([np.radians(42.98), 1.3, 0.4, 2 * np.pi / period])


def test_latlon_inverts_unit_vector():
    lat, lon = np.array([-43.0, 0.0, 12.5, 42.9]), np.array([-170.0, 0.0, 35.0, 179.0])
    la, lo = H.latlon(H.unit_vector(lat, lon))
    assert np.allclose(la, lat, atol=1e-9) and np.allclose(lo, lon, atol=1e-9)


def test_orbit_stays_within_its_inclination_and_drifts_west():
    p = orbit()
    t = np.arange(0, 86400.0, 30.0)
    lat, lon = H.latlon(H.circular_orbit(p, t))
    assert np.abs(lat).max() == pytest.approx(43.17, abs=0.05)       # geodetic latitude of 42.98 deg geocentric
    # after one revolution the ground track lies about 24 degrees further west
    north = np.flatnonzero((lat[:-1] < 0) & (lat[1:] >= 0))
    step = (lon[north[1]] - lon[north[0]] + 180) % 360 - 180
    assert step == pytest.approx(-360 * 5722 / 86164 - 0.3, abs=0.4)


def test_fit_recovers_an_orbit_from_a_few_revolutions_and_extrapolates_days_back():
    rng = np.random.default_rng(0)
    p = orbit()
    t = np.arange(0.0, 6 * 3600.0, 20.0)
    lat, lon = H.latlon(H.circular_orbit(p, t))
    fit, err = H.fit_orbit(t, lat + rng.normal(0, 0.02, t.size), lon + rng.normal(0, 0.02, t.size))
    assert np.median(err) < 0.05
    back = np.arange(-5 * 86400.0, 0.0, 600.0)
    d = np.degrees(np.sqrt(((H.circular_orbit(fit, back) - H.circular_orbit(p, back)) ** 2).sum(axis=1)))
    assert d.max() < 1.0                                              # a degree after five days
    assert d[back > -86400].max() < 0.25
    # the origin of the time axis does not matter
    shifted, err2 = H.fit_orbit(t + 5e6, lat, lon)
    assert np.median(err2) < 0.01
    assert np.allclose(H.circular_orbit(shifted, back + 5e6), H.circular_orbit(p, back), atol=2e-3)


def test_dose_history_follows_the_map_along_the_track():
    p = orbit()
    saa = lambda lat, lon: np.where((np.abs(lat + 25) < 15) & (np.abs(lon + 45) < 30), 1000.0, 3.0)  # noqa: E731
    grid, dose = H.dose_history(p, -2 * 86400.0, 0.0, saa)
    assert grid[0] == -2 * 86400.0 and grid[-1] >= 0.0 and np.all(np.diff(grid) == 20.0)
    inside = dose > 100
    assert 0.02 < inside.mean() < 0.10                               # a few percent of the time in the anomaly
    runs = np.flatnonzero(np.diff(inside.astype(int)) == 1)
    assert 8 <= len(runs) <= 20                                       # several passages a day, not every orbit


def test_states_average_the_dose_with_the_memory_of_each_mean_life():
    grid = np.arange(0.0, 40 * 3600.0, 20.0)
    dose = np.where(grid < 20 * 3600, 10.0, 50.0)
    lives = np.array([0.5, 20.0]) * 3600
    a = H.states_at(np.array([19.9 * 3600, 40 * 3600 - 20.0]), grid, dose, lives)
    mean = dose.mean()
    # before the step: the short memory has forgotten its start, the long one keeps part of it
    assert a[0, 0] == pytest.approx(10.0, abs=1e-6)
    assert a[0, 1] == pytest.approx(10 + (mean - 10) * np.exp(-19.9 / 20), rel=1e-3)
    # 20 h after the step
    assert a[1, 0] == pytest.approx(50.0, abs=1e-6)
    before = 10 + (mean - 10) * np.exp(-1.0)
    assert a[1, 1] == pytest.approx(50 + (before - 50) * np.exp(-1.0), rel=2e-3)
