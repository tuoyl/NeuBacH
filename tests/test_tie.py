import json

import numpy as np

from neubach.data import dataset as D
from neubach.models import nuisance as N
from neubach.products import background as PB
from neubach.products import lightcurve as LC
from neubach.products import tie as T
from test_exposure import CURVES, frame
from test_products import toy_model

SLOPE = np.where(np.arange(D.N_SPEC) < T.MONITOR[0], 0.5, 0.0)


def sky(n=6000, gap=1000, amplitude=0.04, rate=12.0, seed=1):
    """Two runs of seconds; the background wanders by a few per cent, twice as much in the monitor band as below."""
    rng = np.random.default_rng(seed)
    t = np.r_[np.arange(n // 2), np.arange(n // 2 + gap, n + gap)].astype(float)
    wander = amplitude * np.sin(t / 700.0) + 0.02
    predicted = np.full((n, D.N_SPEC), rate)
    truth = predicted * (1 + np.where(np.arange(D.N_SPEC) < T.MONITOR[0], 0.5, 1.0)[None, :] * wander[:, None])
    return t, rng.poisson(truth).astype(float), predicted, truth


def test_window_sums_stop_at_gaps_and_count_their_seconds():
    t = np.r_[np.arange(10), np.arange(20, 25)].astype(float)
    total, n = T.window_sum(t, np.ones(15), window=4)
    assert list(n[:4]) == [3, 4, 5, 5] and n[9] == 3 and list(n[10:]) == [3, 4, 5, 4, 3]
    assert np.allclose(total, n)


def test_slopes_are_recovered_from_blank_sky():
    t, s, p, _ = sky(n=40000, amplitude=0.05, rate=40.0)
    slope = T.fit(s, p, T.groups(t, 256))
    assert np.allclose(slope[:T.MONITOR[0]], 0.5, atol=0.06) and np.all(slope[T.MONITOR] == 0)


def test_tie_in_level_follows_the_background_and_its_noise_is_that_of_the_monitor():
    t, s, p, truth = sky()
    tied, e = T.apply(t, s, p, SLOPE)
    low = slice(0, T.MONITOR[0])
    before = np.std(T.window_sum(t, (truth - p)[:, low].sum(1))[0] / T.window_sum(t, p[:, low].sum(1))[0])
    after = np.std(T.window_sum(t, (truth - tied)[:, low].sum(1))[0] / T.window_sum(t, p[:, low].sum(1))[0])
    assert after < 0.25 * before
    assert abs(tied[:, low].sum() / truth[:, low].sum() - 1) < 0.003
    assert np.allclose(tied[:, T.MONITOR], p[:, T.MONITOR])                       # the monitor itself is not tied
    f = T.noise(t, s, p, SLOPE)
    assert np.isclose(np.sqrt(f), np.sqrt(s[:, T.MONITOR].sum()) / p[:, T.MONITOR].sum(), rtol=0.1)
    draws = [T.apply(t, np.random.default_rng(k).poisson(truth).astype(float), p, SLOPE)[0][:, low].sum() for k in range(40)]
    assert np.isclose(np.std(draws) / (p[:, low].sum() * 0.5), np.sqrt(f), rtol=0.35)


def test_tie_in_changes_keeps_the_mean_of_the_reference_and_a_steady_source():
    t, s, p, truth = sky()
    ref = np.arange(len(t)) < 2000
    source = np.random.default_rng(2).poisson(np.full(s.shape, 3.0))               # a steady source at all energies
    tied, e = T.apply(t, s + source, p, SLOPE, reference=ref)
    low = slice(0, T.MONITOR[0])
    assert abs(tied[ref][:, low].sum() / p[ref][:, low].sum() - 1) < 0.002         # the level of the reference stays the model's
    net = (s + source - tied)[:, low].sum(1)
    rest = (truth - tied)[:, low].sum(1)
    shift = (truth[ref] - p[ref])[:, low].sum() / ref.sum()                        # the level error the tie leaves alone
    assert np.std(T.window_sum(t, rest - shift)[0]) < 0.3 * np.std(T.window_sum(t, (truth - p)[:, low].sum(1) - shift)[0])
    assert abs(net[~ref].mean() - net[ref].mean()) < 0.02 * net[ref].mean() + 1.0  # the source comes out the same in and outside it
    outside = T.noise(t, s, p, SLOPE, rows=~ref, reference=ref)
    assert T.noise(t, s, p, SLOPE, rows=ref, reference=ref) < 0.1 * outside        # next to nothing is added where the level is kept
    assert outside > T.noise(t, s, p, SLOPE, rows=~ref)                            # the reference has its own counting noise


def test_short_runs_are_left_untied():
    t = np.r_[np.arange(40), np.arange(100, 1100)].astype(float)
    s, p = np.full((1040, D.N_SPEC), 13.0), np.full((1040, D.N_SPEC), 10.0)
    tied, e = T.apply(t, s, p, SLOPE)
    assert np.all(e[:40] == 0) and np.allclose(e[40:], 0.3) and np.allclose(tied[:40], p[:40])


def test_light_curves_are_whole_bins_with_exposure_and_errors(tmp_path):
    n = 1000
    t = np.r_[np.arange(300), np.arange(400, 1100)].astype(float)
    s, b = np.full((n, D.N_SPEC), 12.0), np.full((n, D.N_SPEC), 10.0)
    good = np.arange(n) < 300
    share = np.full((n, D.N_SPEC), 0.95)
    sys = {k: {band: v for band in LC.BANDS} for k, v in (("good", 0.01), ("added", 0.02))}
    lc = LC.curves(t, np.full(n, 0.9), good, s, b, 128, share, sys)
    c = lc["35-50"]
    assert len(c["TIME"]) == 2 + 5 and np.allclose(c["COUNTS"], 128 * 12.0 * 5) and np.allclose(c["EXPOSURE"], 128 * 0.9 * 0.95)
    assert np.allclose(c["RATE"], 128 * 2.0 * 5 / (128 * 0.9 * 0.95)) and list(c["GOOD"]) == [1, 1, 0, 0, 0, 0, 0]
    assert np.allclose(c["BKG_SYS"] / c["BKG"], [0.01, 0.01, 0.02, 0.02, 0.02, 0.02, 0.02])
    assert np.allclose(c["ERROR"] * c["EXPOSURE"], np.sqrt(c["COUNTS"] + c["BKG_SYS"] ** 2))
    back = LC.read(LC.write(tmp_path / "lc.fits", lc, sys, OBS_ID="P0000000001"))
    assert set(back) == set(LC.BANDS) and np.allclose(back["35-50"]["RATE"], c["RATE"], rtol=1e-6)


def test_bins_shortly_after_the_saa_carry_their_own_systematic_error(tmp_path):
    n = 1000
    t = np.r_[np.arange(300), np.arange(400, 1100)].astype(float)
    s, b = np.full((n, D.N_SPEC), 12.0), np.full((n, D.N_SPEC), 10.0)
    good = np.arange(n) < 300
    after = ~good & (np.arange(n) < 300 + 2 * 128)                   # the first two bins of the added time
    sys = {k: {band: v for band in LC.BANDS} for k, v in (("good", 0.01), ("added", 0.02), ("after", 0.04))}
    lc = LC.curves(t, np.ones(n), good, s, b, 128, None, sys, after)
    c = lc["50-73"]
    assert np.allclose(c["BKG_SYS"] / c["BKG"], [0.01, 0.01, 0.04, 0.04, 0.02, 0.02, 0.02]) and list(c["AFTER"]) == [0, 0, 1, 1, 0, 0, 0]
    # a table of errors without the class falls back to the added time
    old = {k: sys[k] for k in ("good", "added")}
    assert np.allclose(LC.curves(t, np.ones(n), good, s, b, 128, None, old, after)["50-73"]["BKG_SYS"] / c["BKG"], [0.01, 0.01, 0.02, 0.02, 0.02, 0.02, 0.02])
    from astropy.io import fits
    with fits.open(LC.write(tmp_path / "lc.fits", lc, sys)) as f:
        assert abs(f["LC_50_73"].header["SYSAFT"] - 0.04) < 1e-9


def test_products_with_the_tie_follow_a_background_the_model_misses(tmp_path):
    rng = np.random.default_rng(4)
    rate, model = toy_model()
    d = frame()
    live = d.live.to_numpy()[:, None]
    drift = np.where(d.mask_good, 0.0, 0.06).astype(float)[:, None]             # the time added runs 6% (3% below the monitor) above the model
    bkg = rate[None, :] * live
    truth = bkg * (1 + np.where(np.arange(D.N_SPEC) < T.MONITOR[0], 0.5, 1.0)[None, :] * drift)
    counts = rng.poisson(truth)
    for i in range(D.N_SPEC):
        d[PB.S[i]], d[PB.P[i]] = counts[:, i], bkg[:, i]
    models = tmp_path / "root" / "models_live"
    models.mkdir(parents=True)
    for name in ("error_model.npz", "error_model_tied.npz"):
        N.save(model, models / name)
    json.dump({"train_from": -1.0, "train_until": 1e9, "blind": {}, "hidden": {}}, open(models / "reference.json", "w"))
    json.dump(CURVES, open(models / "exposure_loss.json", "w"))
    sys = {k: {band: [1.0, 0.5] for band in LC.BANDS} for k in ("good", "added")}
    T.save(models / "tie.json", SLOPE, lightcurve_error={m: sys for m in ("off", "changes", "level")})
    excess = {}
    for tie in ("off", "changes", "level"):
        PB.products(d, tmp_path / "root", tmp_path / tie, None, log=lambda s: None, time="usable", tie=tie, lightcurve=128)
        p = PB.read(tmp_path / tie / "P0000000001_he_bkg.pha")
        low = slice(0, T.MONITOR[0])
        excess[tie] = p["observed"][low].sum() / p["background"][low].sum() - 1
        lc = LC.read(tmp_path / tie / "P0000000001_he_lc.fits")["26-100"]
        added = lc["GOOD"] < 0.5
        step = (lc["COUNTS"] / lc["BKG"])[added].mean() - (lc["COUNTS"] / lc["BKG"])[~added].mean()
        assert (abs(step - 0.03) < 0.004) if tie == "off" else (abs(step) < 0.008)
        assert np.allclose(lc["BKG_SYS"] / lc["BKG"], 0.01)
    assert abs(excess["off"] - 0.015) < 0.002 and abs(excess["changes"]) < 0.004 and abs(excess["level"]) < 0.004
    check = json.loads((tmp_path / "changes" / "P0000000001_he_check.json").read_text())
    assert check["tie"]["mode"] == "changes" and check["tie"]["change_of_the_background"]["26-100"] > 0.01
    assert PB.read(tmp_path / "changes" / "P0000000001_he_bkg.pha")["covariance"].shape == (D.N_SPEC, D.N_SPEC)
