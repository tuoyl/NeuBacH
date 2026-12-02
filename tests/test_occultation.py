import numpy as np

from neubach.products import occultation as OC

NB = 39


def seconds(n, rate=15.0, seed=0, start=1024.0):
    rng = np.random.default_rng(seed)
    predicted = np.full((n, NB), rate)
    return start + np.arange(n, dtype=float), rng.poisson(predicted).astype(float), predicted


def test_normal_mode_leaves_out_the_low_gain_pieces_and_their_surroundings():
    t, o, p = seconds(64 * 60)
    rng = np.random.default_rng(1)
    low = (t >= t[0] + 64 * 20) & (t < t[0] + 64 * 30)              # ten pieces at another gain: more counts, no line
    shape = np.full(NB, 1.6)
    shape[OC.LINE] = 0.7
    o[low] = rng.poisson(p[low] * shape)
    ok = OC.normal(t, o, p)
    piece = ((t - t[0]) // 64).astype(int)
    assert not ok[low].any()
    assert not ok[(piece >= 20 - OC.GUARD) & (piece < 30 + OC.GUARD)].any()
    assert ok[piece < 20 - OC.GUARD - 1].all() and ok[piece >= 30 + OC.GUARD + 1].all()


def test_normal_mode_keeps_everything_when_nothing_is_off_and_drops_short_pieces():
    t, o, p = seconds(64 * 20, seed=2)
    assert OC.normal(t, o, p).all()
    keep = np.r_[np.arange(64 * 10), 64 * 15 + np.arange(10)]       # a piece of ten seconds on its own
    ok = OC.normal(t[keep], o[keep], p[keep])
    assert ok[:64 * 10].all() and not ok[64 * 10:].any()
    assert len(OC.normal(t[:0], o[:0], p[:0])) == 0


def toy(n=60, seed=0, view_s=4000, occ_s=3000, rate=15.0):
    """Observations whose background is off by a level and by a line, the same in view and occulted; the occulted
    spectrum lacks 1% below bin 8 (sky background) and has 0.8% more above bin 21 (albedo)."""
    rng = np.random.default_rng(seed)
    line = np.zeros(NB)
    line[13:16] = 1.0
    truth = 1 + rng.normal(0, 0.01, n)[:, None] + rng.normal(0.012, 0.01, n)[:, None] * line
    geo = np.ones(NB)
    geo[:8], geo[21:] = 0.99, 1.008
    vp, op = np.full((n, NB), rate * view_s), np.full((n, NB), rate * occ_s)
    return rng.poisson(vp * truth).astype(float), vp, rng.poisson(op * truth * geo).astype(float), op


def test_fit_finds_the_slope_and_the_difference_between_sky_and_earth():
    vo, vp, oo, op = toy(n=400)
    cal = OC.fit(vo, vp, oo, op)
    slope, offset = np.asarray(cal["slope"]), np.asarray(cal["offset"])
    assert np.all(slope > 0.8) and np.all(slope <= OC.MAX_SLOPE)
    assert abs(offset[:8].mean() - 0.01) < 0.003 and abs(offset[21:].mean() + 0.008) < 0.003
    assert abs(offset[9:13].mean()) < 0.003


def test_correction_removes_level_and_line_on_new_observations():
    cal = OC.fit(*toy(n=300, seed=1))
    vo, vp, oo, op = toy(n=100, seed=2)
    before, after = [], []
    for j in range(len(vo)):
        f, noise, info = OC.correction(oo[j], op[j], cal, 3000)
        assert info["applied"] and np.all(noise > 0) and np.all(noise < 1e-4)
        before.append(vo[j] / vp[j] - 1)
        after.append(vo[j] / (vp[j] * f) - 1)
    before, after = np.array(before), np.array(after)
    assert abs(after[:, 13:16].mean()) < 0.003 < before[:, 13:16].mean()
    assert after[:, 13:16].mean(1).std() < 0.5 * before[:, 13:16].mean(1).std()
    assert after.mean(1).std() < 0.4 * before.mean(1).std()


def test_normal_mode_keeps_a_background_well_below_the_trees():
    t, o, p = seconds(64 * 40, seed=4)
    shape = np.full(NB, 0.86)
    shape[OC.LINE] = 0.80                                           # lines fall more than the continuum
    o = np.random.default_rng(5).poisson(p * shape).astype(float)
    assert OC.normal(t, o, p).all()


def test_a_shift_far_outside_the_training_is_taken_in_full_a_usual_one_as_before():
    cal = OC.fit(*toy(n=300, seed=6))
    assert 0 < cal["state_var"] < 1e-3
    _, _, oo, op = toy(n=50, seed=7)
    for j in range(len(oo)):                                        # inside: the same factor as the linear rule
        f, _, info = OC.correction(oo[j], op[j], cal, 3000)
        assert info["outside_training"] < 0.2
    far = oo[0] * 0.86                                              # the whole background 14% below the trees
    f, noise, info = OC.correction(far, op[0], cal, 3000)
    assert info["outside_training"] > 0.99
    assert abs((f[8:21] - 1).mean() - (far[8:21].sum() / op[0][8:21].sum() - 1)) < 0.005
    linear = dict(cal)
    linear.pop("state_var")
    f0, _, info0 = OC.correction(far, op[0], linear, 3000)
    assert info0["outside_training"] == 0 and np.abs(f - 1).mean() >= np.abs(f0 - 1).mean()


def test_few_occulted_seconds_leave_the_prediction_alone():
    cal = OC.fit(*toy(n=200, seed=3))
    f, noise, info = OC.correction(None, None, cal)
    assert not info["applied"] and np.all(f == 1) and np.all(noise == 0)
    f, _, info = OC.correction(np.full(NB, 500.0), np.full(NB, 480.0), cal, OC.MIN_SECONDS - 1)
    assert not info["applied"] and np.all(f == 1)
    # with very few counts the correction is weak even when it is applied
    few = OC.correction(np.full(NB, 55.0), np.full(NB, 50.0), cal, OC.MIN_SECONDS)[0]
    many = OC.correction(np.full(NB, 55000.0), np.full(NB, 50000.0), cal, 5000)[0]
    assert np.all(np.abs(few - 1) < 0.5 * np.abs(many - 1))


def test_a_changed_shape_with_the_right_total_is_outside_only_when_all_bins_are_looked_at():
    from neubach.data import dataset as D
    from neubach.models import nuisance as N

    rng = np.random.default_rng(8)
    n, nb, kev = 150, D.N_SPEC, D.pi_to_kev(D.SPEC_EDGES)
    rate = np.linspace(3e5, 4e4, nb)
    p = np.tile(rate, (n, 1))
    o = rng.poisson(p * (1 + 0.012 * rng.normal(size=(n, 1)))).astype(float)       # blank sky: a level error of 1.2%
    names, A = N.shapes(kev, rate)
    C = np.diag([0.012 ** 2] + [1e-3 ** 2, 1e-4 ** 2] + [0.2 ** 2] * (len(names) - 3))   # amplitudes as on real blank sky
    cal = OC.shape_state(o, p, OC.wide_shapes(A, C)) | {"state_mean": 0.0, "state_var": 0.012 ** 2}
    band = {k: v for k, v in cal.items() if not k.startswith("shape")}
    assert max(OC.outside(oi, pi, cal) for oi, pi in zip(o[:40], p[:40])) < 0.05         # blank sky stays inside
    assert OC.outside(rng.poisson(rate * 0.86).astype(float), rate, cal) > 0.99          # the level 14% low: outside, as before
    line = A[:, names.index("line 67.3 keV")]
    shape = -4.0 * line                                                                  # the 67 keV line weaker by 4% of the total rate
    shape[OC.STATE] -= (shape[OC.STATE] * rate[OC.STATE]).sum() / rate[OC.STATE].sum()   # the total of 26 - 100 keV unchanged
    changed = rng.poisson(rate * (1 + shape)).astype(float)
    assert abs(changed[OC.STATE].sum() / rate[OC.STATE].sum() - 1) < 2e-3
    assert OC.outside(changed, rate, band) < 0.05 and OC.outside(changed, rate, cal) > 0.99
