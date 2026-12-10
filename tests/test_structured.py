"""The structured model: its parts, and a saved fit applied to arrays."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from neubach.models import structured as M2  # noqa: E402

NAMES = M2.GEO + ["veto_s32", "pm_s32"]


def inputs(n=50, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(1, 40, (n, len(NAMES))).astype(np.float32)
    return x, rng.uniform(50, 150, (n, 3)).astype(np.float32)


def test_geometry_is_bounded_and_periodic():
    x, _ = inputs()
    y = x.copy()
    y[:, NAMES.index("lon")] += 360.0
    g, h = M2.geometry(x, NAMES), M2.geometry(y, NAMES)
    assert g.shape == (50, 13) and np.allclose(g, h, atol=1e-4)


def test_monitor_not_positive_counts_as_small():
    x, _ = inputs()
    x[0, NAMES.index("pm_s32")] = 0.0
    m = M2.monitors(x, NAMES, ["veto_s32", "pm_s32"])
    assert np.isfinite(m).all() and m[0, 1] == pytest.approx(np.log(1e-3))


def test_parts_are_positive_and_activation_is_linear_in_the_states():
    model = M2.Model(13, 2, 3, torch.full((M2.N,), 5.0))
    g, m, s = torch.randn(8, 13), torch.randn(8, 2), torch.rand(8, 3) + 0.5
    prompt, act, const = model.parts(g, m, s)
    assert (prompt > 0).all() and (act > 0).all() and (const > 0).all()
    assert torch.allclose(model.parts(g, m, 2 * s)[1], 2 * act, rtol=1e-5)
    assert torch.allclose(model(g, m, s), prompt + act + const)


def test_saved_fit_gives_the_rate_of_the_model_and_nan_for_a_missing_input(tmp_path):
    torch.manual_seed(0)
    x, st = inputs()
    which = ["veto_s32", "pm_s32"]
    geo, mon = M2.geometry(x, NAMES), M2.monitors(x, NAMES, which)
    g_mu, g_sd, m_mu, s_mu = geo.mean(0), geo.std(0) + 1e-6, mon.mean(0), st.mean(0)
    model = M2.Model(13, 2, 3, torch.full((M2.N,), 5.0))
    torch.save({"state": model.state_dict(), "geo_mu": g_mu, "geo_sd": g_sd, "mon_mu": m_mu, "state_mu": s_mu, "monitors": which}, tmp_path / "model.pt")
    T = lambda v: torch.as_tensor(v, dtype=torch.float32)  # noqa: E731
    with torch.no_grad():
        want = model(T((geo - g_mu) / g_sd), T(mon - m_mu), T(st / s_mu)).numpy()
    x[3, NAMES.index("cor")] = np.nan
    got = M2.Saved(tmp_path / "model.pt", device="cpu").rate(x, NAMES, st, step=16)
    assert np.isnan(got[3]).all()
    keep = np.arange(len(x)) != 3
    assert np.allclose(got[keep], want[keep], rtol=1e-4)


def test_edge_predicts_low_elevations_as_the_edge(tmp_path):
    torch.manual_seed(0)
    x, st = inputs()
    geo = M2.geometry(x, NAMES)
    model = M2.Model(13, 0, 3, torch.full((M2.N,), 5.0))
    torch.save({"state": model.state_dict(), "geo_mu": geo.mean(0), "geo_sd": geo.std(0) + 1e-6, "mon_mu": np.zeros(0, np.float32), "state_mu": st.mean(0), "monitors": []},
               tmp_path / "model.pt")
    saved = M2.Saved(tmp_path / "model.pt", device="cpu")
    low, at = x.copy(), x.copy()
    low[:, NAMES.index("elv")], low[:, NAMES.index("dye_elv")] = -20.0, 3.0
    at[:, NAMES.index("elv")], at[:, NAMES.index("dye_elv")] = M2.ELV_EDGE, M2.ELV_EDGE
    assert np.allclose(saved.rate(low, NAMES, st, edge=True), saved.rate(at, NAMES, st), rtol=1e-5)
    assert not np.allclose(saved.rate(low, NAMES, st), saved.rate(at, NAMES, st), rtol=1e-3)
    high = x.copy()
    high[:, NAMES.index("elv")], high[:, NAMES.index("dye_elv")] = 40.0, 60.0
    assert np.array_equal(saved.rate(high, NAMES, st, edge=True), saved.rate(high, NAMES, st))


def test_neighbour_factors_take_near_observations_and_fall_back():
    day = 86400.0
    start = np.array([0.0, 10, 20, 200, 400]) * day
    pred = np.full((5, 3), 100.0)
    counts = pred * np.array([1.1, 1.1, 1.1, 0.9, 0.9])[:, None]
    usable = np.ones(5, bool)
    f = M2.neighbour_factors(start, counts, pred, usable, np.array([15 * day, 300 * day, 15 * day + 1000 * day]))
    assert np.allclose(f[0], 1.1)                       # three neighbours within 30 d
    assert np.allclose(f[1], 1.0)                       # fewer than three within 120 d: no correction
    assert np.allclose(f[2], 1.0)
    usable[1] = False
    f = M2.neighbour_factors(start, counts, pred, usable, np.array([15 * day]))
    assert np.allclose(f[0], 1.0)                       # two left within 30 d and within 120 d: no correction


def test_hybrid_has_the_total_of_the_trees_and_the_shape_of_the_model():
    rng = np.random.default_rng(1)
    trees, shape = rng.uniform(1, 5, (6, M2.N)), rng.uniform(1, 5, (6, M2.N))
    shape[2] = np.nan
    h = M2.hybrid(trees, shape)
    keep = np.arange(6) != 2
    assert np.allclose(h.sum(1), trees.sum(1))
    assert np.allclose(h[keep] / h[keep].sum(1, keepdims=True), shape[keep] / shape[keep].sum(1, keepdims=True))
    assert np.array_equal(h[2], trees[2])


def test_narrow_keeps_a_smooth_ratio_out_and_a_line_in():
    from neubach.data import dataset as D
    kev = D.pi_to_kev(D.SPEC_EDGES)
    x = np.log(np.sqrt(kev[:-1] * kev[1:]) / 60.0)
    trees = np.full((3, M2.N), 10.0)
    smooth = trees * np.exp(0.05 + 0.1 * x - 0.03 * x ** 2)
    assert np.allclose(M2.narrow(trees, smooth), trees)              # a smooth difference changes nothing
    line = smooth.copy()
    line[:, 14] *= 1.2
    out = M2.narrow(trees, line)
    assert out[0, 14] / trees[0, 14] > 1.15                           # the line comes through
    assert abs(np.delete(out[0] / trees[0], 14).mean() - 1) < 0.01
    use = np.array([True, False, True])
    out = M2.narrow(trees, line, use=use)
    assert np.array_equal(out[1], trees[1]) and not np.allclose(out[0], trees[0])


def test_line_window_changes_only_the_window_and_only_its_excess():
    trees = np.full((2, M2.N), 10.0)
    shape = trees * 1.07                                      # a level difference: nothing to take
    assert np.allclose(M2.line_window(trees, shape, 13, 15), trees)
    shape[:, 13:16] *= 1.1                                   # the line 10% stronger than its neighbours
    out = M2.line_window(trees, shape, 13, 15)
    assert np.allclose(out[:, 13:16], 11.0) and np.array_equal(np.delete(out, [13, 14, 15], axis=1), np.delete(trees, [13, 14, 15], axis=1))
    out = M2.line_window(trees, shape, 13, 15, use=np.array([False, True]))
    assert np.array_equal(out[0], trees[0]) and np.allclose(out[1, 13:16], 11.0)


def test_neighbour_factors_shape_only_minimum_age_and_median():
    day = 86400.0
    start = np.array([0.0, 1, 2, 3, 28]) * day
    pred = np.full((5, 3), 100.0)
    counts = pred * 1.10
    counts[:4, 1] *= 1.05                                    # a line 5% stronger in the four early observations
    counts[4] = pred[4] * np.array([3.0, 1.0, 1.0])          # one observation the model gets badly wrong
    usable = np.ones(5, bool)
    target = np.array([30 * day])
    f = M2.neighbour_factors(start, counts, pred, usable, target, before=True, shape_only=True)
    assert abs(f[0].mean() - 1) < 0.2 and f[0, 0] > 1.2      # the level of the neighbours is gone, the bad one still pulls
    f = M2.neighbour_factors(start, counts, pred, usable, target, before=True, shape_only=True, robust=True)
    assert np.allclose(f[0], np.array([1.0, 1.05, 1.0]) / (3.05 / 3), atol=0.002)    # the median ignores it
    f = M2.neighbour_factors(start, counts, pred, usable, target, before=True, nearest=5.0, shape_only=True, robust=True)
    assert np.allclose(f[0], np.array([1.0, 1.05, 1.0]) / (3.05 / 3), atol=0.002)    # only the four that are 5 days old
    f = M2.neighbour_factors(start[3:], counts[3:], pred[3:], usable[3:], target, before=True, nearest=5.0)
    assert np.allclose(f[0], 1.0)                             # one neighbour left: no correction


def test_a_ratio_monitor_ignores_a_common_loss_of_rate():
    x, _ = inputs()
    y = x.copy()
    for n in ("veto_s32", "pm_s32"):
        y[:, NAMES.index(n)] *= 0.69
    assert np.allclose(M2.monitors(x, NAMES, ["veto_s32/pm_s32"]), M2.monitors(y, NAMES, ["veto_s32/pm_s32"]), atol=1e-5)
    assert not np.allclose(M2.monitors(x, NAMES, ["veto_s32"]), M2.monitors(y, NAMES, ["veto_s32"]), atol=1e-3)


def test_csi_scale_finds_a_common_loss_and_leaves_the_rest():
    rng = np.random.default_rng(3)
    names = M2.GEO + list(M2.CSI_OTHER) + [M2.CSI_TOTAL, "csi_b0_s256"]
    n = 4000
    x = rng.uniform(1, 40, (n, len(names)))
    veto = x[:, names.index("veto_s32")]
    x[:, names.index(M2.CSI_TOTAL)] = 20 * veto ** 0.8 * np.exp(rng.normal(0, 0.02, n))
    x[:, names.index("csi_b0_s256")] = 0.1 * x[:, names.index(M2.CSI_TOTAL)]
    obs = np.repeat(np.arange(8), n // 8)
    coef = M2.csi_fit(x, names, obs < 6)
    y = x.copy()
    y[obs == 7, names.index(M2.CSI_TOTAL)] *= 0.69
    y[obs == 7, names.index("csi_b0_s256")] *= 0.69
    s = M2.csi_log_scale(y, names, obs, coef, np.ones(n, bool))
    assert abs(np.exp(s[obs == 7][0]) - 0.69) < 0.01 and np.abs(s[obs < 7]).max() < 0.01
    y2 = y.copy()
    y2[obs == 5, names.index(M2.CSI_TOTAL)] *= 1.04                  # a drift of a few per cent is not instrumental
    s2 = M2.csi_log_scale(y2, names, obs, coef, np.ones(n, bool), threshold=0.1)
    assert np.all(s2[obs == 5] == 0) and abs(np.exp(s2[obs == 7][0]) - 0.69) < 0.01
    z = M2.csi_scaled(y, names, s)
    assert np.allclose(z[obs == 7, names.index("csi_b0_s256")], x[obs == 7, names.index("csi_b0_s256")], rtol=0.02)
    assert np.array_equal(z[:, names.index("veto_s32")], y[:, names.index("veto_s32")])


def _csi_inputs(n=4000, seed=0):
    """Seconds of four observations with CsI rates that follow the shield rate; names as the detector needs them."""
    rng = np.random.default_rng(seed)
    names = M2.GEO + list(M2.CSI_OTHER) + [M2.CSI_TOTAL, *M2.CSI_BANDS, "csia_b0_s256"]
    x = rng.uniform(1, 40, (n, len(names)))
    veto = x[:, names.index("veto_s32")]
    for j, c in enumerate([M2.CSI_TOTAL, *M2.CSI_BANDS, "csia_b0_s256"]):
        x[:, names.index(c)] = (100 + 10 * j) * veto ** 0.5 * np.exp(rng.normal(0, 0.01, n))
    return x, names, np.repeat(["a", "b", "c", "d"], n // 4)


def test_csi_step_needs_all_bands_and_scales_by_the_total():
    x, names, obs = _csi_inputs()
    coef = M2.csi_step_fit(x, names, np.ones(len(x), bool))
    assert coef.shape[1] == 10
    scale, fired = M2.csi_step_scale(x, names, obs, coef, np.ones(len(x), bool))
    assert not fired and np.all(scale == 0)
    y = x.copy()
    b = obs == "b"                                             # every CsI rate 30% low, the bands by 20 to 40%
    for j, c in enumerate([M2.CSI_TOTAL, *M2.CSI_BANDS]):
        y[b, names.index(c)] *= 0.7 if j == 0 else 0.6 + 0.02 * j
    c_ = obs == "c"                                            # only the total high: another state, not a CsI scale
    y[c_, names.index(M2.CSI_TOTAL)] *= 1.3
    d = obs == "d"                                             # eight bands low, one not
    for c in M2.CSI_BANDS[:8]:
        y[d, names.index(c)] *= 0.7
    scale, fired, per = M2.csi_step_scale(y, names, obs, coef, np.ones(len(y), bool), table=True)
    assert list(fired) == ["b"] and abs(fired["b"] - np.log(0.7)) < 0.01
    assert np.all(scale[~b] == 0) and np.allclose(scale[b], fired["b"])
    assert abs(per.loc["c", "total"] - np.log(1.3)) < 0.01
    z = M2.csi_scaled(y, names, scale)                         # one factor for every CsI column of the observation
    assert np.allclose(z[b][:, names.index("csia_b0_s256")], y[b][:, names.index("csia_b0_s256")] / np.exp(fired["b"]))
    assert np.allclose(z[b][:, names.index(M2.CSI_TOTAL)], x[b][:, names.index(M2.CSI_TOTAL)], rtol=0.02)
    assert np.array_equal(z[~b], y[~b])
    scale, fired = M2.csi_step_scale(y, names, obs, coef, obs != "b")      # no usable second: left alone
    assert not fired


def test_a_step_scale_changes_only_its_rows_of_a_fit_without_a_scale(tmp_path):
    torch.manual_seed(0)
    rng = np.random.default_rng(1)
    names = M2.GEO + ["veto_s32", M2.CSI_TOTAL]
    x = rng.uniform(1, 40, (50, len(names))).astype(np.float32)
    st = rng.uniform(50, 150, (50, 3)).astype(np.float32)
    which = ["veto_s32", M2.CSI_TOTAL]
    geo, mon = M2.geometry(x, names), M2.monitors(x, names, which)
    model = M2.Model(13, 2, 3, torch.full((M2.N,), 5.0))
    with torch.no_grad():
        model.gamma.fill_(0.5)
    torch.save({"state": model.state_dict(), "geo_mu": geo.mean(0), "geo_sd": geo.std(0) + 1e-6, "mon_mu": mon.mean(0), "state_mu": st.mean(0), "monitors": which},
               tmp_path / "model.pt")
    saved = M2.Saved(tmp_path / "model.pt", device="cpu")
    plain = saved.rate(x, names, st, step=16)
    scale = np.zeros(50)
    scale[20:30] = np.log(0.7)
    got = saved.rate(x, names, st, step=16, log_scale=scale)
    rest = scale == 0
    assert np.array_equal(got[rest], plain[rest])                # bit by bit: rows without a scale take the path they always took
    y = x.copy()
    y[20:30, names.index(M2.CSI_TOTAL)] /= 0.7
    assert np.allclose(got[~rest], saved.rate(y, names, st, step=16)[~rest], rtol=1e-5)
    assert not np.allclose(got[~rest], plain[~rest], rtol=1e-2)
    assert np.array_equal(saved.rate(x, names, st, step=16, log_scale=np.zeros(50)), plain)


def _blank(n_in=60, n_out=30, offset=None, seed=0, level=0.0, one_off=None):
    """Blank-sky sums: campaigns every 10 days, 200 before the cut at 0 and after it; the prediction is exact inside."""
    rng = np.random.default_rng(seed)
    start = np.concatenate([-10.0 * np.arange(n_in, 0, -1), 10.0 * np.arange(1, n_out + 1)]) * 86400.0
    pred = np.tile(np.linspace(3e5, 1e5, 39), (len(start), 1))
    truth = pred.copy()
    out = start > 0
    if offset is not None:
        truth[out] = truth[out] * np.exp(offset)[None, :]
    truth[out] *= np.exp(level)
    if one_off is not None:
        truth[np.flatnonzero(out)[one_off]] *= 1.3
    return start, rng.poisson(truth).astype(float), pred


def test_state_factors_is_one_inside_and_without_data():
    start, counts, pred = _blank()
    f = M2.state_factors(start, counts, pred, 0.0, start[:60])
    assert np.all(f == 1.0)                                   # targets inside the training period
    f = M2.state_factors(start[:60], counts[:60], pred[:60], 0.0, np.array([5.0, 50.0]) * 86400)
    assert np.all(f == 1.0)                                   # no blank sky after the cut
    f = M2.state_factors(start, counts, pred, 0.0, np.array([12.0]) * 86400)
    assert np.all(f == 1.0)                                   # the only campaign so far is younger than the delay


def test_state_factors_follows_a_step_and_stays_near_one_without():
    off = np.zeros(39); off[13:16] = -0.03; off[3] = 0.02
    start, counts, pred = _blank(offset=off)
    f = M2.state_factors(start, counts, pred, 0.0, np.array([36.0, 250.0]) * 86400, level=False)
    want = np.exp(off) / (np.exp(off) * pred[0] / pred[0].sum()).sum()
    assert abs(f[1] / want - 1).max() < 0.004                 # after 24 campaigns
    assert abs(np.log(f[0, 13:16]).mean() / np.log(want[13:16]).mean() - 1) < 0.5       # three campaigns: more than half of it
    start, counts, pred = _blank(seed=1)
    f = M2.state_factors(start, counts, pred, 0.0, np.array([36.0, 250.0]) * 86400)
    assert abs(f - 1).max() < 0.004                           # nothing to follow: counting noise only is not followed


def test_state_factors_is_causal_and_clips_one_campaign():
    off = np.zeros(39); off[13:16] = -0.03
    start, counts, pred = _blank(offset=off, level=-0.02)
    target = np.array([155.0]) * 86400
    f = M2.state_factors(start, counts, pred, 0.0, target)
    late = start > 151 * 86400                                # younger than the delay of 5 days, or after the target
    changed = counts.copy(); changed[late] *= 2
    assert np.array_equal(f, M2.state_factors(start, changed, pred, 0.0, target))
    assert abs(f[0].mean() / np.exp(-0.02) - 1) < 0.006       # the level is followed after three campaigns
    f0, v0 = M2.state_factors(start, counts, pred, 0.0, target, variance=True)
    assert v0.shape == (1, 40) and np.all(v0 > 0) and np.sqrt(v0[0, :39]).max() < 0.01
    start, counts, pred = _blank(seed=2, one_off=9)           # the campaign at day 100 is 30% high in every bin
    f = M2.state_factors(start, counts, pred, 0.0, np.array([106.0]) * 86400)
    assert abs(f.mean() - 1) < 0.03                           # carried on with a tenth of it at most
    g = M2.state_factors(start, counts, pred, 0.0, np.array([106.0]) * 86400, clip=0.0)
    assert abs(g.mean() - 1) > abs(f.mean() - 1)


def test_monitor_activation_only_changes_the_listed_monitors():
    torch.manual_seed(0)
    geo, mon, states = torch.randn(40, len(M2.GEO)), 0.2 * torch.randn(40, 3), torch.rand(40, 2) + 0.5
    plain = M2.Model(len(M2.GEO), 3, 2, torch.ones(M2.N))
    split = M2.Model(len(M2.GEO), 3, 2, torch.ones(M2.N), act_mon=(1,))
    split.load_state_dict(plain.state_dict(), strict=False)
    with torch.no_grad():
        plain.gamma.copy_(0.3 * torch.randn(3, M2.N)); split.gamma.copy_(plain.gamma)
        split.v.fill_(-30.0)                                   # no activation in the monitor: the plain model
        assert torch.allclose(split(geo, mon, states), plain(geo, mon, states), rtol=1e-5)
        split.v.copy_(torch.log(torch.expm1(torch.full((2, 1), 0.1))))
        left = 1 - (states @ torch.full((2, 1), 0.1)) * torch.exp(-mon[:, 1:2])   # the prompt share of monitor 1
        want = plain.parts(geo, mon, states)[0] * left ** plain.gamma[1]
        assert torch.allclose(split.parts(geo, mon, states)[0], want, rtol=1e-4)
        assert torch.equal(split.parts(geo, mon, states)[1], plain.parts(geo, mon, states)[1])

def test_a_position_off_the_earth_gives_no_geometry():
    x = np.tile(np.array([[10.0, 20.0, 100.0, 1.0, 50.0, 60.0, 90.0, 1.0, 1000.0, 2000.0]]), (3, 1))
    x[1, M2.GEO.index("lat")] = x[1, M2.GEO.index("lon")] = -14317.0
    g = M2.geometry(x, M2.GEO)
    assert np.isfinite(g[[0, 2]]).all() and not np.isfinite(g[1]).all()


def test_line_state_follows_a_growing_deficit_in_counts_per_second_and_nothing_else():
    start, counts, pred = _blank(seed=4)
    live = np.full(len(start), 3000.0)
    rng = np.random.default_rng(5)
    out = start > 0
    missing = np.zeros(len(start))
    missing[out] = 0.03 * start[out] / start.max()                              # up to 3% of the line is missing at the end
    truth = pred.copy()
    truth[:, list(M2.LINE_BINS)] *= (1 - missing)[:, None]
    truth[out] *= 1.02                                                          # and the level of every bin is 2% off: not the line's business
    counts = rng.poisson(truth).astype(float)
    targets = np.array([-50.0, 12.0, 150.0, 295.0]) * 86400
    term = M2.line_state(start, counts, pred, live, 0.0, targets)
    assert term.shape == (4, 3) and np.all(term[:2] == 0)                       # inside the training; the first campaign is younger than the delay
    rate = pred[0, list(M2.LINE_BINS)] / 3000.0
    assert np.allclose(term[2] / rate, -0.015 * 1.02, atol=0.004)               # what is missing at that time, in counts per second
    assert np.allclose(term[3] / rate, -0.029 * 1.02, atol=0.005)
    flat = M2.line_state(start, rng.poisson(pred * np.where(out, 1.02, 1.0)[:, None]).astype(float), pred, live, 0.0, targets)
    assert np.all(np.abs(flat / rate) < 0.003)                                  # a level alone gives no term
