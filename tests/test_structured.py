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
