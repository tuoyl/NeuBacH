import numpy as np

from neubach.data import dataset as D
from neubach.eval import scorecard as SC


def products(n, scale, seed):
    """Synthetic products whose background is off by ``scale`` times what their covariance states."""
    rng = np.random.default_rng(seed)
    kev = D.pi_to_kev(np.asarray(D.SPEC_EDGES)).astype(float)
    b = 5e4 * (kev[:-1] / kev[0]) ** -0.5
    cov = np.full((39, 39), 0.006 ** 2) + np.eye(39) * 0.004 ** 2          # a common level and an independent rest
    chol = np.linalg.cholesky(cov)
    out = []
    for _ in range(n):
        delta = scale * (chol @ rng.normal(size=39))
        out.append({"exposure": 5000.0, "background": b, "covariance": cov, "observed": rng.poisson(b * (1 + delta)).astype(float),
                    "energy": kev, "response": np.eye(39) * 5000.0})
    return out


def pulls(z, j):
    return np.array([np.sqrt(np.nanmean(v[:, :, j] ** 2)) for v in z.values()])


def test_two_parameter_fits_have_unit_pull_when_the_covariance_is_true():
    z = SC.fit_pulls(products(60, 1.0, 1), np.random.default_rng(2), draws=2)
    assert set(z) == {(s, f) for s in SC.INJECTION_SPECTRA for f in SC.INJECTED_FIT}
    assert all(np.isfinite(v).mean() > 0.9 for v in z.values())
    bright = {k: v for k, v in z.items() if k[1] == 100.0}      # at 10 mCrab the fit is not linear enough for a unit pull
    for j in (0, 1):
        assert np.abs(pulls(bright, j) - 1).max() < 0.3, pulls(bright, j)


def test_an_understated_covariance_shows_in_the_pull():
    z = SC.fit_pulls(products(40, 3.0, 3), np.random.default_rng(4), draws=2)
    assert pulls(z, 0).min() > 1.6, pulls(z, 0)


def test_xspec_reading_of_the_diagonal_understates_and_of_the_full_shapes_agrees():
    from neubach.products import xspec as XS
    ps = products(40, 1.0, 5)
    b, cov = ps[0]["background"], ps[0]["covariance"]
    diagonal = [{"error": np.sqrt(np.diag(cov)) * b, "shapes": None}] * len(ps)                       # today's files: SYS_ERR only
    z, zx, ratio, _ = SC.fit_pulls(ps, np.random.default_rng(6), draws=2, views=diagonal)
    assert pulls({k: v for k, v in zx.items() if k[1] == 100.0}, 0).min() > 1.3                     # the common level is missing
    assert max(np.nanmedian(v[:, :, 0]) for v in ratio.values()) < 0.9
    full = [{"error": 0.004 * b, "shapes": (0.006 * b)[None, :]}] * len(ps)                          # the level as a fitted shape
    z2, zx2, ratio2, check = SC.fit_pulls(ps, np.random.default_rng(6), draws=2, views=full)
    assert max(abs(pulls(zx2, j) - pulls(z2, j)).max() for j in (0, 1)) < 0.03
    assert max(abs(np.nanmedian(v[:, :, j]) - 1) for v in ratio2.values() for j in (0, 1)) < 0.03
    # validity (H29): no fit of the XSPEC reading ends above the statistic at the covariance fit's solution
    assert max(np.nanmax(v[:, :, 0]) for v in check.values()) < 0.01
    # goodness of fit as the product's script states it: chi-square plus the squared amplitudes has channels minus the
    # source's parameters degrees of freedom when the covariance is true
    reduced = np.concatenate([v[:, :, 1].ravel() for v in check.values()]) / (39 - 2)
    assert abs(np.nanmean(reduced) - 1) < 0.05, np.nanmean(reduced)


def test_files_for_xspec_hold_the_covariance(tmp_path):
    from neubach.products import xspec as XS
    rng = np.random.default_rng(7)
    rate = 10.0 * (np.arange(39) + 5.0) ** -0.3
    A, rest = rng.normal(0, 0.01, (39, 11)), np.full(39, 0.004)
    C = np.diag(rng.uniform(0.5, 2.0, 11))
    f = XS.write(tmp_path, "P0", rate, 4000.0, A, C, rest)
    assert all(p.exists() for p in f.values())
    v = XS.view(tmp_path / "P0_he_bkg.pha")                    # found by the name of the product's background file
    counts = rate * 4000.0
    assert np.allclose(v["error"], rest * counts, rtol=1e-6)
    assert v["shapes"].shape == (11, 39)
    assert np.allclose(v["shapes"].T @ v["shapes"], (A @ C @ A.T) * np.outer(counts, counts), rtol=1e-4, atol=1e-6 * counts.max() ** 2 * 1e-4)
    text = f["xcm"].read_text()
    assert text.count("gauss 0.0 1.0") == 11 and "backgrnd 1 P0_he_bkg_xspec.pha" in text


def test_the_xspec_fit_reaches_its_minimum_when_amplitudes_of_order_one_are_needed():
    """H29 (mentor review 15, condition 2). The fixture: predicted background, error and the 11 shapes of one product
    (no observed counts), the counts of 1 mCrab of a Crab-like source, and synthetic counts drawn with amplitudes up
    to 2.1 and 8 mCrab. With the first minimiser settings (x_scale = max(|start|, 1e-3), scipy's default tolerances)
    the fit ran out of evaluations at a statistic of 129.6 with its largest amplitude at 0.02; the minimum is near 22
    with amplitudes up to 2.1 (recorded 2026-12-11). The statistic is computed here, not taken from the module, so
    that the test runs on the code before the repair too, and fails there."""
    from pathlib import Path

    from neubach.products import xspec as XS
    d = np.load(Path(__file__).parent / "data" / "xspec_stall.npz")
    o, b, error, shapes = d["observed"], d["background"], d["error"], d["shapes"]
    model = lambda x: x[0] * d["unit"] * (d["kev"] / 50.0) ** -(min(max(x[1], 0.0), 6.0) - 2.1)       # noqa: E731
    sd = np.sqrt(np.maximum(o, 1.0) + error ** 2)
    g = np.column_stack([np.zeros(39)] + [w / sd for w in shapes])

    def profiled(index):                                   # flux and amplitudes solved exactly at this index
        g[:, 0] = model([1.0, index]) / sd
        c = np.linalg.solve(g.T @ g + np.diag([0.0] + [1.0] * 11), g.T @ ((o - b) / sd))
        r = (o - b) / sd - g @ c
        return float(r @ r + c[1:] @ c[1:]), c
    x, e = XS.fit(o, b, model, [10.0, 2.1], error, shapes)
    at_fit, c = profiled(x[1])
    best = min(profiled(i)[0] for i in np.linspace(0.5, 4.0, 701))
    assert abs(c[0] / x[0] - 1) < 1e-3, (c[0], x[0])          # the returned flux is the best flux at the returned index
    assert at_fit < best + 0.01, (at_fit, best)                # and the returned index is at the minimum of the profile
    assert np.abs(c[1:]).max() > 1.5 and best < 30
