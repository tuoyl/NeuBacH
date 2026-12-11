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
    z, zx, ratio = SC.fit_pulls(ps, np.random.default_rng(6), draws=2, views=diagonal)
    assert pulls({k: v for k, v in zx.items() if k[1] == 100.0}, 0).min() > 1.3                     # the common level is missing
    assert max(np.nanmedian(v[:, :, 0]) for v in ratio.values()) < 0.9
    full = [{"error": 0.004 * b, "shapes": (0.006 * b)[None, :]}] * len(ps)                          # the level as a fitted shape
    z2, zx2, ratio2 = SC.fit_pulls(ps, np.random.default_rng(6), draws=2, views=full)
    assert max(abs(pulls(zx2, j) - pulls(z2, j)).max() for j in (0, 1)) < 0.03
    assert max(abs(np.nanmedian(v[:, :, j]) - 1) for v in ratio2.values() for j in (0, 1)) < 0.03
