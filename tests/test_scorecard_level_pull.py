import numpy as np

from neubach.eval import scorecard as SC


def test_stated_level_error_of_a_common_and_of_an_independent_error():
    b = np.full(39, 10.0)
    common = np.full((39, 39), 0.01 ** 2)                       # every channel moves together by 1 per cent
    assert abs(SC.stated_level_error(b, common) - 0.01) < 1e-12
    independent = np.eye(39) * 0.01 ** 2                        # 21 channels of the band, each on its own
    assert abs(SC.stated_level_error(b, independent) - 0.01 / np.sqrt(21)) < 1e-12


def test_level_pull_is_one_for_true_errors_and_scales_with_them():
    rng = np.random.default_rng(3)
    n = 4000
    stated, counting = np.full(n, 0.006), np.full(n, 0.003)
    level = rng.normal(0, np.hypot(0.006, 0.003), n)
    keep = np.ones(n, bool)
    assert abs(SC.level_pull(level, stated, counting, keep) - 1) < 0.04
    assert abs(SC.level_pull(2 * level, stated, counting, keep) - 2) < 0.08
    assert np.isnan(SC.level_pull(level, stated, counting, np.arange(n) < 2))
