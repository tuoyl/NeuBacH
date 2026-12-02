import numpy as np
import pandas as pd
import pytest

from neubach.data import dataset as D
from neubach.models import baseline as B
from neubach.models import slow as S
from tests.test_baseline import synthetic_table


def test_slow_level_is_the_excess_per_live_second_around_each_observation():
    rng = np.random.default_rng(0)
    n = 40
    time = np.arange(n) * 86400.0
    exposure = rng.uniform(4000, 9000, n)
    level = np.stack([0.02 * np.arange(n), np.full(n, -0.3)], axis=1)       # one rising, one constant
    expected = np.array([5.0, 2.0]) * exposure[:, None]
    counted = expected + level * exposure[:, None]
    own, err = S.slow_level(time, exposure, counted, expected, sigma_days=0)
    assert np.allclose(own, level)
    assert np.allclose(err, np.sqrt(counted) / exposure[:, None])
    pooled, perr = S.slow_level(time, exposure, counted, expected, sigma_days=3.0)
    assert np.allclose(pooled[10:-10], level[10:-10], atol=0.015)             # a straight line survives the averaging
    assert pooled[-1, 0] < level[-1, 0] and np.allclose(pooled[:, 1], -0.3)  # at the end it lags behind the rise
    assert (perr < 0.7 * err).all()
    line, lerr = S.slow_level(time, exposure, counted, expected, sigma_days=3.0, linear=True)
    assert np.allclose(line, level, atol=1e-9)                              # a fitted line follows the rise to the end
    assert lerr[-1, 0] > 1.5 * perr[-1, 0]                                   # at the price of a larger error there
    loo, _ = S.slow_level(time, exposure, counted, expected, sigma_days=3.0, leave_out=True)
    spike = counted.copy()
    spike[20] *= 2
    assert np.allclose(S.slow_level(time, exposure, spike, expected, sigma_days=3.0, leave_out=True)[0][20], loo[20])
    other, _ = S.slow_level(time, exposure, counted, expected, at=np.array([10.5 * 86400]), sigma_days=3.0)
    assert other.shape == (1, 2) and other[0, 0] == pytest.approx(0.21, abs=0.015)


def test_observation_sums_weight_the_time_with_the_live_time():
    df = pd.DataFrame({"obsid": ["a", "a", "b", "b"], "time": [0.0, 10.0, 100.0, 110.0]})
    counts = np.array([[1, 2], [3, 4], [5, 6], [7, 8]])
    rate = np.ones((4, 2))
    live = np.array([1.0, 3.0, 2.0, 2.0])
    ids, time, exposure, counted, expected = S.observation_sums(df, counts, rate, live, np.array([True, True, True, False]))
    assert list(ids) == ["a", "b"] and np.allclose(time, [7.5, 100.0]) and np.allclose(exposure, [4.0, 2.0])
    assert np.allclose(counted, [[4, 6], [5, 6]]) and np.allclose(expected, [[4, 4], [2, 2]])


def rising_table(seed=0):
    """Science and blind detector share a rate that follows the veto counter plus a
    level rising from observation to observation, beyond what the training set saw."""
    rng = np.random.default_rng(seed)
    df = synthetic_table(n_obs=24, n_sec=900, seed=seed)
    i = (df["time"].to_numpy() // 100_000).astype(float)
    extra = {}
    for k in range(2):
        rate = (20.0 + 5 * k) * (1 + 0.5 * df["veto"].to_numpy() / 500) + 6.0 * i / 23
        extra[f"sb_{k:02d}"] = rng.poisson(rate * 0.97)
        extra[f"s_{k:02d}"] = rng.poisson(1.1 * rate * 0.97)
    return pd.concat([df, pd.DataFrame(extra)], axis=1)


def test_blind_level_removes_the_bias_of_a_rise_beyond_the_training_range():
    pytest.importorskip("lightgbm")
    df = rising_table()
    split = D.split_obsids(df, "forward")
    test = (split == "test").to_numpy()
    targets = ["sb_00", "sb_01"]
    rate = S.reference(df, split, targets, rounds=300)
    assert rate.shape == (len(df), 2)
    total, levels = S.expected_blind(df, rate, sigma_days=1.0, targets=targets)
    assert len(levels) == 24 and {"time", "level_sb_00", "err_sb_00"} <= set(levels)
    assert levels.level_sb_00.iloc[-1] - levels.level_sb_00.iloc[0] == pytest.approx(6.0, rel=0.15)
    feats = B.ORBIT + B.PARTICLE
    for k in range(2):
        obs = df[f"s_{k:02d}"].to_numpy(float)[test].sum()
        _, plain = B.fit_band(df, split, None, feats, rounds=300, target=f"s_{k:02d}")
        _, ratio = B.fit_band(df, split, None, feats, rounds=300, target=f"s_{k:02d}",
                              expected=df["live"].to_numpy(float) * total[:, k])
        assert plain[test].sum() / obs < 0.97          # trees alone stay at the level of the training set
        assert ratio[test].sum() / obs == pytest.approx(1.0, abs=0.012)
