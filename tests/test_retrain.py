import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts" / "cross_year"))
import retrain as R  # noqa: E402


def frame(n_obs=47, seconds=20):
    rng = np.random.default_rng(0)
    start = np.sort(rng.uniform(0, 1e7, n_obs))
    rows = [pd.DataFrame({"time": s + np.arange(seconds), "obsid": f"P{i:010d}"}) for i, s in enumerate(start)]
    return pd.concat(rows, ignore_index=True).sample(frac=1.0, random_state=1).reset_index(drop=True)


def test_every_observation_is_predicted_once_by_a_fit_that_has_not_seen_its_block():
    df = frame()
    block = R.blocks(df)
    assert df.groupby("obsid").apply(lambda g: block[g.index].nunique()).max() == 1          # an observation is never cut
    assert df.assign(b=block).groupby("b").obsid.nunique().max() == R.BLOCK
    tested = np.zeros(len(df), int)
    for k in range(3):
        split = R.fold_split(block, k, 3)
        test = (split == "test").to_numpy()
        tested += test
        assert set(split.unique()) == {"train", "valid", "test"}
        assert not set(block[test]) & set(block[~test])                                       # whole blocks
        assert not set(block[(split == "valid").to_numpy()]) & set(block[(split == "train").to_numpy()])
    assert (tested == 1).all()


def test_blocks_follow_the_order_of_time():
    df = frame()
    block = R.blocks(df)
    first = df.groupby(block).time.min().sort_index().to_numpy()
    assert (np.diff(first) > 0).all()
    final = R.final_split(block)
    assert set(final.unique()) == {"train", "valid"} and (final == "valid").mean() < 0.2


def test_a_ratio_fit_follows_its_monitor_below_the_range_of_the_training():
    """Counts proportional to a monitor that is also an input. A plain fit stays at the lowest rate it has seen
    when the monitor falls below the range of the training; a fit of the ratio to the monitor follows it down."""
    rng = np.random.default_rng(0)
    n = 6000
    m = np.concatenate([rng.uniform(1.0, 2.0, n - 500), np.full(500, 0.5)])       # the last rows: outside the range
    x = np.column_stack([m, rng.normal(size=n)]).astype(np.float32)
    y = rng.poisson(40.0 * m)
    split = np.where(np.arange(n) >= n - 500, "test", np.where(np.arange(n) % 5 == 0, "valid", "train"))
    use, live = np.ones(n, bool), np.ones(n)
    (_, _, plain), = R.fit_family(x, None, ["m", "noise"], use, split, live, [("plain", y)], rounds=300)
    (_, _, ratio), = R.fit_family(x, None, ["m", "noise"], use, split, live, [("ratio", y, np.log(m))], rounds=300)
    inside, outside = split != "test", split == "test"
    assert abs(plain[inside].sum() / y[inside].sum() - 1) < 0.02 and abs(ratio[inside].sum() / y[inside].sum() - 1) < 0.02
    assert plain[outside].mean() > 0.95 * 40.0                                    # the edge of the range (m = 1), not 20
    assert abs(ratio[outside].mean() / 20.0 - 1) < 0.05


def test_fit_all_leaves_seconds_without_a_monitor_out_of_a_ratio_fit():
    rng = np.random.default_rng(1)
    n = 3000
    from neubach.data import dataset as D
    from neubach.products import background as PB

    monitor = PB.monitor_columns()
    feats = sorted(set(monitor)) + ["noise"]
    x = np.column_stack([rng.uniform(1.0, 2.0, (n, len(feats) - 1)), rng.normal(size=n)]).astype(np.float32)
    x[:7, 0] = np.nan                                                             # the blind detector off
    df = pd.DataFrame({"mask_wide": True, "blind_on": True, "live": 1.0, "live_blind": 1.0, "obsid": "P0"}, index=range(n))
    for i in range(D.N_SPEC):
        df[R.S[i]], df[R.SB[i]] = rng.poisson(30.0 * np.nan_to_num(x[:, feats.index(monitor[i])], nan=1.5)), rng.poisson(2.0, n)
    split = pd.Series(np.where(np.arange(n) % 5 == 0, "valid", "train"))
    shifts = {}
    pred, _ = R.fit_all(df, x, split, feats, ["noise"], {"lo": [0, 1], "hi": [2, 3]}, None, "test", bins=[0, 38], monitor=monitor, shifts=shifts)
    assert monitor[38] == feats[0] and monitor[0] != feats[0]                     # the missing monitor is that of bin 38
    assert set(shifts) == {0, 38} and abs(shifts[0] - np.log(30.0)) < 0.03         # the mean ratio, kept for the prediction
    assert np.isnan(pred[:7, 38]).all() and np.isfinite(pred[7:, 38]).all()       # no monitor, no prediction
    assert np.isfinite(pred[:, 0]).all()
    assert abs(pred[7:, 38].sum() / df[R.S[38]].to_numpy()[7:].sum() - 1) < 0.03
