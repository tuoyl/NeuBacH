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
