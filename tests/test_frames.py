"""neubach.data.frames gives the frames of the pandas calls it stands for."""

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from neubach.data import frames as F


@pytest.fixture
def table(tmp_path):
    rng = np.random.default_rng(3)
    n = 5000
    df = pd.DataFrame({
        "time": 1.0e8 + np.arange(n, dtype=float),
        "obsid": np.repeat([f"P01{k:08d}" for k in range(10)], n // 10),
        "exp_id": np.repeat([f"P01{k:08d}01-20200101-01-01" for k in range(10)], n // 10),
        "live": rng.random(n).astype(np.float32),
        "mask_good": rng.random(n) > 0.5,
        "s_00": rng.poisson(5, n).astype(np.int32),
        "p_00": rng.random(n).astype(np.float32),
        "big": rng.integers(0, 1 << 40, n),
    })
    path = tmp_path / "t.parquet"
    df.to_parquet(path, index=False, row_group_size=700)
    return path, df


def test_read_is_read_parquet(table):
    path, _ = table
    assert_frame_equal(F.read(path), pd.read_parquet(path))
    cols = ["time", "obsid", "s_00"]
    assert_frame_equal(F.read(path, cols), pd.read_parquet(path, columns=cols))
    assert F.columns(path) == list(pd.read_parquet(path).columns)


def test_read_rows_is_a_filter_numbered_from_zero(table, monkeypatch):
    path, _ = table
    monkeypatch.setattr(F, "BATCH", 512)                      # several batches, not aligned with the row groups
    whole = pd.read_parquet(path)
    rows = whole.mask_good.to_numpy()
    assert_frame_equal(F.read(path, rows=rows), whole[rows].reset_index(drop=True))
    assert_frame_equal(F.read(path, ["time", "p_00"], rows=rows), whole.loc[rows, ["time", "p_00"]].reset_index(drop=True))
    assert len(F.read(path, rows=np.zeros(len(whole), bool))) == 0
    with pytest.raises(ValueError):
        F.read(path, rows=rows[:-1])


def test_unique_and_in_order(table):
    _, df = table
    assert F.unique(df, ["time", "obsid"]) is df
    twice = pd.concat([df, df.iloc[100:200]], ignore_index=True)
    assert_frame_equal(F.unique(twice, ["time", "obsid"]), twice.drop_duplicates(["time", "obsid"]))
    assert F.in_order(df) is df
    mixed = df.sample(frac=1, random_state=1)
    assert_frame_equal(F.in_order(mixed), mixed.sort_values("time").reset_index(drop=True))
    part = df[df.mask_good]
    assert_frame_equal(F.in_order(part), part.sort_values("time").reset_index(drop=True))


def merged(df, other, keys):
    return df.drop(columns=[c for c in other.columns if c in df.columns and c not in keys]).merge(other, on=keys, how="left")


def test_attach_is_the_left_merge(table):
    _, df = table
    rng = np.random.default_rng(5)
    other = pd.DataFrame({"time": df.time, "obsid": df.obsid, "live": rng.random(len(df)), "veto": rng.random(len(df)).astype(np.float32),
                          "flag": rng.random(len(df)) > 0.3, "name": df.exp_id.str[:5]}).sample(frac=1, random_state=2).reset_index(drop=True)
    pred = df[df.mask_good].reset_index(drop=True)
    before = pred.copy()
    out = F.attach(pred, other, ["time", "obsid"])
    assert_frame_equal(out, merged(before, other, ["time", "obsid"]))
    assert_frame_equal(pred, before)                           # the frame given is not changed
    assert_frame_equal(F.attach(pred, other[["time", "veto"]], ["time"]), merged(before, other[["time", "veto"]], ["time"]))


def test_attach_falls_back_to_the_merge(table):
    _, df = table
    pred = df[df.mask_good].reset_index(drop=True)
    some = pd.DataFrame({"time": df.time[::2], "veto": np.arange(len(df))[::2]})          # rows without a partner
    assert_frame_equal(F.attach(pred, some, ["time"]), merged(pred, some, ["time"]))
    twice = pd.concat([pd.DataFrame({"time": df.time, "veto": 1.0}), pd.DataFrame({"time": df.time[:50], "veto": 2.0})], ignore_index=True)
    assert_frame_equal(F.attach(pred, twice, ["time"]), merged(pred, twice, ["time"]))    # a partner twice
