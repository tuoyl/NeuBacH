import numpy as np
import pandas as pd
import pytest

from neubach.data import dataset as D
from neubach.models import baseline as B


def synthetic_table(n_obs=20, n_sec=1500, seed=0):
    """Blank-sky-like table whose band rates follow one particle tracer plus a decaying term."""
    rng = np.random.default_rng(seed)
    frames = []
    for i in range(n_obs):
        t = np.arange(n_sec) + i * 100_000
        phase = 2 * np.pi * np.arange(n_sec) / 700 + rng.uniform(0, 6)
        veto = 500 + 300 * np.sin(phase)
        df = pd.DataFrame({"time": t, "obsid": f"P{i:010d}", "veto": veto})
        df["live"], df["live_blind"], df["blind_on"] = 0.97, 0.97, True
        df["mask_wide"] = True
        df["mask_good"] = np.arange(n_sec) % 3 > 0
        for c in B.ORBIT + B.INSTRUMENT + ["pm", "large_evt"]:
            df[c] = rng.normal(size=n_sec)
        for c in ("pm", "veto", "large_evt"):
            df[f"{c}_s32"] = df[c]
        df["act_00"] = np.exp(-np.arange(n_sec) / 400.0)
        for k, band in enumerate(D.BANDS):
            rate = (20 + 5 * k) * (1 + 0.5 * veto / 500 + 0.8 * df["act_00"])
            df[f"y_{band}"] = rng.poisson(rate * 0.97)
            df[f"blind_{band}"] = rng.poisson(rate * 0.97 / 17)
            df[f"acd_{band}"] = rng.poisson(veto / 50)
            for w in D.SMOOTH:
                df[f"blind_{band}_s{w}"] = rate / 17
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def test_running_mean_ignores_unweighted_samples():
    x = np.array([1.0, 100.0, 3.0, 5.0])
    w = np.array([True, False, True, True])
    out = D._running_mean(x, w, 3)
    assert out[1] == pytest.approx(2.0)  # the masked 100 does not enter
    assert np.isnan(D._running_mean(x, np.zeros(4, bool), 3)).all()


def test_split_is_by_obsid_and_forward_in_time():
    df = synthetic_table(n_obs=10, n_sec=10)
    split = D.split_obsids(df, "forward")
    assert df.groupby("obsid").apply(lambda g: split[g.index].nunique(), include_groups=False).max() == 1
    assert df.loc[split == "train", "time"].max() < df.loc[split == "valid", "time"].min()
    assert df.loc[split == "valid", "time"].max() < df.loc[split == "test", "time"].min()
    assert (split.value_counts() / 10).to_dict() == {"train": 7, "valid": 1, "test": 2}
    rnd = D.split_obsids(df, "random", seed=1)
    assert sorted(rnd.unique()) == ["test", "train", "valid"]


def test_bands_do_not_overlap_and_cover_26_to_150_keV():
    edges = sorted(D.BANDS.values())
    assert all(a[1] + 1 == b[0] for a, b in zip(edges, edges[1:]))
    e_lo = 15 + edges[0][0] * 370 / 256
    e_hi = 15 + (edges[-1][1] + 1) * 370 / 256
    assert 26 < e_lo < 27 and 150 < e_hi < 151


def test_baseline_recovers_a_known_rate_model():
    pytest.importorskip("lightgbm")
    df = synthetic_table()
    configs = {"orbit": ["orbit"], "+particle": ["orbit", "particle"],
               "+activation": ["orbit", "particle", "activation"]}
    res = B.run(df, "forward", configs=configs, log=lambda s: None)
    sys_ = {c: res["models"][c]["good"]["26-100"]["128"]["sys"] for c in ("mean_rate", *configs)}
    # each added driver of the simulated rate removes scatter
    assert sys_["orbit"] > 0.05 and sys_["+particle"] < sys_["orbit"]
    assert sys_["+activation"] < 0.02 and sys_["+activation"] < sys_["+particle"]
    assert abs(res["models"]["+activation"]["good"]["26-100"]["ratio"] - 1) < 0.01
    assert res["importance"]["+activation"]["30-50"]["activation"] > 0.1


def test_additive_component_of_known_size_is_kept_out_of_the_trees():
    pytest.importorskip("lightgbm")
    rng = np.random.default_rng(1)
    n_obs, n_sec = 30, 1200
    frames = []
    for i in range(n_obs):
        x = 1.0 + 0.5 * np.sin(2 * np.pi * np.arange(n_sec) / 500 + i)
        grown = 1 - np.exp(-(i + 3) / 8.0)                 # a nuclide building up over the observations
        df = pd.DataFrame({"time": np.arange(n_sec) + i * 100_000, "obsid": f"P{i:03d}", "x": x, "live": 0.97, "mask_wide": True})
        df["line"] = 6.0 * grown * 0.97
        df["s"] = rng.poisson(0.97 * 10.0 * x + df["line"])
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    split = D.split_obsids(df, "forward")
    par = dict(min_data_in_leaf=50, num_leaves=15)
    _, with_line = B.fit_band(df, split, None, ["x"], target="s", additive=df["line"].to_numpy(), params=par)
    _, without = B.fit_band(df, split, None, ["x"], target="s", params=par)
    test = (split == "test").to_numpy()
    truth = (0.97 * 10.0 * df["x"] + df["line"]).to_numpy()
    assert with_line[test].sum() == pytest.approx(truth[test].sum(), rel=0.01)
    assert without[test].sum() < 0.975 * truth[test].sum()          # the trees alone stay at the earlier level
    # the trees describe only what follows x
    assert np.corrcoef((with_line - df["line"])[test], df["x"][test])[0, 1] > 0.99
