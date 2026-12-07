import json

import numpy as np
import pandas as pd

from neubach.data import dataset as D
from neubach.models import nuisance as N
from neubach.products import background as PB
from neubach.products import exposure as X
from neubach.products import fit as F
from neubach.products import response as R
from test_products import toy_model, toy_response

CURVES = {"bins": {"low": [0, 3], "mid": [3, 21], "high": [21, D.N_SPEC]}, "group": {"low": "low", "mid": "mid", "high": "mid"},
          "k": {"low": [7.0, 5.0], "mid": [3.0, 9.0]}}


def test_no_loss_relative_to_the_reference_rate_and_more_at_low_energy():
    live = np.full(1000, 0.97)
    at_ref = X.effective_exposure(live, np.full(1000, X.V_REF), CURVES)
    assert np.allclose(at_ref, live.sum())
    high = X.effective_exposure(live, np.full(1000, 2000.0), CURVES)
    assert np.all(high < live.sum())
    assert high[0] < high[5] and np.isclose(high[5], high[30])           # the lowest bins lose more; weak bands borrow a curve
    k = CURVES["k"]["mid"]
    assert np.isclose(high[5] / live.sum(), (1 - X.loss(2000.0, k)) / (1 - X.loss(X.V_REF, k)))


def frame(n=4000):
    """Half official good time, then low rigidity, then just out of the SAA, then a shield rate out of range."""
    q = n // 4
    cor = np.r_[np.full(q, 12.0), np.full(q, 5.0), np.full(q, 5.0), np.full(q, 2.0)]
    t_saa = np.r_[np.full(2 * q, 5000.0), np.full(q, 100.0), np.full(q, 5000.0)]
    veto = np.r_[np.full(q, 380.0), np.full(q, 900.0), np.full(q, 900.0), np.full(q, 2800.0)]
    veto = veto + 0.01 * (np.arange(n) % 3)             # the counters never repeat for long (exposure.frozen)
    good = np.r_[np.ones(q, bool), np.zeros(3 * q, bool)]
    return pd.DataFrame({"time": np.arange(n, dtype=float), "obsid": "P0000000001", "live": 0.97, "mask_good": good, "mask_wide": True,
                         "all_on": True, "blind_on": False, "ang_dist": 0.01, "elv": 50.0, "cor": cor, "t_saa": t_saa, "tn_saa": 5000.0, "veto": veto})


def test_usable_time_adds_quiet_seconds_and_leaves_out_the_saa_and_the_lowest_rigidity():
    d = frame()
    u = X.usable(d)
    q = len(d) // 4
    assert u[:2 * q].all() and not u[2 * q:].any()


def test_products_of_the_usable_time_scale_the_response_and_recover_the_flux(tmp_path):
    rng = np.random.default_rng(3)
    rate, model = toy_model()
    energy, resp = toy_response()
    d = frame()
    truth = (30.0, 2.0)
    src_rate = R.powerlaw(energy, *truth) @ resp
    lost = np.ones((len(d), D.N_SPEC))
    for band, (a, b) in CURVES["bins"].items():
        k = CURVES["k"][CURVES["group"][band]]
        lost[:, a:b] = ((1 - X.loss(d.veto, k)) / (1 - X.loss(X.V_REF, k)))[:, None]
    bkg = rate[None, :] * d.live.to_numpy()[:, None] * (1 + 0.3 * (d.cor < 8).to_numpy()[:, None])
    counts = rng.poisson(bkg + src_rate[None, :] * d.live.to_numpy()[:, None] * lost)
    for i in range(D.N_SPEC):
        d[PB.S[i]], d[PB.P[i]] = counts[:, i], bkg[:, i]
    models = tmp_path / "root" / "models_live"
    models.mkdir(parents=True)
    N.save(model, models / "error_model.npz")
    json.dump({"train_from": -1.0, "train_until": 1e9, "blind": {}, "hidden": {}}, open(models / "reference.json", "w"))
    json.dump(CURVES, open(models / "exposure_loss.json", "w"))
    out = {}
    for time in ("good", "usable"):
        summary = PB.products(d, tmp_path / "root", tmp_path / time, (energy, resp), log=lambda s: None, time=time)
        p = PB.read(tmp_path / time / "P0000000001_he_bkg.pha")
        source = lambda x: p["exposure"] * (R.powerlaw(p["energy"], x[0], x[1]) @ p["response"])  # noqa: E731
        f = F.fit_source(p["observed"], p["background"], source, (40.0, 1.8), p["covariance"])
        out[time] = (summary.exposure.iloc[0], f)
    assert np.isclose(out["usable"][0], 2 * out["good"][0])               # twice the time
    for time in out:
        f = out[time][1]
        assert np.all(np.abs(f.x - truth) < 4 * f.error)
    p = PB.read(tmp_path / "usable" / "P0000000001_he_bkg.pha")
    assert p["effective"][0] < p["effective"][10] < p["exposure"]         # the response carries the loss, most at low energy


def test_a_repeated_shield_rate_of_the_telemetry_is_left_out():
    d = frame()
    q = len(d) // 4
    d.loc[q + 100:q + 399, "veto"] = 456.28                    # the telemetry repeats one value for 300 s
    f = X.frozen(d.time.to_numpy(), d.veto.to_numpy())
    assert f[q + 100:q + 400].all() and f[q + 400:q + 400 + X.FROZEN_AFTER].all()
    assert not f[:q + 100].any() and not f[q + 401 + X.FROZEN_AFTER:].any()
    u = X.usable(d)
    assert not u[q + 100:q + 400].any() and u[q:q + 100].all() and u[q + 440:2 * q].all()
    shuffled = d.sample(frac=1.0, random_state=1)
    assert (X.frozen(shuffled.time.to_numpy(), shuffled.veto.to_numpy()) == f[shuffled.index]).all()
    zero = np.zeros(50)                                        # high voltage off: not a fault of the telemetry
    assert not X.frozen(np.arange(50.0), zero).any()


def test_the_short_pulse_state_is_read_through_the_counting_noise():
    rng = np.random.default_rng(5)
    time = np.arange(6000.0)
    rate = rng.poisson(1.0, 6000).astype(float)
    rate[2000:4000] = rng.poisson(40.0, 2000)               # the state: forty times the normal rate
    rate[5000:5010] = 60.0                                   # ten seconds of a burst are not the state
    s = X.short_pulse_state(time, rate)
    assert s[2200:3800].all() and not s[:1800].any() and not s[4200:].any()
    assert abs(int(s.sum()) - 2000) <= 4                     # the edges are found to a few seconds
    k = rng.permutation(6000)
    assert (X.short_pulse_state(time[k], rate[k]) == s[k]).all()
    assert not X.short_pulse_state(time[:50], rate[:50]).any()


def test_usable_time_leaves_out_the_short_pulse_state():
    d = frame()
    u = X.usable(d)
    d["short_state"] = False
    d.loc[np.flatnonzero(u)[:200], "short_state"] = True
    v = X.usable(d)
    assert int(u.sum() - v.sum()) == 200 and not v[d.short_state.to_numpy()].any()
