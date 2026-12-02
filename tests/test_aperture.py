import json

import numpy as np

from neubach.data import dataset as D
from neubach.models import nuisance as N
from neubach.products import aperture as A
from neubach.products import background as PB
from test_exposure import CURVES, frame
from test_products import toy_model

CAL = {"c0": 1.4, "cb": 0.015, "source": 0.011, "z_max": 4.5, "window": A.WINDOW, "pad": A.PAD, "bins": list(A.BINS)}


def seconds(n=6000, background=300.0, source=0.0, burst=None, seed=0):
    """Counts of 26-100 keV per second: all 17 detectors and the two wide ones. The background splits as the
    calibration says, the source evenly but for its share, a burst of electrons five to one per detector."""
    rng = np.random.default_rng(seed)
    time, live = np.arange(n, dtype=float), np.full(n, 0.95)
    predicted = np.full(n, background)
    d = CAL["c0"] * live + CAL["cb"] * predicted + CAL["source"] * source
    wide_mean = (d + A.RATIO * (predicted + source)) / (1 + A.RATIO)        # from D = wide - RATIO (total - wide)
    extra = np.zeros(n)
    if burst is not None:
        extra[burst] = 0.10 * background
    wide = rng.poisson(wide_mean + extra * 10 / 25)                           # two wide detectors at five times a narrow one: 10 of 25 parts
    total = wide + rng.poisson(predicted + source - wide_mean + extra * 15 / 25)
    return time, live, predicted, wide.astype(float), total.astype(float)


def test_calibration_is_recovered_from_blank_sky():
    time, live, predicted, wide, total = seconds(n=200000)
    predicted = predicted * (1 + 0.3 * np.sin(time / 900.0))
    time, live, _, wide, total = seconds(n=200000, background=predicted)
    c0, cb = A.fit(wide, total, predicted, live)
    assert abs(c0 - CAL["c0"]) < 0.25 and abs(cb - CAL["cb"]) < 0.002


def test_quiet_seconds_are_not_flagged_with_or_without_a_source():
    for source in (0.0, 500.0):
        time, live, predicted, wide, total = seconds(source=source, seed=3)
        excess, z = A.monitor(time, wide, total, predicted, live, CAL)
        assert abs(z.mean()) < 0.5 and z.std() < 1.3 and not A.flagged(time, z, CAL["z_max"]).any()


def test_electrons_down_the_collimators_are_flagged_with_a_margin():
    burst = slice(3000, 3400)
    time, live, predicted, wide, total = seconds(source=500.0, burst=burst, seed=4)
    excess, z = A.monitor(time, wide, total, predicted, live, CAL)
    flag = A.flagged(time, z, CAL["z_max"])
    assert z[3200] > 8 and flag[3000:3400].all() and flag[2990] and not flag[:2800].any() and not flag[3600:].any()
    assert np.isclose(excess[3200], 0.10 * 300.0 * (10 / 25 - A.RATIO * 15 / 25), rtol=0.25)


def test_share_of_the_source_is_measured_on_a_bright_one_and_kept_for_a_weak_one():
    time, live, predicted, wide, total = seconds(n=60000, source=500.0, seed=5)
    assert abs(A.source_share(wide, total, predicted, live, CAL) - CAL["source"]) < 0.002
    time, live, predicted, wide, total = seconds(n=2000, source=1.0, seed=6)
    assert A.source_share(wide, total, predicted, live, CAL) == CAL["source"]


def test_products_leave_the_flagged_stretch_out_of_the_usable_time(tmp_path):
    rng = np.random.default_rng(8)
    rate, model = toy_model()
    d = frame()
    n = len(d)
    bkg = rate[None, :] * d.live.to_numpy()[:, None]
    lo = slice(*A.BINS)
    burst = np.zeros(n, bool)
    burst[1300:1700] = True                                                # in the time added to the good time
    extra = np.where(burst[:, None] & (np.arange(D.N_SPEC) < A.BINS[1])[None, :], 0.08 * bkg, 0.0)
    counts = rng.poisson(bkg + extra)
    for i in range(D.N_SPEC):
        d[PB.S[i]], d[PB.P[i]] = counts[:, i], bkg[:, i]
    quiet = CAL["c0"] * d.live.to_numpy() + CAL["cb"] * bkg[:, lo].sum(1)
    d["wide_lo"] = rng.poisson((quiet + A.RATIO * bkg[:, lo].sum(1)) / (1 + A.RATIO) + extra[:, lo].sum(1) * 10 / 25)
    models = tmp_path / "root" / "models_live"
    models.mkdir(parents=True)
    N.save(model, models / "error_model.npz")
    json.dump({"train_from": -1.0, "train_until": 1e9, "blind": {}, "hidden": {}}, open(models / "reference.json", "w"))
    json.dump(CURVES, open(models / "exposure_loss.json", "w"))
    without = PB.products(d, tmp_path / "root", tmp_path / "a", None, log=lambda s: None, time="usable")
    json.dump(CAL, open(models / "aperture.json", "w"))
    flagged = PB.products(d, tmp_path / "root", tmp_path / "b", None, log=lambda s: None, time="usable")
    check = json.loads((tmp_path / "b" / "P0000000001_he_check.json").read_text())
    left_out = check["aperture"]["seconds_left_out"]
    assert 400 <= left_out <= 400 + 4 * A.PAD and check["aperture"]["largest_excess_sigma"] > 8
    assert np.isclose(without.exposure.iloc[0] - flagged.exposure.iloc[0], left_out * 0.97)
    excess = lambda directory: (lambda p: p["observed"][lo].sum() / p["background"][lo].sum() - 1)(PB.read(tmp_path / directory / "P0000000001_he_bkg.pha"))  # noqa: E731
    assert excess("a") > 0.012 and abs(excess("b")) < 0.004
    good = PB.products(d, tmp_path / "root", tmp_path / "c", None, log=lambda s: None, time="good")
    assert "aperture" not in json.loads((tmp_path / "c" / "P0000000001_he_check.json").read_text()) and good.exposure.iloc[0] < flagged.exposure.iloc[0]
