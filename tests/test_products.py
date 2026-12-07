import json

import numpy as np
import pandas as pd

from neubach.data import dataset as D
from neubach.models import nuisance as N
from neubach.products import background as PB
from neubach.products import exposure as X
from neubach.products import fit as F
from neubach.products import response as R

KEV = D.pi_to_kev(D.SPEC_EDGES)
MID = 0.5 * (KEV[:-1] + KEV[1:])


def toy_response():
    """Diagonal response on the energy grid of the bins: 3000 cm2 everywhere."""
    return KEV, np.eye(D.N_SPEC) * 3000.0


def toy_model(level=0.01, rest=0.004):
    rate = 400.0 * (MID / 30.0) ** -1.0 * np.diff(KEV) / 3.0
    names, A = N.shapes(KEV, rate)
    C = np.zeros((len(names), len(names)))
    C[0, 0] = level ** 2
    return rate, N.ErrorModel(names, A, np.zeros(len(names)), C, np.full(D.N_SPEC, rest), np.zeros(D.N_SPEC))


def test_powerlaw_is_the_integral_over_every_bin():
    e = np.array([10.0, 20.0, 40.0])
    assert np.allclose(R.powerlaw(e, 3.0, 2.0), 3.0 * (1 / e[:-1] - 1 / e[1:]))
    assert np.allclose(R.powerlaw(e, 3.0, 1.0), 3.0 * np.log(2.0))


def test_fit_recovers_a_source_and_its_errors_hold_only_with_the_covariance():
    rng = np.random.default_rng(5)
    rate, model = toy_model()
    energy, resp = toy_response()
    exposure, truth = 5000.0, (30.0, 2.0)          # as bright as the background at low energy
    source = lambda x: exposure * (R.powerlaw(energy, x[0], x[1]) @ resp)  # noqa: E731
    pulls = {"counting": [], "covariance": []}
    for _ in range(120):
        bkg = rate * exposure
        true_bkg = bkg * (1 + 0.01 * rng.standard_normal() + 0.004 * rng.standard_normal(D.N_SPEC))
        obs = rng.poisson(true_bkg + source(truth)).astype(float)
        for name, cov in (("counting", None), ("covariance", model.covariance)):
            f = F.fit_source(obs, bkg, source, (40.0, 1.8), cov)
            pulls[name].append((f.x - truth) / f.error)
    with_cov, without = np.array(pulls["covariance"]), np.array(pulls["counting"])
    assert 0.8 < with_cov[:, 0].std() < 1.25 and 0.8 < with_cov[:, 1].std() < 1.25
    assert without[:, 0].std() > 2.0          # the level of the background read as source


def test_products_are_written_and_read_back(tmp_path):
    rate, model = toy_model()
    exposure = 2000.0
    obs, bkg = np.round(rate * exposure * 1.5), rate * exposure
    checks = {"flags": ["blind detector off its prediction"]}
    PB.write(tmp_path, "P0000000001", obs, bkg, exposure, model, toy_response(), checks)
    p = PB.read(tmp_path / "P0000000001_he_bkg.pha")
    assert np.allclose(p["observed"], obs) and np.allclose(p["background"], bkg, rtol=1e-6)
    assert np.allclose(p["covariance"], model.covariance, rtol=1e-5) and p["exposure"] == exposure
    assert p["flags"] == checks["flags"] and p["response"].shape == (D.N_SPEC, D.N_SPEC)
    assert json.loads((tmp_path / "P0000000001_he_check.json").read_text()) == checks


def _seconds(n, blind_factor=1.0, start=1000.0):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"time": start + np.arange(n), "obsid": "P0000000001", "live": 0.9, "blind_on": True, "all_on": True, "mask_good": True,
                       "mask_wide": True, "ang_dist": 0.01, "elv": 40.0, "cor": 10.0, "t_saa": 2000.0, "tn_saa": 2000.0})
    df.loc[df.index[-600:], "elv"] = -20.0             # the Earth hides the target at the end
    df.loc[df.index[-600:], ["mask_good", "mask_wide"]] = False
    for i in range(D.N_SPEC):
        df[PB.P[i]] = 5.0
        df[PB.S[i]] = rng.poisson(5.0, n)
    for band in ("lo", "hi"):
        df[f"blind_{band}_pred"] = 10.0
        df[f"blind_{band}"] = rng.poisson(10.0 * blind_factor, n)
    return df


REFERENCE = {"train_from": 0.0, "train_until": 5000.0,
             "blind": {b: {"bias": 0.0, "scatter": 0.02} for b in ("lo", "hi")}, "hidden": {b: {"bias": 0.0, "scatter": 0.01} for b in PB.BANDS}}


def test_checks_pass_on_a_good_observation_and_flag_a_blind_detector_off_its_prediction():
    good = _seconds(3000)
    c = PB.check(good, good.mask_good.to_numpy(), REFERENCE)
    assert c["flags"] == [] and c["hidden"]["seconds"] == 600 and abs(c["blind"]["lo"]["sigma"]) < 3
    bad = _seconds(3000, blind_factor=0.85)
    assert "blind detector off its prediction" in PB.check(bad, bad.mask_good.to_numpy(), REFERENCE)["flags"]
    late = _seconds(3000, start=5000.0 + 2 * 365 * 86400)
    assert "outside the period the model was tested for" in PB.check(late, late.mask_good.to_numpy(), REFERENCE)["flags"]


def test_gti_file_selects_the_seconds_inside_its_intervals(tmp_path):
    from astropy.io import fits

    path = tmp_path / "gti.fits"
    t = fits.BinTableHDU.from_columns([fits.Column("START", "D", array=[10.0, 50.0]), fits.Column("STOP", "D", array=[20.0, 55.0])], name="GTI0")
    fits.HDUList([fits.PrimaryHDU(), t]).writeto(path)
    inside = PB.in_gti(np.arange(0.0, 60.0), path)
    assert inside.sum() == 15 and inside[10] and not inside[20] and inside[54] and not inside[5]


def test_lightcurve_sys_takes_the_occulted_values_only_when_asked_and_present():
    plain = {"changes": {"good": {"26-100": [1.13, 0.53]}, "added": {"26-100": [1.30, 0.95]}}}
    tied = {"lightcurve_error": plain}
    assert PB.lightcurve_sys(None, "changes") is None
    assert PB.lightcurve_sys(tied, "changes")["good"]["26-100"] == 0.0113
    assert PB.lightcurve_sys(tied, "changes", occulted=True)["good"]["26-100"] == 0.0113       # a calibration without the block
    tied["lightcurve_error_occulted"] = {"changes": {"good": {"26-100": [0.80, 0.53]}, "added": {"26-100": [1.00, 0.95]}}}
    assert PB.lightcurve_sys(tied, "changes")["good"]["26-100"] == 0.0113
    assert PB.lightcurve_sys(tied, "changes", occulted=True)["added"]["26-100"] == 0.01
    assert PB.lightcurve_sys(tied, "changes", cut=True)["added"]["26-100"] == 1.30 / 100          # no block for the cut
    tied["lightcurve_error_cut"] = {"changes": {"good": {"26-100": [1.13, 0.53]}, "added": {"26-100": [1.20, 0.95]}}}
    assert PB.lightcurve_sys(tied, "changes", cut=True)["added"]["26-100"] == 1.20 / 100
    assert PB.lightcurve_sys(tied, "changes", occulted=True, cut=True)["added"]["26-100"] == 0.01   # the occulted block wins
    assert PB.lightcurve_sys(tied, "changes")["added"]["26-100"] == 1.30 / 100


def test_blind_flagged_names_the_observations_the_check_marks():
    """The list for the calibrations is the flag of ``check``: the same seconds, the same rule."""
    import pandas as pd

    from neubach.products import background as PB

    rng = np.random.default_rng(3)
    n, ref = 2000, {"blind": {"lo": {"bias": 0.0, "scatter": 0.02}, "hi": {"bias": 0.0, "scatter": 0.03}}}
    rows = []
    for obsid, factor, on in (("A", 1.0, True), ("B", 1.15, True), ("C", 1.0, True), ("D", 1.3, False)):
        d = pd.DataFrame({"obsid": obsid, "time": np.arange(n, dtype=float), "blind_on": on,
                          "blind_lo_pred": 30.0, "blind_hi_pred": 20.0})
        d["blind_lo"] = rng.poisson(30.0 * factor, n)
        d["blind_hi"] = rng.poisson(20.0, n)
        rows.append(d)
    rows[2] = rows[2].iloc[:PB.MIN_CHECK_S - 1]                      # too short for a check: never flagged
    pred = pd.concat(rows, ignore_index=True)
    assert PB.blind_flagged(pred, ref) == ["B"]                      # D has the blind detector off: no check
    for obsid, d in pred.groupby("obsid"):
        b = d[d.blind_on]
        flagged = len(b) >= PB.MIN_CHECK_S and any(
            PB._ratio(b[f"blind_{k}"].sum(), b[f"blind_{k}_pred"].sum(), ref["blind"][k])["flag"] for k in ("lo", "hi"))
        assert flagged == (obsid in PB.blind_flagged(pred, ref))


def test_products_take_the_calibrations_of_the_era_an_observation_starts_in(tmp_path):
    """With eras.json every observation is written with the error model of its era, and says which."""
    root = tmp_path / "root"
    (root / "models_live").mkdir(parents=True)
    split = 50000.0
    json.dump({"eras": [{"name": "early", "from": None, "until": split}, {"name": "late", "from": split, "until": None}]},
              open(root / "models_live" / "eras.json", "w"))
    for name, level in (("early", 0.01), ("late", 0.05)):
        models = root / "eras" / name / "models_live"
        models.mkdir(parents=True)
        N.save(toy_model(level)[1], models / "error_model.npz")
        json.dump(REFERENCE, open(models / "reference.json", "w"))
    first, second = _seconds(3000), _seconds(3000, start=split + 1000.0)
    second["obsid"] = "P0000000002"
    pred = pd.concat([second, first], ignore_index=True)
    summary = PB.products(pred, root, tmp_path / "out", None, log=lambda s: None)
    assert sorted(summary.obsid) == ["P0000000001", "P0000000002"]
    sd = {}
    for obsid, era in (("P0000000001", "early"), ("P0000000002", "late")):
        assert json.loads((tmp_path / "out" / f"{obsid}_he_check.json").read_text())["calibration"] == era
        p = PB.read(tmp_path / "out" / f"{obsid}_he_bkg.pha")
        sd[era] = np.sqrt(np.diag(p["covariance"])).mean()
    assert sd["late"] > 3 * sd["early"]
    json.dump({"eras": [{"name": "early", "from": None, "until": split}]}, open(root / "models_live" / "eras.json", "w"))
    try:
        PB.products(pred, root, tmp_path / "out2", None, log=lambda s: None)
        raise AssertionError("an observation outside every era must not pass")
    except ValueError:
        pass


def test_every_bin_has_the_monitor_of_the_band_its_centre_falls_in():
    cols = PB.monitor_columns()
    kev = D.pi_to_kev(D.SPEC_EDGES)
    assert len(cols) == D.N_SPEC and cols[0] == "blind_26-30_s256" and cols[-1] == "blind_100-150_s256"
    line = int(np.searchsorted(kev, 67.3)) - 1                                      # the activation line of 67 keV
    assert cols[line] == "blind_50-80_s256"
    order = [name for _, name in PB.MONITOR_BANDS]
    assert all(order.index(a) <= order.index(b) for a, b in zip(cols, cols[1:]))    # bands in order of energy


def test_predict_multiplies_a_ratio_model_by_its_monitor(tmp_path):
    import lightgbm as lgb

    rng = np.random.default_rng(0)
    n = 400
    feats = ["a", "blind_26-30_s256", "blind_30-50_s256", "blind_50-80_s256", "blind_80-100_s256", "blind_100-150_s256"]
    df = pd.DataFrame(rng.uniform(1.0, 3.0, (n, len(feats))), columns=feats)
    df["time"], df["obsid"], df["live"], df["live_blind"], df["blind_on"] = np.arange(n), "P0", 0.9, 0.9, True
    for i in range(D.N_SPEC):
        df[f"s_{i:02d}"], df[f"sb_{i:02d}"] = rng.poisson(20.0, n), rng.poisson(2.0, n)
    booster = lgb.train({"objective": "poisson", "verbose": -1, "min_data_in_leaf": 20}, lgb.Dataset(df[feats], label=df["s_00"]), 3)
    models = tmp_path / "models_live"
    models.mkdir()
    for name in [f"s_{i:02d}" for i in range(D.N_SPEC)] + ["blind_lo", "blind_hi"]:
        booster.save_model(str(models / f"{name}.txt"))
    meta = {"science": feats, "blind": feats, "bands": {"lo": [0, 1], "hi": [2, 3]}}
    json.dump(meta, open(models / "features.json", "w"))
    plain = PB.predict(df, tmp_path)
    json.dump({**meta, "monitor": PB.monitor_columns(), "monitor_shift": [0.5] * D.N_SPEC}, open(models / "features.json", "w"))
    ratio = PB.predict(df, tmp_path)
    assert np.allclose(ratio["p_00"], plain["p_00"] * df["blind_26-30_s256"] * np.exp(0.5))
    assert np.allclose(ratio["p_38"], plain["p_38"] * df["blind_100-150_s256"] * np.exp(0.5))
    assert np.allclose(ratio["blind_lo_pred"], plain["blind_lo_pred"])               # the blind detector's own model is not a ratio model
    df.loc[3, "blind_30-50_s256"], df.loc[4, "blind_30-50_s256"] = np.nan, 0.0     # no monitor in these seconds
    ratio = PB.predict(df, tmp_path)
    assert np.isnan(ratio.loc[[3, 4], "p_03"]).all() and np.isfinite(ratio["p_03"].drop([3, 4])).all()


def test_products_leave_out_the_seconds_of_a_faulty_box_and_say_what_was_repaired(tmp_path):
    """The flags of the input table (neubach.data.dataset.load_exposure): box_fault is left out, repairs are named."""
    root = tmp_path / "root"
    (root / "models_live").mkdir(parents=True)
    N.save(toy_model()[1], root / "models_live" / "error_model.npz")
    json.dump(REFERENCE, open(root / "models_live" / "reference.json", "w"))
    pred = _seconds(3000)
    PB.products(pred, root, tmp_path / "plain", None, log=lambda s: None)
    pred["box_fault"], pred["csi_filled"], pred["box_doubled"] = False, False, 0
    pred.loc[100:199, "box_fault"] = True
    pred.loc[300:349, "csi_filled"] = True
    pred.loc[500:519, "box_doubled"] = 2
    pred.loc[2900:2909, "box_fault"] = True                      # outside the good time: not counted
    PB.products(pred, root, tmp_path / "flagged", None, log=lambda s: None)
    a = json.loads((tmp_path / "plain" / "P0000000001_he_check.json").read_text())
    b = json.loads((tmp_path / "flagged" / "P0000000001_he_check.json").read_text())
    assert (b["box_fault_seconds"], b["csi_filled_seconds"], b["box_doubled_seconds"]) == (100, 50, 20)
    assert "box_fault_seconds" not in a and len(b["flags"]) == len(a["flags"]) + 3
    assert any("left out" in f and "100 s" in f for f in b["flags"]) and any("counted once" in f for f in b["flags"])
    ea, eb = (PB.read(tmp_path / d / "P0000000001_he_bkg.pha")["exposure"] for d in ("plain", "flagged"))
    assert abs((ea - eb) - 100 * 0.9) < 1e-6                     # only the faulty seconds are gone


def test_products_leave_out_the_seconds_of_the_short_pulse_state(tmp_path):
    """The state of many short pulses (neubach.products.exposure.short_pulse_state): left out of the spectrum, of the usable time, and named."""
    root = tmp_path / "root"
    (root / "models_live").mkdir(parents=True)
    N.save(toy_model()[1], root / "models_live" / "error_model.npz")
    json.dump(REFERENCE, open(root / "models_live" / "reference.json", "w"))
    pred = _seconds(3000)
    PB.products(pred, root, tmp_path / "plain", None, log=lambda s: None)
    pred["short_state"] = False
    pred.loc[100:299, "short_state"] = True
    PB.products(pred, root, tmp_path / "flagged", None, log=lambda s: None)
    b = json.loads((tmp_path / "flagged" / "P0000000001_he_check.json").read_text())
    assert b["short_state_seconds"] == 200 and any("short pulses" in f and "200 s" in f for f in b["flags"])
    ea, eb = (PB.read(tmp_path / d / "P0000000001_he_bkg.pha")["exposure"] for d in ("plain", "flagged"))
    assert abs((ea - eb) - 200 * 0.9) < 1e-6
