"""The scorecard's bookkeeping and the gate's verdicts, on made-up scorecards."""

import json

import numpy as np
import pandas as pd
import pytest

from neubach.eval import gate as G
from neubach.eval import scorecard as SC
from neubach.products import response as R

RULES = {"share_worse": 0.99, "share_better": 0.975, "z_worse": 2.5, "z_better": 2.0, "slack": {"%": 0.03, "": 0.02, "default": 0.02}, "slack_relative": 0.02,
         "guards": ["blank.*", "tests.failed"], "absolute": {"blank.product.sigma": [None, 0.7]}}


def card_of(shift: float = 0.0, scale: float = 1.0, n: int = 60, tests_failed: int = 0, seed: int = 1) -> SC.Card:
    """Residuals of n observations with an error beyond counting noise of ``scale`` per cent and a mean of ``shift``."""
    rng = np.random.default_rng(seed)
    x = shift + scale * rng.normal(size=n)
    obs = [f"P{k:03d}" for k in range(n)]
    c = SC.Card()
    c.add("blank.product.sigma", lambda i: x[i].std(), obs, unit="%", better="lower", criterion="level", label="scatter")
    c.add("blank.product.bias", lambda i: x[i].mean(), obs, unit="%", better="target", target=0.0, criterion="level", label="bias")
    c.add("blank.product.time_ratio", lambda i: 2.0 + 0 * len(i), obs, unit="x", better="higher", criterion="time", label="time")
    c.add("blank.product.flagged", lambda i: 10.0, obs, unit="%", better="info", criterion="errors", label="flagged")
    c.plain("tests.failed", tests_failed, unit="", better="target", target=0.0, criterion="code", label="tests")
    return c


def write(tmp_path, name: str, card: SC.Card, created: str = "2026-11-27T12:00:00", quick: int = 1):
    run = tmp_path / name
    run.mkdir()
    (run / "scorecard.json").write_text(json.dumps({"schema": SC.SCHEMA, "name": name, "created": created, "quick": quick, "metrics": card.metrics,
                                                    "suites": {"blank": {"kind": "blank", "sealed": False}, "tests": {}}}))
    np.savez(run / "boot.npz", **card.boot)
    return run


def test_the_bootstrap_draws_the_same_observations_for_every_card():
    a, b = card_of(seed=1), card_of(seed=1)
    assert np.array_equal(a.boot["blank.product.sigma"], b.boot["blank.product.sigma"])
    assert a.metrics["blank.product.sigma"]["observations"] == b.metrics["blank.product.sigma"]["observations"]
    assert 0.05 < a.metrics["blank.product.sigma"]["se"] < 0.2            # about scale / sqrt(2 n)


def test_badness_follows_the_kind_of_metric():
    assert G.badness(2.0, {"better": "lower"}) == 2.0
    assert G.badness(2.0, {"better": "higher"}) == -2.0
    assert G.badness(0.8, {"better": "target", "target": 1.0}) == pytest.approx(0.2)
    assert G.badness(5.0, {"better": "info"}) is None


def test_the_same_scorecard_twice_is_no_change(tmp_path):
    base, cand = write(tmp_path, "base", card_of()), write(tmp_path, "cand", card_of())
    v = G.judge(cand, base, RULES, check_files=False)
    assert v["worse"] == [] and v["better"] == []
    assert v["verdict"] == "reject" and "no experiment card" in v["reasons"][0]      # nothing is accepted without a card


def test_a_small_change_of_every_observation_counts_when_paired(tmp_path):
    # 15% more scatter in the same observations: far below the noise of either scorecard alone, clear pair by pair
    base, cand = write(tmp_path, "base", card_of(scale=1.0)), write(tmp_path, "cand", card_of(scale=1.15))
    v = G.judge(cand, base, RULES, check_files=False)
    r = v["metrics"]["blank.product.sigma"]
    assert r["paired"] and r["z"] > 5 and "blank.product.sigma" in v["worse"]
    alone = np.hypot(card_of(scale=1.0).metrics["blank.product.sigma"]["se"], card_of(scale=1.15).metrics["blank.product.sigma"]["se"])
    assert r["worse_by"] / alone < 2.5


def test_a_change_inside_the_slack_does_not_count(tmp_path):
    base, cand = write(tmp_path, "base", card_of(scale=1.0)), write(tmp_path, "cand", card_of(scale=1.01))
    v = G.judge(cand, base, RULES, check_files=False)
    assert v["worse"] == []


def register(tmp_path, monkeypatch, card: dict, when: str | None = None):
    monkeypatch.setattr(G, "REGISTER", tmp_path / "register.jsonl")
    f = tmp_path / f"card_{card['id']}.json"
    f.write_text(json.dumps(card))
    rec = G.register(f)
    if when:                                                            # put the registration at a chosen time
        rec["when"] = when
        (tmp_path / "register.jsonl").write_text(json.dumps(rec) + "\n")
    return f


CARD = {"id": "0001", "title": "less scatter", "hypothesis": "h", "mechanism": "m", "targets": [{"metric": "blank.product.sigma", "by": 0.1}],
        "controls": [{"metric": "blank.product.time_ratio", "within": 0.01}]}


def test_accept_needs_the_target_met_and_the_card_registered_before(tmp_path, monkeypatch):
    base, cand = write(tmp_path, "base", card_of(scale=1.0)), write(tmp_path, "cand", card_of(scale=0.7))
    f = register(tmp_path, monkeypatch, CARD, when="2026-11-27T09:00:00")
    v = G.judge(cand, base, RULES, f, check_files=False)
    assert v["verdict"] == "accept" and v["targets"][0]["met"] and v["controls"][0]["ok"]
    assert v["absolute"][0]["ok"]
    late = register(tmp_path, monkeypatch, CARD, when="2026-11-27T13:00:00")       # after the candidate was computed
    assert G.judge(cand, base, RULES, late, check_files=False)["verdict"] == "reject"


def test_reject_when_the_target_is_missed_or_the_card_was_edited(tmp_path, monkeypatch):
    base, cand = write(tmp_path, "base", card_of(scale=1.0)), write(tmp_path, "cand", card_of(scale=0.97))
    f = register(tmp_path, monkeypatch, CARD, when="2026-11-27T09:00:00")
    v = G.judge(cand, base, RULES, f, check_files=False)
    assert v["verdict"] == "reject" and not v["targets"][0]["met"]
    good = write(tmp_path, "good", card_of(scale=0.7))
    f.write_text(json.dumps(CARD | {"targets": [{"metric": "blank.product.sigma", "by": 0.01}]}))   # the bar lowered afterwards
    v = G.judge(good, base, RULES, f, check_files=False)
    assert v["verdict"] == "reject" and any("not registered" in r for r in v["reasons"])


def test_reject_on_failing_tests_a_worse_guard_or_a_moved_control(tmp_path, monkeypatch):
    base = write(tmp_path, "base", card_of(scale=1.0))
    f = register(tmp_path, monkeypatch, CARD, when="2026-11-27T09:00:00")
    broken = write(tmp_path, "broken", card_of(scale=0.7, tests_failed=2))
    assert any("unit tests fail" in r for r in G.judge(broken, base, RULES, f, check_files=False)["reasons"])
    shifted = write(tmp_path, "shifted", card_of(scale=0.7, shift=0.5))       # the target is met, the bias (guarded) is worse
    v = G.judge(shifted, base, RULES, f, check_files=False)
    assert v["verdict"] == "reject" and "blank.product.bias" in v["worse"]
    c = card_of(scale=0.7)
    c.metrics["blank.product.time_ratio"]["value"] = 2.2                      # better, but declared as a control: it must not move
    v = G.judge(write(tmp_path, "moved", c), base, RULES, f, check_files=False)
    assert v["verdict"] == "reject" and not v["controls"][0]["ok"]


def test_cannot_judge_other_observations_or_a_quick_scorecard(tmp_path):
    base = write(tmp_path, "base", card_of(n=60))
    fewer = write(tmp_path, "fewer", card_of(n=50))                           # the candidate dropped observations
    v = G.judge(fewer, base, RULES, check_files=False)
    assert v["verdict"] == "cannot judge" and "other observations" in v["errors"][0]
    quick = write(tmp_path, "quick", card_of(), quick=4)
    assert G.judge(quick, base, RULES, check_files=False)["verdict"] == "cannot judge"


def test_register_refuses_a_card_without_what_is_expected(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "REGISTER", tmp_path / "register.jsonl")
    f = tmp_path / "card.json"
    f.write_text(json.dumps({"id": "0002", "title": "t", "hypothesis": "h", "mechanism": "", "targets": []}))
    with pytest.raises(SystemExit):
        G.register(f)


def test_chi2_of_counts_and_file_hash(tmp_path):
    b = np.full(SC.NB, 1e4)
    assert SC.chi2_counts(b + 100.0, b, np.zeros((SC.NB, SC.NB))) == pytest.approx(SC.NB)        # 1 sigma in every bin
    assert SC.chi2_counts(b * 1.01, b, np.full((SC.NB, SC.NB), 1e-4)) < 1.01                     # a common 1% shift with a 1% common error
    f = tmp_path / "x.bin"
    f.write_bytes(b"abc")
    h = SC.file_hash(f)
    f.write_bytes(b"abd")
    assert SC.file_hash(f)["sha256"] != h["sha256"] and h["bytes"] == 3


def test_blank_metrics_recover_a_known_error_of_level_and_true_errors():
    rng = np.random.default_rng(3)
    n, level = 80, 0.01                                                      # 1% error of the level per observation
    b = np.tile(np.linspace(4e5, 5e4, SC.NB), (n, 1))
    o = rng.poisson(b * (1 + level * rng.normal(size=(n, 1)))).astype(float)
    cov = np.full((SC.NB, SC.NB), level ** 2)                                # the covariance that is true for it
    lc = []
    for _ in range(n):
        bkg = np.full(40, 2.5e4)
        counts = rng.poisson(bkg * (1 + 0.005 * rng.normal(size=40))).astype(float)
        lc.append({"COUNTS": counts, "BKG": bkg, "BKG_SYS": 0.005 * bkg, "GOOD": np.r_[np.ones(20), np.zeros(20)], "AFTER": np.zeros(40)})
    r = {"o": o, "b": b, "chi2": np.array([SC.chi2_counts(oi, bi, cov) for oi, bi in zip(o, b)]), "exposure": np.full(n, 6000.0), "good": np.full(n, 3000.0),
         "flags": np.zeros(n), "applied": np.ones(n), "outside": np.zeros(n), "lc": lc}
    card = SC.Card()
    SC.blank_metrics(card, "blank.product", [f"P{k}" for k in range(n)], r, usable=True)
    m = {k.split(".", 2)[2]: v["value"] for k, v in card.metrics.items()}
    assert m["sigma_26-100"] == pytest.approx(1.0, abs=0.25) and abs(m["bias_26-100"]) < 0.4
    assert m["shape_line"] < 0.1 and m["shape_tilt"] < 0.1                   # a pure level error has no shape
    assert m["chi2_dof"] == pytest.approx(1.0, abs=0.1)
    assert m["lc_z_good"] == pytest.approx(1.0, abs=0.1) and m["lc_z_added"] == pytest.approx(1.0, abs=0.1)
    assert m["lc_sigma_good"] == pytest.approx(0.5, abs=0.1) and m["time_ratio"] == pytest.approx(2.0)
    assert "blank.product.lc_z_after" not in card.metrics                    # no bins of that kind


def test_thin_keeps_every_kth_observation_in_time():
    import pandas as pd

    p = pd.DataFrame({"obsid": np.repeat(["c", "a", "b", "d"], 3), "time": np.r_[20:23, 0:3, 10:13, 30:33]})
    assert sorted(SC.thin(p, 2).obsid.unique()) == ["a", "c"] and len(SC.thin(p, None)) == 12


def test_a_change_carried_by_two_observations_of_nine_is_caught(tmp_path):
    # chi2 of nine observations; two of them get much worse, the others stay exactly as they are
    obs = [f"C{k}" for k in range(9)]
    chi = np.array([40.0, 35, 50, 45, 38, 60, 55, 180, 340])
    worse = chi + np.r_[np.zeros(7), 200.0, 900.0]
    cards = []
    for x in (chi, worse):
        c = SC.Card()
        c.add("blank.product.chi2_dof", lambda i, x=x: x[i].sum() / (37 * len(i)), obs, unit="", better="target", target=1.0, criterion="sources", label="chi2")
        c.plain("tests.failed", 0, unit="", better="target", target=0.0, criterion="code", label="tests")
        cards.append(c)
    base, cand = write(tmp_path, "base", cards[0]), write(tmp_path, "cand", cards[1])
    v = G.judge(cand, base, RULES, check_files=False)
    r = v["metrics"]["blank.product.chi2_dof"]
    assert r["z"] < 2.5                                    # the scatter of the resamples is as large as the change
    assert r["share_worse"] == 1.0 and "blank.product.chi2_dof" in v["worse"]
    back = G.judge(base, cand, RULES, check_files=False)   # and the other way round it is better, not worse
    assert back["worse"] == [] and "blank.product.chi2_dof" in back["better"]


def test_a_suite_with_starts_takes_the_observations_by_fixed_times():
    import pandas as pd

    pred = pd.DataFrame({"obsid": ["a"] * 3 + ["b"] * 3 + ["c"] * 2, "time": [10, 11, 12, 100, 101, 102, 200, 201]})
    assert list(SC.by_start(pred, [10, None]).obsid.unique()) == ["b", "c"]          # after 10: an observation starting at 10 is out
    assert list(SC.by_start(pred, [None, 100]).obsid.unique()) == ["a", "b"]         # until 100: one starting at 100 is in
    assert list(SC.by_start(pred, [10, 100]).obsid.unique()) == ["b"] and len(SC.by_start(pred, [None, None])) == 8


def test_a_stated_error_may_grow_only_while_the_pull_of_the_baseline_is_too_high(tmp_path):
    def with_error(error: float, pull: float) -> SC.Card:
        c = card_of()
        obs = [f"P{k:03d}" for k in range(60)]
        e = error * (1 + 0.01 * np.random.default_rng(3).normal(size=60))
        c.add("blank.product.inject_10.error", lambda i: e[i].mean(), obs, unit="mCrab", better="lower", criterion="errors", label="stated error")
        c.plain("blank.product.inject_10.pull", pull, unit="", better="target", target=1.0, criterion="errors", label="pull")
        return c

    rules = dict(RULES, slack=dict(RULES["slack"], mCrab=0.03))
    low, true = write(tmp_path, "low", with_error(1.5, 1.35)), write(tmp_path, "true", with_error(1.5, 1.05))
    grown = write(tmp_path, "grown", with_error(1.7, 1.1))
    assert "blank.product.inject_10.error" in G.judge(grown, low, rules, check_files=False)["worse"]            # without the rule
    rules["error_guarded_while_pull"] = [0.85, 1.15]
    assert "blank.product.inject_10.error" not in G.judge(grown, low, rules, check_files=False)["worse"]        # the error was too small: it may grow
    assert "blank.product.inject_10.error" in G.judge(grown, true, rules, check_files=False)["worse"]           # the error was true: growing is worse


def test_observations_left_out_keep_the_order_of_the_others(monkeypatch, tmp_path):
    # the products give their rows in the order of the names within a group of CHUNK observations, and the names do not
    # follow the times: an observation taken out before the grouping would move others between groups
    names = [f"P{(7 * k) % 40:03d}" for k in range(40)]
    pred = pd.DataFrame({"obsid": np.repeat(names, 3), "time": np.arange(120.0)})
    gone = [names[5], names[20]]

    def products(d, *a, **k):
        return pd.DataFrame({"obsid": sorted(o for o in d.obsid.unique() if o not in gone)})   # as if they gave no spectrum

    monkeypatch.setattr(SC.PB, "products", products)
    candidate = list(SC.run_products(pred, tmp_path, tmp_path, None, ("usable", True, True, True)).obsid)
    reference = list(SC.run_products(pred, tmp_path, tmp_path, None, ("usable", True, True, True), without=gone).obsid)
    before = list(SC.run_products(pred[~pred.obsid.isin(gone)], tmp_path, tmp_path, None, ("usable", True, True, True)).obsid)
    assert reference == candidate and before != candidate and len(candidate) == 38


def _source_products(shift: float = 0.0, error: float = 0.02, n: int = 12, seed: int = 3) -> list[dict]:
    """Spectra of a power-law source on a background that is wrong by a tilt (a different one per observation), with a
    predicted background moved by ``shift`` and a stated error of ``error``."""
    rng = np.random.default_rng(seed)
    edges = np.geomspace(25.0, 260.0, 21)
    response = 100.0 * np.eye(20)
    tilt = np.linspace(-1, 1, 20)
    out = []
    for _ in range(n):
        truth = 5e4 * np.ones(20) * (1 + 0.02 * rng.normal() * tilt)
        source = 1000.0 * (R.powerlaw(edges, 8.76, 2.11) @ response)
        out.append({"observed": truth + source, "background": 5e4 * np.ones(20) * (1 + shift), "covariance": error ** 2 * (np.eye(20) + np.outer(tilt, tilt)),
                    "exposure": 1000.0, "energy": edges, "response": response})
    return out


def test_a_source_chi2_is_read_at_the_covariance_of_the_baseline():
    base = _source_products()
    chi, dof = G.fits_per_observation(base, [p["covariance"] for p in base])
    metric = {"better": "target", "target": 1.0}
    row = {"candidate": None, "baseline": float(chi.sum() / dof.sum())}
    # smaller stated errors and the same background: the candidate's own chi2 is larger, the background part does not move
    smaller = _source_products(error=0.01)
    own = G.fits_per_observation(smaller, [p["covariance"] for p in smaller])
    r = G.background_part(row | {"candidate": float(own[0].sum() / own[1].sum())}, metric, smaller, base)
    assert r["candidate"] > 2 * r["baseline"] and r["background_part"] == pytest.approx(r["baseline"], rel=1e-9) and r["worse_by"] == pytest.approx(0, abs=1e-9)
    assert r["error_part"] == pytest.approx(r["candidate"] - r["baseline"]) and r["share_worse"] is None
    # a background that is off by a slope no power law takes up, with the same stated errors: all of the change is the background's
    off = _source_products()
    for p in off:
        p["background"] = p["background"] * (1 + 0.03 * np.linspace(-1, 1, 20) ** 2)
    own = G.fits_per_observation(off, [p["covariance"] for p in off])
    r = G.background_part(row | {"candidate": float(own[0].sum() / own[1].sum())}, metric, off, base)
    assert r["background_part"] == pytest.approx(r["candidate"]) and r["error_part"] == pytest.approx(0, abs=1e-9)
    assert r["worse_by"] == pytest.approx(abs(r["candidate"] - 1) - abs(r["baseline"] - 1)) and r["share_worse"] is not None
    # other observations than the baseline's: not read this way, the row stays as it was
    r = G.background_part(row | {"candidate": 1.0, "worse_by": 0.5}, metric, base[:-1], base)
    assert r["background_part"] is None and r["worse_by"] == 0.5 and "other observations" in r["note"]


def test_the_scatter_between_campaigns_ignores_a_trend_and_sees_noise_per_campaign():
    rng = np.random.default_rng(3)
    start = np.repeat(np.arange(40) * 30 * 86400.0, 3) + np.tile([0.0, 3600.0, 7200.0], 40)       # 40 campaigns of 3 observations
    k = SC.batches(start)
    assert k.max() == 39 and (np.bincount(k) == 3).all()
    b = np.full(len(start), 1e6)
    trend = 1 + 0.03 * start / start.max()                                                          # 3% over the period
    quiet = SC.batch_scatter(k, rng.poisson(b * trend).astype(float), b)
    noisy = SC.batch_scatter(k, rng.poisson(b * trend * (1 + 0.01 * rng.normal(size=40))[k]).astype(float), b)
    assert quiet < 0.002 and 0.007 < noisy < 0.013
    assert np.isnan(SC.batch_scatter(k[:6], b[:6], b[:6]))                                         # two campaigns: no reading


def test_register_checks_the_rules_written_after_0051(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "REGISTER", tmp_path / "register.jsonl")
    old = dict(CARD, id="0052")
    assert G.card_faults(dict(CARD, id="0053")) and "0052" == old["id"]                 # the lists are missing
    full = dict(CARD, id="0053", controls=[{"metric": "blank.product.sigma_26-100", "within": 0.03}], mentor_conditions=[{"condition": "blind", "status": "met"}],
                runs_before_registration=[{"what": "reference scorecard", "when": "2026-12-10T12:00:00"}],
                readings=[{"name": "occulted line", "threshold": 0.8, "error": 0.4}])
    assert G.card_faults(full) == []
    assert any("twice" in f for f in G.card_faults(dict(full, readings=[{"name": "occulted line", "threshold": 0.5, "error": 0.4}])))
    assert any("back to the mentor" in f for f in G.card_faults(dict(full, mentor_conditions=[{"condition": "blind", "status": "deviated"}])))
    assert any("control" in f for f in G.card_faults(dict(full, controls=[])))
    emulated = dict(full, runs_before_registration=[{"what": "emulation", "when": "2026-12-10T12:00:00", "emulation": True}])
    assert any("thresholds_commit" in f for f in G.card_faults(emulated))
    when = G.clock.mktime(G.clock.strptime("2026-12-10T12:00:00", "%Y-%m-%dT%H:%M:%S"))
    assert G.card_faults(dict(emulated, thresholds_commit="abc"), commit_time=lambda c: when - 60) == []
    assert any("after the first emulation" in f for f in G.card_faults(dict(emulated, thresholds_commit="abc"), commit_time=lambda c: when + 60))
    f = tmp_path / "card.json"
    f.write_text(json.dumps(dict(CARD, id="0053")))
    with pytest.raises(SystemExit):
        G.register(f)                                                                  # a card from 0053 on is refused with its faults
    f.write_text(json.dumps(old))
    assert G.register(f)["id"] == "0052"                                               # older cards register as before


def test_runs_before_a_registration_are_dated_by_their_files(tmp_path, monkeypatch):
    import os

    monkeypatch.setattr(G, "REGISTER", tmp_path / "register.jsonl")
    left = tmp_path / "scorecard.json"
    left.write_text("{}")
    then = G.clock.time() - 3600
    os.utime(left, (then, then))
    full = dict(CARD, id="0054", controls=[{"metric": "blank.product.sigma_26-100", "within": 0.03}], mentor_conditions=[], readings=[],
                runs_before_registration=[{"what": "reference scorecard", "files": [str(left)]}])
    assert G.card_faults(full) == []
    assert abs(G.run_time(full["runs_before_registration"][0])[0] - then) < 2
    written = G.clock.strftime("%Y-%m-%dT%H:%M:%S", G.clock.localtime(then + 1800))                    # half an hour off, from memory
    assert any("not that of its files" in f for f in G.card_faults(dict(full, runs_before_registration=[{"what": "x", "files": [str(left)], "when": written}])))
    assert any("names the files" in f for f in G.card_faults(dict(full, runs_before_registration=[{"what": "x", "when": written}])))
    assert any("not there" in f for f in G.card_faults(dict(full, runs_before_registration=[{"what": "x", "files": [str(tmp_path / "gone.json")]}])))
    assert G.card_faults(dict(full, runs_before_registration=[{"what": "a look at a figure", "when": written, "no_file": "nothing was written"}])) == []
    late = G.clock.time() + 7200
    os.utime(left, (late, late))
    assert any("newer than the registration" in f for f in G.card_faults(full))
    os.utime(left, (then, then))
    # an emulation is dated by its files too: thresholds committed after it are refused
    emulated = dict(full, runs_before_registration=[{"what": "emulation", "files": [str(left)], "emulation": True}], thresholds_commit="abc")
    assert G.card_faults(emulated, commit_time=lambda c: then - 60) == []
    assert any("after the first emulation" in f for f in G.card_faults(emulated, commit_time=lambda c: then + 60))
    f = tmp_path / "card.json"
    f.write_text(json.dumps(full))
    rec = G.register(f)
    assert rec["runs"][0]["when"] == G.clock.strftime("%Y-%m-%dT%H:%M:%S", G.clock.localtime(left.stat().st_mtime))


def test_a_one_sided_control_fails_only_when_the_row_is_worse(tmp_path, monkeypatch):
    # the bias is a target-type row: from -0.5 to +0.2 it crosses zero and is better, at +0.9 it is worse by 0.4
    card = dict(CARD, id="0002", controls=[{"metric": "blank.product.bias", "within": 0.1, "side": "worse"},
                                           {"metric": "blank.product.time_ratio", "within": 0.01, "side": "worse"}])
    f = register(tmp_path, monkeypatch, card, when="2026-11-27T09:00:00")
    base = write(tmp_path, "base", card_of(scale=0.5, shift=-0.5))
    better = card_of(scale=0.4, shift=0.2)
    better.metrics["blank.product.time_ratio"]["value"] = 2.2                 # better by far more than the width: passes
    v = G.judge(write(tmp_path, "better", better), base, RULES, f, check_files=False)
    assert [c["ok"] for c in v["controls"]] == [True, True] and v["controls"][0]["worse_by"] < 0 and v["controls"][0]["side"] == "worse"
    v = G.judge(write(tmp_path, "worse", card_of(scale=0.4, shift=0.9)), base, RULES, f, check_files=False)
    assert not v["controls"][0]["ok"] and any("control worse" in r for r in v["reasons"])
    two_sided = dict(card, id="0003", controls=[{"metric": "blank.product.bias", "within": 0.1}])
    f = register(tmp_path, monkeypatch, two_sided, when="2026-11-27T09:00:00")
    assert not G.judge(tmp_path / "better", base, RULES, f, check_files=False)["controls"][0]["ok"]    # the same movement, read on both sides


def test_single_observation_leaves_flagged_out():
    import numpy as np
    from neubach.eval.scorecard import single_observation

    level = np.array([0.2, -0.4, 1.3, -2.5, 0.1, 9.0])
    r = single_observation(level, np.array([0, 0, 0, 0, 0, 1], bool))
    assert r["worst"] == 2.5 and r["beyond1"] == 40.0
    assert abs(r["p90"] - np.percentile([0.2, 0.4, 1.3, 2.5, 0.1], 90)) < 1e-12
