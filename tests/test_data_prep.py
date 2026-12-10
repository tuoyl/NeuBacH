import io
import tarfile

import numpy as np
import pytest

from neubach.data import reduce as R
from neubach.io import archive as A


def test_parse_wget_list():
    text = (
        " wget -c -t 0 -O HXMT_P0101293001_L1_Ver1_11_20210121.taz http://archive.hxmt.cn/iapi/downloadopen/1L/abc\n"
        "junk line\n"
        "wget -c -t 0 -O HXMT_P0202041146_L1_Ver1_20_20220603.taz http://archive.hxmt.cn/iapi/downloadopen/1L/xyz\n"
    )
    pkgs = A.parse_wget_list(text)
    assert [p.obsid for p in pkgs] == ["P0101293001", "P0202041146"]
    assert pkgs[1].url.endswith("/xyz")


@pytest.mark.parametrize("name, keep", [
    ("P0202041/P0202041146/AUX/HXMT_P0202041146_EHK_FFFFFF_V1_L1P.FITS", True),
    ("P0202041/P0202041146/P020204114601-20200608-01-01/HE/HXMT_P020204114601_HE-Evt_FFFFFF_V2_L1P.FITS", True),
    ("P0202041/P0202041146/P020204114601-20200608-01-01/ACS/HXMT_P020204114601_Att_FFFFFF_V1_L1P.FITS", True),
    ("P0202041/P0202041146/P020204114601-20200608-01-01/ME/HXMT_P020204114601_ME-Evt_FFFFFF_V1_L1P.FITS", False),
    ("P0202041/P0202041146/P020204114601-20200608-01-01/LE/HXMT_P020204114601_LE-Evt_FFFFFF_V1_L1P.FITS", False),
])
def test_wanted(name, keep):
    assert A.wanted(name) is keep


def _tar_gz(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def test_extract_keeps_only_wanted(tmp_path):
    arc = tmp_path / "x.taz"
    arc.write_bytes(_tar_gz({
        "P1/P1001/P100101-x/HE/a_HE-HV_.FITS": b"hv",
        "P1/P1001/P100101-x/ME/a_ME-Evt_.FITS": b"me",
    }))
    out = A.extract(arc, tmp_path / "l1")
    assert [p.name for p in out] == ["a_HE-HV_.FITS"]
    assert out[0].read_bytes() == b"hv"


def test_extract_rejects_path_escape(tmp_path):
    arc = tmp_path / "x.taz"
    arc.write_bytes(_tar_gz({"../HE/evil.FITS": b"x"}))
    with pytest.raises(ValueError):
        A.extract(arc, tmp_path / "l1", patterns=("*",))


def _events(rows):
    ev = np.zeros(len(rows), R.EVT_DTYPE)
    for i, (t, det, ch, pw, acd, et, fl) in enumerate(rows):
        ev[i] = (t, det, ch, pw, (acd, 0, 0), et, fl)
    return ev


def test_reduce_events_classes_and_binning():
    ev = _events([
        (100.2, 3, 40, 60, 0, 0, 0),   # nai, second 0
        (100.9, 3, 40, 60, 0, 0, 0),   # nai, second 0
        (101.5, 3, 40, 60, 1, 0, 0),   # nai with ACD, second 1
        (101.6, 5, 10, 90, 0, 0, 0),   # csi
        (101.7, 5, 200, 95, 1, 0, 0),  # csi with ACD
        (101.8, 5, 11, 95, 0, 1, 0),   # csi, event type 1: counted in the total only
        (102.1, 0, 7, 40, 0, 0, 0),    # short pulse width
        (102.2, 0, 7, 60, 0, 1, 0),    # event type 1: excluded from nai
        (99.0, 0, 7, 60, 0, 0, 0),     # before the grid
    ])
    red = R.reduce_events(ev, t0=100, n_sec=3, chunk=3)  # small chunks exercise accumulation
    assert red.counts["nai"].shape == (3, 18, 256)
    assert red.counts["nai"][0, 3, 40] == 2
    assert red.counts["nai"].sum() == 2
    assert red.counts["nai_acd"][1, 3, 40] == 1
    # CsI cubes stay in raw Channel
    assert red.counts["csi"][1, 5, 10] == 1 and red.counts["csi"].sum() == 1
    assert red.counts["csi_acd"][1, 5, 200] == 1 and red.counts["csi_acd"].sum() == 1
    assert red.rates["csi_all"][1, 5] == 3
    assert red.rates["short_pw"][2, 0] == 1
    assert red.rates["event_type1"][2, 0] == 1 and red.rates["event_type1"].sum() == 2
    assert red.rates["all"].sum() == 8
    assert red.attrs["n_outside_grid"] == 1
    assert red.pulse_width.sum() == 8


def test_align_table_latest_before_and_gaps():
    grid = np.arange(10, 16)
    times = np.array([9.5, 11.0, 12.0, 15.0])
    out = R.align_table(times, {"x": np.array([1, 2, 3, 4])}, grid, max_gap=2.0)["x"]
    # grid 10 -> row at 9.5; 11 -> 11; 12 -> 12; 13 -> 12; 14 -> 12 (gap 2); 15 -> 15
    np.testing.assert_array_equal(out, [1, 2, 3, 3, 3, 4])
    out = R.align_table(times, {"x": np.array([1, 2, 3, 4])}, grid, max_gap=1.0)["x"]
    assert np.isnan(out[4])


def test_table_time_rebuilds_unusable_column():
    fits = pytest.importorskip("astropy.io.fits")
    good = fits.BinTableHDU.from_columns([fits.Column("Time", "D", array=[266244285.0, 266244286.0, 266244287.0])])
    good.header["TSTART"], good.header["TSTOP"] = 266244285, 266244287
    np.testing.assert_array_equal(R.table_time(good, "Time"), [266244285, 266244286, 266244287])
    bad = fits.BinTableHDU.from_columns([fits.Column("Time", "D", array=[3e-232] * 3)], name="SAA_Info")
    bad.header["TSTART"], bad.header["TSTOP"] = 266244285, 266244287
    R.REPAIRED_TIME.clear()
    np.testing.assert_array_equal(R.table_time(bad, "Time"), [266244285, 266244286, 266244287])
    assert [n.upper() for n in R.REPAIRED_TIME] == ["SAA_INFO"]
    # the same table running from 60 s before TSTART to 60 s after TSTOP
    padded = fits.BinTableHDU.from_columns([fits.Column("Time", "D", array=[5e-257] * 123)], name="SAA_Info")
    padded.header["TSTART"], padded.header["TSTOP"] = 266244285, 266244287
    t = R.table_time(padded, "Time")
    assert t[0] == 266244225 and t[60] == 266244285 and t[-1] == 266244347
    other = fits.BinTableHDU.from_columns([fits.Column("Time", "D", array=[5e-257] * 50)], name="SAA_Info")
    other.header["TSTART"], other.header["TSTOP"] = 266244285, 266244287
    with pytest.raises(ValueError):
        R.table_time(other, "Time")


def test_write_h5_roundtrip(tmp_path):
    h5py = pytest.importorskip("h5py")
    ev = _events([(100.2, 3, 40, 60, 0, 0, 0)])
    red = R.reduce_events(ev, t0=100, n_sec=2)
    p = tmp_path / "e_he.h5"
    R.write_h5(red, p, {"exp_id": "E1", "missing": None})
    with h5py.File(p) as f:
        assert f["counts/nai"][0, 3, 40] == 1
        assert f.attrs["exp_id"] == "E1"
        assert list(f["time"][:]) == [100, 101]


def test_catalog_reads_expolist_from_truncated_package():
    from neubach.io import catalog as C

    xml = (b"<HXMT_OBSERVATION><Target>BLANK_SKY1</Target><Ra_pnt CMT='x'>49.5</Ra_pnt>"
           b"<Dec_pnt>-7.3</Dec_pnt><Tstart>1</Tstart><Tstop>9</Tstop>"
           b"<DATE-OBS>2017-11-02T05:00:57</DATE-OBS><DATE-END>2017-11-02T17:56:12</DATE-END>"
           b"<Exposure_Number>4</Exposure_Number></HXMT_OBSERVATION>")
    pkg = _tar_gz({"P1/P1001/ExpoList.XML": xml, "P1/P1001/big.FITS": np.random.default_rng(0).bytes(200_000)})
    info = C.parse_expolist(C.expolist_from_head(pkg[:50_000]))  # cut inside the second member
    assert info["target"] == "BLANK_SKY1"
    assert info["date_obs"] == "2017-11-02T05:00:57"
    assert info["ra"] == "49.5" and info["n_exposures"] == "4"


def test_catalog_falls_back_to_fits_cards():
    from neubach.io import catalog as C

    cards = (f"{'OBJECT':<8}= 'BLANK_SKY2'".ljust(80) + f"{'DATE-OBS':<8}= '2017-11-18T06:11:08'".ljust(80)
             + f"{'TSTART':<8}= {185609468:>20}".ljust(80) + f"{'RA_PNT':<8}= {57.3952:>20}".ljust(80)).encode()
    pkg = _tar_gz({"P1/P1001/x.FITS": cards + np.random.default_rng(0).bytes(200_000)})
    with pytest.raises(ValueError):
        C.expolist_from_head(pkg[:50_000])
    info = C.parse_fits_cards(pkg[:50_000])
    assert info["target"] == "BLANK_SKY2" and info["tstart"] == "185609468" and info["ra"] == "57.3952"


# ---- HXMTDAS-equivalent HE steps ----

from neubach.data import hxmt_he as H  # noqa: E402


def _toy_chan2pi():
    pi = np.full((18, 256, 2), -1, np.int16)
    cum = np.full((18, 256, 2), np.inf)
    n = np.zeros((18, 256), np.int16)
    pi[:, 40] = (30, 31)
    cum[:, 40] = (0.25, 1.0)
    n[:, 40] = 2
    pi[:, 41, 0] = 32
    cum[:, 41, 0] = 1.0
    n[:, 41] = 1
    return H.Chan2Pi(pi, cum, n, source="toy")


def test_chan_to_pi_follows_table_weights():
    tab = _toy_chan2pi()
    rng = np.random.default_rng(1)
    det = np.zeros(20000, np.int64)
    out = H.chan_to_pi(det, np.full(20000, 40), tab, rng)
    assert set(np.unique(out)) == {30, 31}
    assert abs((out == 30).mean() - 0.25) < 0.02
    assert (H.chan_to_pi(det, np.full(20000, 41), tab, rng) == 32).all()
    assert (H.chan_to_pi(det, np.full(20000, 5), tab, rng) == -1).all()  # channel without PI


def test_flag_glitches_runs_and_multi_detector_reset():
    step = 50e-6
    # detector 2: five events 50 us apart -> spike; a sixth one 1 ms later is normal
    t = [1000.0 + k * step for k in range(5)] + [1000.0 + 4 * step + 1e-3]
    d = [2] * 6
    # detector 4: only four close events -> not a spike
    t += [2000.0 + k * step for k in range(4)]
    d += [4] * 4
    # detectors 6, 7, 8 spike at the same moment -> shower, kept
    for det in (6, 7, 8):
        t += [3000.0 + k * step + det * 1e-6 for k in range(5)]
        d += [det] * 5
    order = np.argsort(t)
    t, d = np.array(t)[order], np.array(d)[order]
    flag = H.flag_glitches(t, d, np.ones(len(t), bool))
    assert flag[d == 2].tolist() == [True] * 5 + [False]
    assert not flag[d == 4].any()
    assert not flag[np.isin(d, (6, 7, 8))].any()
    # Event_Type 1 events are never part of a spike
    assert not H.flag_glitches(t, d, d != 2)[d == 2].any()


def test_reduce_events_removes_spike_and_converts_to_pi():
    rows = [(100.5 + k * 50e-6, 3, 41, 60, 0, 0, 0) for k in range(5)]  # spike
    rows += [(101.2, 3, 41, 60, 0, 0, 0), (101.4, 3, 5, 60, 0, 0, 0)]    # good; no PI
    red = R.reduce_events(_events(rows), t0=100, n_sec=2, chunk=3, overlap=10, chan2pi=_toy_chan2pi())
    assert red.counts["nai"].sum() == 1 and red.counts["nai"][1, 3, 32] == 1
    assert red.rates["glitch"][0, 3] == 5
    assert red.rates["no_pi"][1, 3] == 1
    assert red.attrs["spectral_axis"] == "PI"


def test_interval_coverage_and_short_runs():
    grid = np.arange(10.0, 16.0)
    np.testing.assert_allclose(H.interval_coverage([10.5, 13.0], [12.0, 14.25], grid),
                               [0.5, 1.0, 0.0, 1.0, 0.25, 0.0])
    good = np.array([1, 1, 0, 1, 1, 1, 0, 1], bool)
    np.testing.assert_array_equal(H.drop_short_runs(good, 3), [0, 0, 0, 1, 1, 1, 0, 0])
    np.testing.assert_array_equal(H.both_ends(np.array([1, 1, 0, 1, 1], bool)), [1, 0, 0, 1, 1])


def test_satpos_uses_ascending_or_descending_map():
    asc, desc = np.zeros((18, 72)), np.zeros((18, 72))
    asc[9, 2] = 99.0  # latitude 0..5, longitude 10..15, ascending only
    lon = np.array([11.0, 11.0, 11.0, 11.0])
    lat = np.array([1.0, 2.0, 3.0, 2.5])  # up, up, up, down
    np.testing.assert_array_equal(H.satpos_ok(lon, lat, asc, desc), [False, False, False, True])


def test_quality_combines_conditions():
    pd = pytest.importorskip("pandas")
    n = 30
    hk = {"EHK.ELV": 50.0, "EHK.COR": 10.0, "EHK.SAA_FLAG": 0.0, "EHK.TN_SAA": 900.0,
          "EHK.T_SAA": 900.0, "EHK.ANG_DIST": 0.01, "EHK.SAT_LON": 100.0, "EHK.SAT_LAT": 0.0}
    hk = {k: np.full(n, v) for k, v in hk.items()}
    for d in range(18):
        hk[f"HE_HV.HE_HV_PHODet.HV_PHODet_{d}"] = np.full(n, -1000.0)
        hk[f"HE_DTime.HE_DeadTime.DeadTime_PHODet_{d}"] = np.full(n, 30000.0)
    for b in range(3):
        hk[f"HE_DTime.HE_DeadTime.Length_Time_Cycle_{b}"] = np.full(n, 1e6)
    hk["EHK.COR"][20:] = 5.0                              # low rigidity from second 20
    hk["HE_HV.HE_HV_PHODet.HV_PHODet_7"][:] = -6.5        # detector 7 off
    q = H.quality(pd.DataFrame(hk), np.ones((n, 18), np.float32))
    np.testing.assert_allclose(q["live"], 0.97)
    assert q["good"][:19, 0].all() and not q["good"][19:, 0].any()  # second 19 touches the bad sample
    assert not q["good"][:, 7].any()


def test_a_box_without_csi_events_is_recognised_and_completed_from_the_others():
    from neubach.data import dataset as D

    rng = np.random.default_rng(3)
    n = 400
    weight = rng.uniform(0.8, 1.2, 18)                                   # the detectors do not count alike
    level = 300 * (1 + 0.5 * np.sin(np.arange(n) / 40))                  # the particle environment changes
    csi = rng.poisson(level[:, None] * weight[None, :]).astype(float)
    on = np.ones((n, 18), bool)
    on[350:, :] = False                                                  # high voltage off: nothing is silent there
    quiet = csi.copy()
    quiet[100:300, 12:18] = rng.poisson(5, (200, 6))                     # box 12-17 delivers hardly any CsI events
    quiet[350:] = 0
    nai = rng.poisson(40 * weight[None, :] * np.ones((n, 1))).astype(float)     # the other events go on as usual
    silent = D.csi_silent_boxes(quiet, nai, on)
    assert silent.shape == (n, 3) and not silent[:, :2].any()
    assert silent[110:290, 2].all() and not silent[:90, 2].any() and not silent[310:, 2].any()
    assert abs(int(silent[:, 2].sum()) - 200) <= 2                       # the edges are found to a second
    assert not D.csi_silent_boxes(csi, nai, on).any()                    # nothing is found in ordinary data
    double = np.where((np.arange(n)[:, None] > 150) & (D.BOX[None, :] < 2), 2.0, 1.0)      # two boxes deliver every event twice
    assert not D.csi_silent_boxes(csi * double, nai * double, on).any()  # that is another matter
    odd = D.box_odd(csi * double + nai * double, on)
    assert odd[160:340].all() and not odd[:140].any() and not odd[350:].any() and not D.box_odd(csi + nai, on).any()

    shares = D.box_shares(D.by_box(quiet), ~silent.any(axis=1) & on.all(axis=1))
    np.testing.assert_allclose(shares.sum(), 1.0)
    truth = csi[:, D.SCIENCE_DET].sum(axis=1)
    filled = D.fill_silent(D.by_box(quiet), silent, shares)
    rows = silent[:, 2]
    assert np.abs(filled[rows] / truth[rows] - 1).max() < 0.05           # counting noise of the silent box only
    assert abs(np.mean(filled[rows] / truth[rows]) - 1) < 0.005
    plain = quiet[:, D.SCIENCE_DET].sum(axis=1)
    assert np.mean(plain[rows] / truth[rows]) < 0.75                     # what the sum read before
    np.testing.assert_allclose(filled[~rows & on.all(axis=1)], plain[~rows & on.all(axis=1)])
    # bands: the share of a box may differ from band to band
    cube = np.stack([quiet, 2 * quiet * np.where(D.BOX == 2, 0.5, 1.0)[None, :]], axis=2)
    s2 = D.box_shares(D.by_box(cube), ~silent.any(axis=1) & on.all(axis=1))
    assert s2.shape == (3, 2) and s2[2, 1] < s2[2, 0]
    f2 = D.fill_silent(D.by_box(cube), silent, s2)
    assert f2.shape == (n, 2) and abs(np.mean(f2[rows, 1] / (2 * truth[rows] * (1 - 0.5 * shares[2]))) - 1) < 0.01
    assert np.isnan(D.fill_silent(D.by_box(quiet), np.ones((n, 3), bool), shares)).all()


def test_two_silent_boxes_a_blind_detector_that_is_off_and_a_box_without_events():
    import pandas as pd

    from neubach.data import dataset as D
    from neubach.data import hxmt_he as H

    rng = np.random.default_rng(4)
    n = 300
    csi = rng.poisson(300, (n, 18)).astype(float)
    nai = rng.poisson(150, (n, 18)).astype(float)                        # ratio 2: as in ordinary data
    on = np.ones((n, 18), bool)
    quiet = csi.copy()
    quiet[100:200, 6:18] = rng.poisson(5, (100, 12))                     # two boxes at once: the median of the three is silent too
    silent = D.csi_silent_boxes(quiet, nai, on)
    assert silent[110:190, 1:].all() and not silent[:, 0].any() and not silent[:90].any() and not silent[210:].any()
    # the blind detector off: its box is still judged, by its science detectors
    off = on.copy()
    off[:, H.BLIND_DET] = False
    one = csi.copy()
    one[100:200, 12:18] = rng.poisson(5, (100, 6))
    assert D.csi_silent_boxes(one, nai, off)[110:190, D.BOX[H.BLIND_DET]].all()
    off[:, 13] = False                                                   # a science detector off: the box is not on
    assert not D.csi_silent_boxes(one, nai, off)[:, 2].any()
    # one box on while the others switch on (a single event, all of it CsI): nothing to compare with, nothing silent
    alone = np.zeros((n, 18), bool)
    alone[:, :6] = True
    alone[150:] = True
    few_c, few_n = csi.copy(), nai.copy()
    few_c[:150, 6:], few_n[:150, 6:] = 0, 0
    few_c[149, 12] = 1
    assert not D.csi_silent_boxes(few_c, few_n, alone).any()
    # a box that counts as on and delivers nothing
    events = (csi + nai).astype(int)
    events[250:260, :6] = 0
    dead = D.box_dead(events, on)
    assert dead[250:260].all() and dead.sum() == 10
    gone = on.copy()
    gone[250:260, :6] = False                                            # known to be off: not dead
    assert not D.box_dead(events, gone).any()

    # the stored box sums: the exposures before a start give the shares, the later ones do not
    rows = []
    for i, share in enumerate([0.30, 0.30, 0.30, 0.30, 0.30, 0.30, 0.40]):
        box = np.array([(1 - share) / 2, (1 - share) / 2, share]) * 1e6
        row = {"exp_id": f"E{i}", "start": 1000.0 * i, "seconds": 3000} | {f"self_csi_{b}": box[b] for b in range(3)}
        row |= {f"{name}_{b}_{k}": box[b] * (k + 1) for name in ("csi", "csia") for b in range(3) for k in range(D.N_CSI)}
        rows.append(row)
    sums = pd.DataFrame(rows)
    early = D.shares_before(sums, 5500.0)
    assert early["csi"].shape == (3, D.N_CSI) and np.allclose(early["self_csi"], [0.35, 0.35, 0.30]) and np.allclose(early["csi"][2], 0.30)
    late = D.shares_before(sums, 7000.0)                                 # five before it: one of them with the other share
    assert np.allclose(late["self_csi"][2], (4 * 0.30 + 0.40) / 5)
    assert D.shares_before(sums, 0.0) is None and np.allclose(D.shares_before(sums, 500.0)["csia"][2], 0.30)


def test_a_box_that_delivers_every_event_twice_is_recognised_by_parity_and_restored():
    from neubach.data import dataset as D

    rng = np.random.default_rng(5)
    n, channels = 300, 64
    true = rng.poisson(0.5, (n, 18, channels)).astype(np.uint16)          # spectra of the events as they happened
    csi = rng.poisson(80, (n, 18)).astype(np.uint32)
    on = np.ones((n, 18), bool)
    on[280:] = False
    twice = np.zeros((n, 3), bool)
    twice[50:120, 0] = True                                               # one box
    twice[150:260, :] = True                                              # all three at once: no box to compare with
    # each of the two copies lands in the channel of the event or in the next one, on its own (the random number of
    # the PI conversion is drawn per copy): neither copy is the truer one
    def dithered():
        moved = rng.binomial(true, 0.4)
        moved[:, :, -1] = 0
        out = true - moved
        out[:, :, 1:] += moved[:, :, :-1]
        return out
    one, other = dithered(), dithered()
    seen = np.where(twice[:, D.BOX][:, :, None], one + other, one)
    seen_csi = np.where(twice[:, D.BOX], 2 * csi, csi)
    found = D.doubled_boxes([seen.sum(axis=2) + seen_csi, seen_csi], on)
    assert found.shape == (n, 3) and (found == twice).all()               # to the second, with nothing found elsewhere
    assert not D.doubled_boxes([true.sum(axis=2) + csi, csi], on).any()
    assert not D.doubled_boxes([seen.sum(axis=2) + seen_csi, seen_csi], np.zeros((n, 18), bool)).any()
    np.testing.assert_array_equal(D.halve_doubled(seen_csi, found), csi)
    back = D.halve_doubled(seen, found)
    assert back.dtype == seen.dtype
    np.testing.assert_array_equal(back.sum(axis=2), true.sum(axis=2))     # every detector keeps its number of events
    np.testing.assert_array_equal(back[~found[:, D.BOX]], seen[~found[:, D.BOX]])
    rows = found[:, D.BOX]
    # below every channel edge: never fewer events than if the upper copy of each pair were kept, never more than
    # with the lower one, and where the count is even exactly half
    cum, both = np.cumsum(back[rows].astype(int), axis=1), np.cumsum(seen[rows].astype(int), axis=1)
    assert ((cum >= both // 2) & (cum <= (both + 1) // 2)).all()
    # no channel is favoured: the spectrum summed over the seconds is half of what was counted, channel by channel,
    # within the counting error of the pairs that straddle an edge (always the lower copy would sit 0.12 channels low)
    kept, half = back[rows].sum(axis=0).astype(float), seen[rows].sum(axis=0) / 2
    straddle = (both % 2).sum(axis=0)                                     # pairs with an edge between their copies
    z = (np.cumsum(kept) - np.cumsum(half))[:-1] / np.sqrt(straddle[:-1] / 4)
    assert abs(z.mean()) < 0.5 and abs(z).max() < 4.5
    channel = np.arange(channels)
    assert abs((kept * channel).sum() / kept.sum() - (half * channel).sum() / half.sum()) < 0.01
    low = np.diff((both + 1) // 2, axis=1, prepend=0).sum(axis=0)         # what ceil(C / 2) would keep
    assert (half * channel).sum() / half.sum() - (low * channel).sum() / low.sum() > 0.08
