"""The recomputed EHK columns and the reading of the continuous data, on made-up geometry (the comparison with real
level-1 files is scripts/server/ehk_check.py)."""

import numpy as np
import pytest

from neubach.data import continuous as C
from neubach.data import ehk as E
from neubach.data import reduce as R


def test_mission_time_and_utc():
    assert E.mjd_utc(0.0) == E.MJD0
    # 2023-12-04T21:22:45 UTC is 376348968 in a level-1 header: three leap seconds since 2012
    assert C.met("2023-12-04T21:22:45") == 376348968
    assert str(C.utc(376348968)) == "2023-12-04T21:22:45"
    assert C.met("2012-06-30T23:59:59") == 15724799 and C.met("2012-07-01T00:00:00") == 15724801


def test_frames_are_inverse_and_keep_the_pole():
    mjd = np.array([58000.0, 59500.3, 60700.7])
    r = np.array([[6.9e6, 0, 0], [1e6, -6e6, 3e6], [-4e6, 4e6, -3.9e6]])
    back = E.to_earth_fixed(E.to_inertial(r, mjd), mjd)
    assert np.allclose(back, r, atol=1e-3)
    # precession moves the pole by about 20 arcsec a year: 0.13 degrees in 2023
    pole = E.to_inertial(np.array([[0.0, 0.0, 1.0]]), np.array([60283.0]))[0]
    assert 0.12 < np.degrees(np.arccos(pole[2])) < 0.14
    v = E.to_inertial(r, mjd, np.zeros_like(r))[1]              # at rest on the ground: carried by the rotation
    assert np.allclose(np.linalg.norm(v, axis=1), E.EARTH_RATE * np.hypot(r[:, 0], r[:, 1]), rtol=1e-9)


def test_geodetic():
    lon, lat, h = E.geodetic(np.array([[E.EARTH_RADIUS + 500e3, 0, 0], [0, 0, 6356752.314 + 100.0], [0, -(E.EARTH_RADIUS + 1.0), 0]]))
    assert np.allclose(lon[[0, 2]], [0, 270]) and np.allclose(lat, [0, 90, 0], atol=1e-6) and np.allclose(h, [500e3, 100, 1], atol=1e-2)


def test_sun_direction():
    # March equinox 2024 (03-20 03:06 UTC): the Sun at the equinox of date, 0.34 degrees from that of J2000
    s = E.sun_direction(np.array([60389.129]))[0]
    assert abs(np.degrees(np.arcsin(s[2]))) < 0.15 and abs(np.degrees(np.arctan2(s[1], s[0]))) < 0.4
    # June solstice: declination 23.44
    assert abs(np.degrees(np.arcsin(E.sun_direction(np.array([60481.87]))[0][2])) - 23.44) < 0.02


def _scene(tgt_from_nadir_deg, azimuth_deg, sun):
    """Satellite above the +x axis at 550 km; target at an angle from the nadir, turned about the x axis."""
    pos = np.array([[E.EARTH_RADIUS + 550e3, 0.0, 0.0]])
    a, z = np.radians(tgt_from_nadir_deg), np.radians(azimuth_deg)
    tgt = np.array([[-np.cos(a), np.sin(a) * np.cos(z), np.sin(a) * np.sin(z)]])
    return pos, tgt, np.array([sun], float) / np.linalg.norm(sun)


SIZE = np.degrees(np.arcsin(E.EARTH_RADIUS / (E.EARTH_RADIUS + 550e3)))


def test_elevation_above_the_limb():
    elv, dye, nte = E.earth_elevation(*_scene(SIZE + 30.0, 0.0, [1, 0, 0]))       # Sun behind the satellite: all in view is lit
    assert elv[0] == pytest.approx(30.0, abs=1e-9) and dye[0] == elv[0] and nte[0] == E.NOT_IN_VIEW
    assert E.sunshine(elv, dye, nte)[0] == 3
    elv, dye, nte = E.earth_elevation(*_scene(SIZE + 30.0, 0.0, [-1, 0, 0]))      # Sun behind the Earth
    assert nte[0] == elv[0] and dye[0] == E.NOT_IN_VIEW and E.sunshine(elv, dye, nte)[0] == 2


def test_day_night_line_in_view():
    # Sun along +y: the half of the disk towards +y is lit and the day-night line passes through the nadir
    elv, dye, nte = E.earth_elevation(*_scene(SIZE + 20.0, 0.0, [0, 1, 0]))       # target on the lit side
    assert dye[0] == elv[0] and nte[0] == pytest.approx(SIZE + 20.0, abs=0.01) and E.sunshine(elv, dye, nte)[0] == 3
    elv, dye, nte = E.earth_elevation(*_scene(SIZE + 20.0, 180.0, [0, 1, 0]))     # on the dark side
    assert nte[0] == elv[0] and dye[0] == pytest.approx(SIZE + 20.0, abs=0.01) and E.sunshine(elv, dye, nte)[0] == 2
    # pointing at the lit ground, 25 degrees from the nadir and so from the line
    elv, dye, nte = E.earth_elevation(*_scene(25.0, 0.0, [0, 1, 0]))
    assert elv[0] < 0 and dye[0] == pytest.approx(-25.0, abs=0.01) and nte[0] == -dye[0] and E.sunshine(elv, dye, nte)[0] == 1
    elv, dye, nte = E.earth_elevation(*_scene(25.0, 180.0, [0, 1, 0]))
    assert nte[0] == pytest.approx(-25.0, abs=0.01) and dye[0] == -nte[0] and E.sunshine(elv, dye, nte)[0] == 0


def test_cutoff_rigidity_is_the_table_between_its_nodes():
    assert E.cutoff_rigidity([0.0], [0.0])[0] == pytest.approx(11.908)
    assert E.cutoff_rigidity([360.0], [0.0])[0] == pytest.approx(11.908) and E.cutoff_rigidity([-360.0], [0.0])[0] == pytest.approx(11.908)
    assert E.cutoff_rigidity([15.0], [2.5])[0] == pytest.approx((11.908 + 12.802 + 12.427 + 13.291) / 4)
    assert E.cutoff_rigidity([120.0], [70.0])[0] == pytest.approx(3.933)          # latitude clipped to 50
    assert np.isnan(E.cutoff_rigidity([np.nan], [0.0])[0])


def test_saa_region_and_timers():
    region = E.load_saa_region()
    assert len(region) > 50
    inside = E.in_saa([320.0, -40.0, 10.0, 100.0, 300.0, 330.0], [-20.0, -20.0, -30.0, -20.0, 20.0, -43.0], region)
    assert inside.tolist() == [True, True, True, False, False, True]
    t = np.arange(100.0)
    flag = (t >= 20) & (t < 30)
    since, until = E.saa_timers(t, flag, np.array([10.0, 19.0, 20.0, 29.0, 30.0, 35.0]))
    assert np.isnan(since[0]) and until[:2].tolist() == [9.0, 0.0]                # 0 on the last second before going in
    assert since[2:].tolist() == [0.0, 0.0, 1.0, 6.0] and until[2:4].tolist() == [0.0, 0.0] and np.isnan(until[4:]).all()


def _orbit(n):
    t = np.arange(0.0, n)
    w = 2 * np.pi / 5700.0
    xyz = (E.EARTH_RADIUS + 540e3) * np.stack([np.cos(w * t), np.sin(w * t) * np.cos(0.7), np.sin(w * t) * np.sin(0.7)], -1)
    return t, xyz


def test_orbit_that_stands_still_gives_no_value():
    t, xyz = _orbit(400)
    xyz[150:260] = xyz[149]                                                       # the receiver repeats its last fix
    lon, lat, alt = E.geodetic(xyz)
    orbit = {"Time": t, "X": xyz[:, 0], "Y": xyz[:, 1], "Z": xyz[:, 2], "Lon": lon, "Lat": lat, "Alt": alt}
    kept, _ = E.moving_orbit(orbit)
    assert len(kept) == 400 - 111                                                 # and the first fix after, a jump
    att = {"Time": t, "Ra": np.full(400, 80.0), "Dec": np.full(400, 20.0), "Delta": np.zeros(400)}
    out = E.ehk_columns(np.arange(100.0, 300.0), orbit, att)
    nan = np.isnan(out["EHK.ELV"])
    assert nan[55:155].all() and not nan[:49].any() and not nan[162:].any()
    assert np.isnan(out["EHK.COR"][60]) and np.isnan(out["EHK.SAA_FLAG"][60]) and np.isfinite(out["EHK.COR"][10])


def test_ehk_columns_follow_the_orbit_file():
    t, xyz = _orbit(6000)
    lon, lat, alt = E.geodetic(xyz)
    orbit = {"Time": t, "X": xyz[:, 0], "Y": xyz[:, 1], "Z": xyz[:, 2], "Lon": lon, "Lat": lat, "Alt": alt}
    att = {"Time": t, "Ra": np.full(len(t), 80.0), "Dec": np.full(len(t), 20.0), "Delta": np.full(len(t), 0.01)}
    grid = np.arange(1000.0, 5000.0)
    out = E.ehk_columns(grid, orbit, att)
    assert np.allclose(out["EHK.SAT_LAT"], lat[1000:5000]) and np.allclose(out["EHK.SAT_ALT"], alt[1000:5000])
    assert np.allclose(out["EHK.COR"], E.cutoff_rigidity(lon[1000:5000], lat[1000:5000]))
    assert np.array_equal(out["EHK.SAA_FLAG"], E.in_saa(lon[1000:5000], lat[1000:5000]).astype(float))
    assert np.allclose(np.linalg.norm(np.stack([out["EHK.X"], out["EHK.Y"], out["EHK.Z"]], -1), axis=1), E.EARTH_RADIUS + 540e3)
    assert set(np.unique(out["EHK.SUNSHINE"])) <= {0.0, 1.0, 2.0, 3.0, 4.0} and out["EHK.ELV"].min() < 0 < out["EHK.ELV"].max()
    assert (out["EHK.T_SAA"][out["EHK.SAA_FLAG"] == 1] == 0).all() and np.all(out["EHK.ANG_DIST"] == 0.01)


def _events(times, det):
    ev = np.zeros(len(times), R.EVT_DTYPE)
    ev["Time"], ev["Det_ID"] = times, det
    return ev


def test_event_chain_reads_like_one_table():
    a, b = _events(np.arange(0.0, 5.0), 0), _events(np.arange(5.0, 12.0), 1)
    chain = C.EventChain([a, _events([], 0), b])
    assert len(chain) == 12 and np.array_equal(chain[3:8]["Time"], np.arange(3.0, 8.0)) and len(chain[20:30]) == 0
    assert np.array_equal(chain[0:12]["Det_ID"], np.r_[np.zeros(5), np.ones(7)])


def test_event_intervals_split_at_long_gaps_only():
    t0 = np.sort(np.concatenate([np.arange(0.5, 100.0, 0.25), np.arange(140.0, 200.0, 0.25), np.arange(280.0, 300.0, 0.25)]))
    t1 = np.arange(10.2, 290.0, 0.5)
    times = np.concatenate([t0, t1])
    det = np.concatenate([np.zeros(len(t0), int), np.ones(len(t1), int)])
    order = np.argsort(times, kind="stable")
    ev = _events(times[order], det[order])
    for chunk in (10_000_000, 97):                                               # across chunk borders too
        starts, stops, ordered = C.event_intervals(ev, chunk=chunk)
        assert ordered
        assert starts[0].tolist() == [0.5, 280.0] and stops[0].tolist() == [199.75, 299.75]      # 40 s kept, 80 s split
        assert starts[1].tolist() == [10.2] and stops[1].tolist() == [289.7] and len(starts[2]) == 0
    cover, _ = C.event_coverage(ev, np.arange(0, 300))
    assert cover[0, 0] == pytest.approx(0.5) and cover[1:199, 0].min() == 1 and cover[199, 0] == pytest.approx(0.75) and cover[200:280, 0].max() == 0
    assert cover[10, 1] == pytest.approx(0.8) and cover[:, 2].max() == 0
    assert not C.event_intervals(_events([3.0, 2.0, 5.0], [0, 0, 0]))[2]


def test_hour_files_takes_the_newest_version(tmp_path):
    d = tmp_path / "Y202312" / "20231204-2364"
    d.mkdir(parents=True)
    for name in ("HXMT_20231204T22_HE-PM_FFFFFF_V1_1K.FITS", "HXMT_20231204T22_HE-PM_FFFFFF_V2_1K.FITS", "HXMT_20231204T23_HE-PM_FFFFFF_V1_1K.FITS"):
        (d / name).touch()
    t22 = C.met("2023-12-04T22:10:00")
    files, missing = C.hour_files(tmp_path, "HE-PM", t22, t22 + 3600 * 2)
    assert [f.name[5:22] for f in files] == ["20231204T22_HE-PM", "20231204T23_HE-PM"] and "_V2_" in files[0].name
    assert missing == ["20231205T00 HE-PM"]


def _passes(n=9000, flagged=(True, True)):
    """An exposure with two passages through the SAA (particle monitor high) and the level-1 columns as a file whose
    flag saw the passages named in ``flagged``."""
    time = 1e8 + np.arange(n, dtype=float)
    true = np.zeros(n, bool)
    true[2000:2900] = true[7000:7800] = True
    pm = np.where(true, 800.0, 0.7)
    seen = np.zeros(n, bool)
    if flagged[0]:
        seen[2000:2900] = True
    if flagged[1]:
        seen[7000:7800] = True
    since, until = E.saa_timers(time, seen, time)
    since, until = np.where(np.isnan(since), 5000.0 + np.arange(n), since), np.where(np.isnan(until), 4000.0 - np.arange(n) + n, until)
    lon, lat = np.full(n, 100.0), np.full(n, 30.0)                       # far from the region: the particle monitor alone decides
    return time, lon, lat, pm, seen.astype(float), since, until, true


def test_a_right_flag_of_the_saa_is_left_as_it_is():
    time, lon, lat, pm, flag, since, until, _ = _passes()
    f, s, u, n = E.repair_saa(time, lon, lat, pm, flag, since, until)
    assert n == 0 and f is not None and np.array_equal(f, flag) and np.array_equal(s, since) and np.array_equal(u, until)


def test_a_missed_passage_is_counted_from_the_particle_monitor():
    time, lon, lat, pm, flag, since, until, true = _passes(flagged=(True, False))
    assert since[8000] > 5000                                              # the file: the SAA lies 1.4 hours back
    f, s, u, n = E.repair_saa(time, lon, lat, pm, flag, since, until)
    assert n == 800 and np.array_equal(f.astype(bool), true)
    assert s[8000] == 8000 - 7799 and s[7400] == 0 and u[6999] == 0 and u[6000] == 7000 - 6000 - 1
    assert np.array_equal(s[:7000], since[:7000])                           # up to the missed passage as the file
    assert np.array_equal(u[7800:], until[7800:])                           # after the last passage the file is kept: every flag is 0 or 1


def test_after_fill_values_the_timers_outside_the_passages_are_unknown():
    time, lon, lat, pm, flag, since, until, true = _passes(flagged=(False, False))
    flag[:1500] = 255.0
    f, s, u, n = E.repair_saa(time, lon, lat, pm, flag, since, until)
    assert n == 1700 and np.isnan(s[:2000]).all() and np.array_equal(u[7800:], until[7800:])      # the flags after the last passage are right
    flag[8500:] = 255.0
    u = E.repair_saa(time, lon, lat, pm, flag, since, until)[2]
    assert np.isnan(u[7800:]).all()
    assert s[3000] == 3000 - 2899 and u[3000] == 7000 - 3000 - 1 and np.isfinite(s[2000:]).all() and np.isfinite(u[:7800]).all()
