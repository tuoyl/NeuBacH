"""The step of prediction and counts at the limb of the Earth (neubach.eval.scorecard.earth_steps)."""
import numpy as np
import pandas as pd

from neubach.eval import scorecard as SC
from neubach.products import background as PB


def observation(obsid, leak, sky, seconds=1200, start=0):
    """Two crossings (rising at 300 s, setting at 900 s). The prediction is ``1 + leak`` in view, the counts ``1 + sky``."""
    t = start + np.arange(seconds)
    elv = np.where((np.arange(seconds) >= 300) & (np.arange(seconds) < 900), 20.0, -20.0)
    view = elv > 0
    d = {"time": t, "obsid": obsid, "elv": elv, "all_on": True}
    for k in range(21):
        d[PB.P[k]] = 10.0 * (1 + leak * view)
        d[PB.S[k]] = 10.0 * (1 + sky * view)
    return pd.DataFrame(d)


def test_the_step_is_in_view_over_occulted_whichever_way_the_limb_is_crossed():
    pred = pd.concat([observation("A", 0.02, 0.01), observation("B", 0.0, 0.01, start=10000)], ignore_index=True)
    s = SC.earth_steps(pred).set_index("obsid")
    assert list(s.crossings) == [2, 2]
    assert np.isclose(s.pred["A"], np.log(1.02)) and np.isclose(s.pred["B"], 0.0)
    assert np.allclose(s.obs, np.log(1.01))


def test_crossings_with_a_gap_a_detector_off_or_too_near_the_edge_are_left_out():
    a = observation("A", 0.02, 0.0)
    a.loc[(a.time > 360) & (a.time < 370), "all_on"] = False          # inside the 100 s after the rising: only the setting counts
    b = observation("B", 0.02, 0.0, start=10000)
    b = b[(b.time < 10000 + 850) | (b.time > 10000 + 860)]            # seconds missing before the setting: only the rising counts
    c = observation("C", 0.02, 0.0, seconds=400, start=20000)         # the file ends 100 s after the rising: no crossing
    s = SC.earth_steps(pd.concat([a, b, c], ignore_index=True)).set_index("obsid")
    assert list(s.index) == ["A", "B"] and list(s.crossings) == [1, 1]


def test_the_metrics_of_a_source_and_of_blank_sky():
    pred = pd.concat([observation(f"O{k}", 0.02 + 0.001 * k, 0.01, start=10000 * k) for k in range(4)], ignore_index=True)
    card = SC.Card()
    out = SC.step_metrics(card, "crab", pred, source=True)
    assert len(out["observations"]) == 4
    m = card.metrics["crab.raw.earth_step_pred"]
    assert m["better"] == "target" and m["target"] == 0.0 and 2.0 < m["value"] < 2.3
    assert "crab.raw.earth_step_obs" not in card.metrics                # the counts of a source step with the source
    card = SC.Card()
    SC.step_metrics(card, "blank", pred, source=False)
    assert card.metrics["blank.raw.earth_step_pred"]["better"] == "info"
    assert np.isclose(card.metrics["blank.raw.earth_step_residual"]["value"], 100 * (np.log(1.01) - np.log(1.0215)), atol=0.02)
