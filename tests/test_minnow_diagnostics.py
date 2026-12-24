"""`minnow.diagnostics` on synthetic segment tables with known wake and sensor ratios."""

import numpy as np
import pandas as pd
import pytest

from modfish.minnow import diagnostics as dg
from modfish.minnow.chi import FLAG_DECEL, FLAG_LOWSNR, FLAG_SLOW, FLAG_SPIKE

LEADING = {"a": 1, "b": -1}  # a leads down, b leads up


def _row(unit="a", dirn=1, z=225.0, chi=1.0, W=1.0, flag=0, sensor="t1", **kw):
    return {"unit": unit, "sensor": sensor, "dirn": dirn, "z": z, "W": dirn * W, "Wmin": W, "Wprev": W,
            "hab": 2000.0 - z, "flag": flag, "chi": chi, **kw}


def _wake(z, down, up, W=1.0, n=1, flag=0):
    """Both units both ways at depth z. Trailing over leading is `down` (b/a) and `up` (a/b)."""
    vals = (("a", 1, 1.0), ("b", 1, down), ("b", -1, 1.0), ("a", -1, up))
    return [_row(u, d, z, c, W=W, flag=flag) for u, d, c in vals for _ in range(n)]


def test_chi_profiles_bins_medians_and_drops_flagged_rows():
    seg = pd.DataFrame([_row(z=10, chi=1.0), _row(z=20, chi=3.0), _row(z=60, chi=5.0),
                        _row(z=30, chi=1e6, flag=FLAG_SPIKE), _row(z=30, chi=1e6, flag=FLAG_SLOW),
                        _row(z=30, chi=1e6, flag=FLAG_DECEL)])
    p = dg.chi_profiles(seg, dz=50).set_index("zbin")
    assert p["median"].to_dict() == {25.0: 2.0, 75.0: 5.0}
    assert p.n.to_dict() == {25.0: 2, 75.0: 1}


def test_chi_profiles_keeps_lowsnr_and_leaves_nonpositive_out_of_gmean():
    seg = pd.DataFrame([_row(chi=-1.0, flag=FLAG_LOWSNR), _row(chi=2.0), _row(chi=8.0)])
    p = dg.chi_profiles(seg).iloc[0]
    assert (p.n, p["median"]) == (3, 2.0)
    assert p.gmean == pytest.approx(4.0)


def test_wake_ratios_recover_imposed_factors():
    rows = [r for z in np.arange(225, 1500, 50.0) for r in _wake(z, 4.0, 9.0)]
    rows.append(_row("a", 1, 300.0, 1e6, W=0.3))  # too slow
    out = dg.wake_ratios(pd.DataFrame(rows), LEADING)
    assert out["median"].to_numpy() == pytest.approx([4.0, 9.0, 1.0])
    assert (out.nbins == 26).all()


def test_wake_ratios_without_upcasts_reports_no_bins():
    rows = [r for z in (225.0, 275.0) for r in _wake(z, 4.0, 9.0) if r["dirn"] == 1]
    out = dg.wake_ratios(pd.DataFrame(rows), LEADING)
    assert out.nbins.tolist() == [2, 0, 0]
    assert out["median"].iloc[0] == pytest.approx(4.0)
    assert out["median"].iloc[1:].isna().all()


@pytest.mark.parametrize("leading", [{"a": 1}, {"a": 1, "b": 1}, {"a": 1, "b": -1, "c": 1}])
def test_wake_ratios_needs_one_unit_leading_each_way(leading):
    with pytest.raises(ValueError, match="leading"):
        dg.wake_ratios(pd.DataFrame(_wake(225.0, 4.0, 9.0)), leading)


def test_wake_table_by_wmin_separates_speeds_and_keeps_slow_segments():
    rows = []
    for k, z in enumerate((225.0, 275.0, 325.0)):
        rows += [{**r, "chi": r["chi"] * 10**k} for r in _wake(z, 2.0, 3.0, W=0.9)]
        rows += [{**r, "chi": r["chi"] * 10**k} for r in _wake(z, 20.0, 30.0, W=0.3, flag=FLAG_SLOW)]
    out = dg.wake_table(pd.DataFrame(rows), LEADING, by="Wmin", edges=(0.2, 0.4, 0.8, 1.0), n_min=1)
    down = out[out.kind == "trailing/leading down"].set_index("lo")
    up = out[out.kind == "trailing/leading up"].set_index("lo")
    assert down["median"].to_dict() == pytest.approx({0.2: 20.0, 0.4: np.nan, 0.8: 2.0}, nan_ok=True)
    assert up["median"].to_dict() == pytest.approx({0.2: 30.0, 0.4: np.nan, 0.8: 3.0}, nan_ok=True)
    assert down.nbins.to_dict() == {0.2: 3, 0.4: 0, 0.8: 3}


def test_wake_table_by_hab_finds_a_wake_that_grows_near_the_bottom():
    rows = _wake(1990.0, 8.0, 1.0) + _wake(1850.0, 2.0, 1.0)  # hab 10 and 150 m
    out = dg.wake_table(pd.DataFrame(rows), LEADING, by="hab", edges=(0, 50, 200), n_min=1)
    down = out[out.kind == "trailing/leading down"]
    assert down["median"].tolist() == pytest.approx([8.0, 2.0])
    assert down[["lo", "hi"]].to_numpy().tolist() == [[0, 50], [50, 200]]


def test_wake_table_drops_depth_bins_with_few_segments():
    rows = _wake(225.0, 2.0, 2.0, n=5) + _wake(275.0, 100.0, 100.0, n=4)
    out = dg.wake_table(pd.DataFrame(rows), LEADING, by="Wmin", edges=(0.5, 1.5), n_min=5)
    assert out.nbins.tolist() == [1, 1, 1]
    assert out["median"].tolist() == pytest.approx([2.0, 2.0, 1.0])


def test_leading_speed_response_removes_depth_and_flags_decel():
    """Chi doubles with depth bin; unit a reads 3x only while decelerating."""
    rows = []
    for k, z in enumerate((125.0, 175.0)):
        base = 2.0**k
        for unit, dirn in LEADING.items():
            rows += [_row(unit, dirn, z, base), _row(unit, -dirn, z, 50.0)]
        rows.append(_row("a", 1, z, 3 * base, W=0.5) | {"Wprev": 0.9})  # decelerating
        rows.append(_row("b", -1, z, base, W=0.5))  # steady
    lead, summ = dg.leading_speed_response(pd.DataFrame(rows), LEADING)
    assert len(lead) == 8  # trailing rows dropped
    assert lead[lead.U > 0.8].r.to_numpy() == pytest.approx(1.0)
    slow = summ[summ.Ubin.astype(str) == "(0.4, 0.6]"].set_index(["unit", "decel"]).r_med
    assert slow[("a", True)] == pytest.approx(3.0)
    assert slow[("b", False)] == pytest.approx(1.0)


def _pairs(t1, t2, labels=("t1", "t2"), flag2=0, day=1, **kw):
    """One unit, one row per thermistor and time; rows are shuffled so pairing cannot rely on order."""
    t = pd.date_range(f"2026-12-{day:02d}", periods=len(t1), freq="1s")
    rows = [_row(sensor=s, chi=c, time=ti, flag=f, **kw)
            for s, chi, f in ((labels[0], t1, 0), (labels[1], t2, flag2)) for ti, c in zip(t, chi)]
    return pd.DataFrame(rows).sample(frac=1, random_state=0)


@pytest.mark.parametrize("labels", [("t1", "t2"), (1, 2)])
def test_sensor_ratios_pairs_in_time_for_both_label_styles(labels):
    out = dg.sensor_ratios(_pairs([2.0, 40.0, 600.0], [1.0, 10.0, 100.0], labels))
    assert len(out) == 1
    assert (out.n.item(), out["median"].item()) == (3, pytest.approx(4.0))


def test_sensor_ratios_reports_disagreeing_and_nonpositive_pairs():
    out = dg.sensor_ratios(_pairs([1.0, 1.0, 50.0, 1.0, -1.0], [1.0, 1.0, 1.0, 50.0, 1.0])).iloc[0]
    assert (out.n, out.n_nonpos) == (4, 1)
    assert out.share_apart == pytest.approx(0.5)  # beyond 10x either way


def test_sensor_ratios_drops_pair_when_one_thermistor_is_flagged():
    seg = pd.concat([_pairs([1.0], [100.0], flag2=FLAG_SPIKE), _pairs([2.0], [1.0], day=2)])
    out = dg.sensor_ratios(seg)
    assert (out.n.item(), out["median"].item()) == (1, pytest.approx(2.0))


def test_sensor_ratios_groups_by_column_and_skips_single_thermistor_units():
    seg = pd.concat([_pairs([2.0], [1.0], cast=1), _pairs([1.0], [5.0], cast=2, day=2),
                     _pairs([3.0], [1.0], cast=1, unit="b").query("sensor == 't1'")])
    out = dg.sensor_ratios(seg, by=("unit", "cast"))
    assert out.set_index(["unit", "cast"])["median"].to_dict() == pytest.approx({("a", 1): 2.0, ("a", 2): 0.2})
