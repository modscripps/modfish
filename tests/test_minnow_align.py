import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rr2610_reference as ref
import xarray as xr
from modfish.minnow import align, load


def test_fill_nearest_matches_interp1_nearest():
    x = np.array([np.nan, 1.0, np.nan, np.nan, 4.0, np.nan])
    np.testing.assert_array_equal(align._fill_nearest(x), [1, 1, 1, 4, 4, 4])


def test_block_average_on_scan_midpoints():
    tc = np.arange(5) / 24
    ts = np.array([0.0, 0.01, 1 / 24, 2 / 24 + 0.02, 10.0])
    x = np.array([1.0, 3.0, 5.0, 7.0, 9.0])
    np.testing.assert_allclose(align.block_average(ts, x, tc), [2, 5, 7, np.nan, np.nan])


def test_xcorr_peak_recovers_shift():
    rng = np.random.default_rng(0)
    a = rng.standard_normal(5000)
    b = np.roll(a, -7)  # a(n + 7) = b(n)
    lag, r = align._xcorr_peak(a, b, 50)
    assert lag == pytest.approx(7, abs=0.01) and r > 0.99


def _synthetic(dz, c0, drift):
    """A tow-yo CTD and a thermistor dz above it, on a clock offset c0 + drift t."""
    fc = 24.0
    t = np.arange(0, 6 * 3600, 1 / fc)
    w = 0.9 * np.sign(np.sin(2 * np.pi * t / 1800))  # 15 min legs, 0.9 m/s
    z = 1000 + np.cumsum(w) / fc
    rng = np.random.default_rng(1)
    zz = np.arange(0, 2000, 0.05)
    prof = 5 - 0.002 * zz + np.cumsum(rng.standard_normal(zz.size)) * 2e-3
    T = np.interp(z, zz, prof)
    T_th = np.interp(z - dz, zz, prof)
    t0 = 1.79e9
    tsom = t0 + t + c0 + drift * t / 86400
    ctd = xr.Dataset({"p": ("time", z), "t1": ("time", T)},
                     coords={"time": np.round((t0 + t) * 1e9).astype("int64").astype("datetime64[ns]")})
    unit = xr.Dataset({"t1": ("time", -T_th)},
                      coords={"time": np.round(tsom * 1e9).astype("int64").astype("datetime64[ns]")})
    return ctd, unit


@pytest.mark.parametrize("dz", [1.8, -0.1])
def test_align_recovers_synthetic_offsets(dz):
    ctd, unit = _synthetic(dz, c0=12.3, drift=0.5)
    fit = align.align(ctd, unit, params=align.AlignParams(max_lag=30.0))
    assert fit["c0"] == pytest.approx(12.3, abs=0.05)
    assert fit["dz"] == pytest.approx(dz, abs=0.1)
    assert fit["drift"] == pytest.approx(0.5, abs=0.3)


def test_fit_reproduces_matlab_from_its_lag_table():
    for a in ref.align():
        lt = pd.DataFrame(np.atleast_2d(a["lagtab"]), columns=["t_mid", "lag_down", "r_down", "lag_up", "r_up"])
        fit = align.fit_lags(lt, a["Wd"], a["Wu"], a["t0"], align.AlignParams.rr2610())
        assert fit["c0"] == pytest.approx(a["c0"], abs=1e-9)
        assert fit["drift"] == pytest.approx(a["drift"], abs=1e-9)
        assert fit["dz"] == pytest.approx(a["dz"], abs=1e-9)
        assert fit["lag_rms"] == pytest.approx(a["lag_rms"], abs=1e-9)
        assert fit["nlag"] == a["nlag"]


def test_window_lags_match_matlab_on_sample_hours():
    """Full windows of the sample hours: minnow1 window 5 (`modsom_00009`-`00010`), minnow2 window 6 (`00010`-`00011`), 0-based."""
    raw = os.environ.get("MODFISH_RR2610_RAW")
    if not raw:
        pytest.skip("MODFISH_RR2610_RAW not set")
    c = ref.ctd24()
    prep = align.prepare_ctd(c, "T1", align.AlignParams.rr2610())
    for i, (folder, w) in enumerate((("minnow1_bottom", 5), ("minnow2_top", 6))):
        a = ref.align()[i]
        unit = load.read_unit(load.find_files(Path(raw) / folder))
        lt = align.window_lags(prep, align.seconds(unit.time.values), load.counts(unit, "t1"),
                               a["t0"], align.AlignParams.rr2610())
        mat = np.atleast_2d(a["lagtab"])[w]
        got = lt.iloc[w].to_numpy()
        assert got[0] == pytest.approx(mat[0], abs=1.0)
        np.testing.assert_allclose(got[[1, 3]], mat[[1, 3]], atol=0.02)
        np.testing.assert_allclose(got[[2, 4]], mat[[2, 4]], atol=0.01)
        dp = prep["dp"]
        assert np.nanmedian(dp[dp > 0.3]) == pytest.approx(a["Wd"], abs=1e-3)
        assert np.nanmedian(-dp[dp < -0.3]) == pytest.approx(a["Wu"], abs=1e-3)


def test_fixed_drift_recovers_offset_and_height():
    ctd, unit = _synthetic(1.3, c0=-0.6, drift=0.0)
    fit = align.align(ctd, unit, params=align.AlignParams(fit_drift=False))
    assert fit["drift"] == 0.0
    assert fit["c0"] == pytest.approx(-0.6, abs=0.05)
    assert fit["dz"] == pytest.approx(1.3, abs=0.1)


def test_params_reject_zero_iterations():
    with pytest.raises(ValueError):
        align.AlignParams(n_iter=0)
