import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rr2610_reference as ref
from modfish.minnow import align, calibrate, load


def test_from_matlab_counts_equal_volts():
    rng = np.random.default_rng(0)
    counts = rng.uniform(9e6, 1.1e7, 100).round()
    p, xc, xs = [1e-3, -0.4, 1.7], 1.0e7, 2.0e5
    T_counts = np.polyval(p, (counts - xc) / xs)
    cal = calibrate.Calibration.from_matlab(p, xc, xs, full_range=2.5)
    np.testing.assert_allclose(cal(counts * 2.5 / 2**24), T_counts, rtol=0, atol=1e-12)


def test_fit_recovers_cubic_and_slope():
    x = np.linspace(1.0, 1.4, 5000)
    T = 30 - 40 * (x - 1) + 15 * (x - 1) ** 2 - 8 * (x - 1) ** 3
    match = pd.DataFrame({"t": np.arange(x.size) / 24.0, "p": np.linspace(0, 1800, x.size),
                          "dpdt": 1.0, "x": x, "T": T, "ok": True})
    cal = calibrate.fit(match)
    np.testing.assert_allclose(cal(x), T, atol=1e-9)
    np.testing.assert_allclose(cal.slope(1.2), -40 + 30 * 0.2 - 24 * 0.04, rtol=1e-9)
    bands, hours = calibrate.diagnostics(match, cal)
    assert (bands.rms < 1e-8).all()
    assert len(hours) == 1


def test_pressure_range_selects_samples():
    match = pd.DataFrame({"t": np.arange(4.0), "p": [100.0, 1500, 2100, 2600], "dpdt": 1.0,
                          "x": [1.0, 2, 3, 4], "T": [1.0, 2, 3, 4], "ok": True})
    m = calibrate._fit_mask(match, calibrate.CalParams.rr2610())
    assert m.tolist() == [False, False, True, True]


def test_matlab_calibration_on_sample_hours():
    """Matthew's poly2 (counts, below 2000 dbar) applied to this matchup reproduces his deep residual."""
    raw = os.environ.get("MODFISH_RR2610_RAW")
    if not raw:
        pytest.skip("MODFISH_RR2610_RAW not set")
    c = ref.ctd24()
    prep = align.prepare_ctd(c, "T1", align.AlignParams.rr2610())
    for i, folder in enumerate(("minnow1_bottom", "minnow2_top")):
        a = ref.align()[i]
        unit = load.read_unit(load.find_files(Path(raw) / folder))
        for ch in ("t1", "t2"):
            m = calibrate.matchup(c, unit, ch, a, temp="T1", prep=prep)
            k = a["cal"][ch]
            mat = calibrate.Calibration.from_matlab(k["pdeep"], k["xcdeep"], k["xsdeep"])
            deep = m.ok & (m.p > 2500)
            res = m["T"][deep] - mat(m.x[deep])
            assert deep.sum() > 10_000
            assert np.sqrt(np.mean(res**2)) < 0.004  # Matlab whole tow: 1.1-1.3 mdegC
            own = calibrate.fit(m, calibrate.CalParams.rr2610())
            xr_ = m.x[deep]
            assert np.max(np.abs(own(xr_) - mat(xr_))) < 0.005
