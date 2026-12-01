"""`minnow.chi` in rr2610 mode against Matthew Alford's `Seg` table.

- `test_sample_hours`: the RR2610 sample hours (`MODFISH_RR2610_RAW`) with the
  whole-tow noise spectra in `tests/data/rr2610_noise_p5.npz`, which the full
  run below reproduces (chi_obs equal to 1e-6).
- `test_full_tow`: every file of both units (`MODFISH_RR2610_FULL`, 4 GB,
  ~2 min), noise from the record itself, as in Matlab.

Both need `MODFISH_RR2610_REF`. See `minnow_validation_notes.md`.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rr2610_reference as ref
from modfish.minnow import align, calibrate, chi, load

UNITS = ("minnow1_bottom", "minnow2_top")
EXACT = ("z", "W", "k1", "kc", "chi_obs", "var_Tz", "nu", "T")
CLOSE = ("F", "kB", "chi_tau003", "chi_tau008", "kB_fit")  # through N2 (2e-4 above Matlab, gsw version); kB_fit: 1 of 500,556 one grid step off (likelihood tie)


@pytest.fixture(scope="module")
def setup():
    c = ref.ctd24()
    g = ref.gridded()
    return {
        "env": chi.environment(c, z="z", temp="T1"),
        "casts": ref.profiles().rename(columns={"Hbot": "hbot"}),
        "bg": chi.background_run10(g.SA1.values, g.CT1.values, g.theta1.values),
        "depth": g.depth.values,
        "seg": ref.segments(),
    }


def _run(setup, folder, i, phase=None, noise=None):
    a = ref.align()[i]
    unit = load.read_unit(load.find_files(folder))
    cals = {ch: calibrate.Calibration.from_matlab(a["cal"][ch]["pdeep"], a["cal"][ch]["xcdeep"],
                                                   a["cal"][ch]["xsdeep"]) for ch in ("t1", "t2")}
    if phase is None:  # grid phase: start sample of Matthew's first segment inside this record
        ts = align.seconds(align.ctd_clock(unit.time.values, a))
        seg = setup["seg"]
        Sg = align.seconds(seg[(seg.unit == i + 1) & (seg.sensor == 1)].time.to_numpy())
        centre = Sg[(Sg > ts[0] + 2) & (Sg < ts[-1] - 2)][0]
        phase = int(np.argmin(np.abs(ts - centre)) - 653 // 2) % 326
    df, _ = chi.unit_segments(unit, a, cals, setup["env"], setup["casts"], setup["bg"], depth=setup["depth"],
                              phase=phase, noise=noise)
    df["unit"] = i + 1
    return df


def _compare(df, seg, strict=True):
    """Strict: same samples and times as Matlab (full tow). Loose: same samples, times ~1 ms apart.

    The sample hours get their own time fit, about 1 ms off the 41 h Matlab fit. During heave
    that moves W by up to 1 % (99th percentile), enough to shift kc by a bin in some
    segments, so only medians and flags are compared there.
    """
    m = []
    tol = pd.Timedelta("1ms") if strict else pd.Timedelta("0.1s")
    for (u, s), d in df.groupby(["unit", "sensor"]):
        S = seg[(seg.unit == u) & (seg.sensor == s)].sort_values("time")
        m.append(pd.merge_asof(d.sort_values("time"), S, on="time", direction="nearest",
                               tolerance=tol, suffixes=("", "_m")))
    m = pd.concat(m)
    assert m.chi_obs_m.notna().mean() == 1.0
    for v in EXACT + CLOSE:
        ok = np.isfinite(m[v]) & np.isfinite(m[v + "_m"]) & (m[v + "_m"] != 0)
        r = np.abs(m[v][ok] / m[v + "_m"][ok] - 1)
        if not strict:
            assert np.median(r) < 2e-3, v
        elif v in EXACT:
            np.testing.assert_allclose(m[v][ok], m[v + "_m"][ok], rtol=1e-3, atol=1e-6 if v == "W" else 0, err_msg=v)
        else:
            assert np.quantile(r, 0.999) < 2e-3, v
    nl = ~m.lowsnr.astype(bool)
    r = np.abs(m.chi[nl] / m.chi_m[nl] - 1)
    r = r[np.isfinite(r)]
    assert (np.quantile(r, 0.999) < 2e-3) if strict else (np.median(r) < 2e-3)
    fm = m.flag_m.astype(int)
    for bit in (1, 2, 8, 32):
        assert (((m.flag & bit) > 0) == ((fm & bit) > 0)).mean() > (0.9995 if strict else 0.995), bit
    d4 = ((m.flag & 4) > 0) != ((fm & 4) > 0)
    if strict:  # bit 4 differs only where kc = 3 k1, decided by rounding in Matlab
        assert np.allclose(m.kc[d4] / m.k1[d4], 3.0)
    else:
        assert d4.mean() < 0.005
    return m


def test_sample_hours(rootdir, setup):
    raw = os.environ.get("MODFISH_RR2610_RAW")
    if not raw:
        pytest.skip("MODFISH_RR2610_RAW not set")
    nz = np.load(rootdir / "data/rr2610_noise_p5.npz")
    out = [
        _run(setup, Path(raw) / folder, i, noise={ch: nz[f"minnow{i + 1}_{ch}"] for ch in ("t1", "t2")})
        for i, folder in enumerate(UNITS)
    ]
    m = _compare(pd.concat(out, ignore_index=True), setup["seg"], strict=False)
    assert len(m) > 25_000


def test_full_tow(setup):
    full = os.environ.get("MODFISH_RR2610_FULL")
    if not full:
        pytest.skip("MODFISH_RR2610_FULL not set")
    out = [_run(setup, Path(full) / folder, i, phase=0) for i, folder in enumerate(UNITS)]
    m = _compare(pd.concat(out, ignore_index=True), setup["seg"])
    assert len(m) == len(setup["seg"])
