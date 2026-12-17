"""The RR2610 reference loads, and the minnow excerpt matches its calibration.

Skipped without `MODFISH_RR2610_REF` (see `rr2610_reference.py`).
"""

import modfish
import numpy as np
import pytest
import rr2610_reference as ref
from modfish.modraw.framer import frame
from modfish.modraw.header import parse_som3


def test_align_has_both_units():
    a = ref.align()
    assert [u["name"] for u in a] == ["minnow1", "minnow2"]
    assert a[0]["fs"] == pytest.approx(325.5203, abs=1e-4)
    assert a[0]["dz"] == pytest.approx(-0.09, abs=0.01)
    assert a[1]["dz"] == pytest.approx(1.80, abs=0.01)
    assert set(a[0]["cal"]) >= {"t1", "t2"}


def test_segments_table():
    seg = ref.segments()
    assert len(seg) == 500_556
    assert set(seg["unit"]) == {1, 2} and set(seg["sensor"]) == {1, 2}
    assert seg["time"].min() > np.datetime64("2026-10-24")



def test_unit_tables_and_grids():
    u, c = ref.units(), ref.clean()
    assert len(u) == 250_278 and len(c) == 125_141
    assert set(u["unit"]) == {1, 2} and c["clean"].all()
    lead = ((c["dirn"] == 1) & (c["unit"] == 1)) | ((c["dirn"] == -1) & (c["unit"] == 2))
    assert lead.all()
    g = ref.grids()
    assert g["chiZ"].dims == ("depth", "cast") and g["chiH"].dims == ("hab", "cast")
    assert g["chiHu"].dims == ("hab", "cast", "unit")
    assert g.sizes == {"depth": 3358, "hab": 401, "cast": 255, "unit": 2}
    assert g["hab"].values[0] == 0 and g["hab"].values[-1] == 400


def test_ctd24_and_profiles():
    c = ref.ctd24()
    assert c.sizes["time"] > 2_900_000
    p = ref.profiles()
    assert len(p) == 255
    assert (p["tstop"] > p["tstart"]).all()
    g = ref.gridded()
    assert g.sizes["cast"] == 255 and "theta1" in g


def test_excerpt_counts_and_deep_calibration(rootdir):
    """Volts from modfish invert to integer counts. Matthew's poly2 gives deep-water T."""
    path = rootdir / "data/MINNOW_modraw_excerpt_2026.modraw"
    packets, _ = frame(path.read_bytes())
    meta = parse_som3(next(p for p in packets if p.tag == "SOM3").payload)
    efe = modfish.modraw.read(path)["efe"].dataset
    i = meta["channels"].index("t1")
    bipolar = meta["adc_conf"][i] == "bipolar"
    counts = ref.counts_from_volts(efe["t1"].values, meta["full_range"][i], bipolar)
    volts = efe["t1"].values
    back = meta["full_range"][i] * (counts / 2**23 - 1 if bipolar else counts / 2**24)
    np.testing.assert_allclose(back, volts, rtol=0, atol=1e-12)
    cal = ref.align()[0]["cal"]["t1"]
    T = np.polyval(cal["pdeep"], (counts - cal["xcdeep"]) / cal["xsdeep"])
    # excerpt is 24 Oct 08:15 UTC, package near the bottom (~2700-3300 dbar, ~1.5-2 degC)
    assert 1.0 < np.median(T) < 2.5
