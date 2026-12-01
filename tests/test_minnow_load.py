import logging
import os
from pathlib import Path

import numpy as np
import pytest
import rr2610_reference as ref
from modfish.minnow import load


@pytest.fixture(scope="module")
def excerpt(rootdir):
    return rootdir / "data/MINNOW_modraw_excerpt_2026.modraw"


@pytest.fixture(scope="module")
def unit(excerpt):
    return load.read_unit([excerpt], name="minnow1")


def test_read_unit_time_and_rate(unit):
    t = unit.time.values
    assert (np.diff(t) > np.timedelta64(0, "ns")).all()
    assert unit.attrs["n_runs"] == 1
    assert unit.attrs["fs"] == pytest.approx(325.52, abs=0.5)
    # record timestamps are integer ms, the fit stays within a couple of ms
    assert unit.attrs["time_resid_rms"] < 0.005
    assert list(unit.data_vars) == ["t1", "t2", "time_raw"]
    assert unit.t1.dtype == np.float64


def test_counts_are_exact(unit):
    c = load.counts(unit, "t1")
    np.testing.assert_array_equal(c, ref.counts_from_volts(unit.t1.values, 2.5, False))
    assert unit.attrs["adc_conf_t1"] == "unipolar"
    assert 0 < c.min() and c.max() < 2**24


def test_duplicate_file_adds_no_samples(excerpt, unit):
    twice = load.read_unit([excerpt, excerpt])
    assert twice.sizes["time"] == unit.sizes["time"]
    assert twice.attrs["n_duplicates"] == unit.sizes["time"]


def test_file_without_efe_is_skipped(excerpt, tmp_path, caplog):
    junk = tmp_path / "modsom_99999.modraw"
    junk.write_bytes(b"X" * 1000)
    with caplog.at_level(logging.WARNING):
        ds = load.read_unit([excerpt, junk])
    assert ds.attrs["files"] == [excerpt.name]
    assert any("skipping" in r.message for r in caplog.records)


def test_find_files_skips_stray_header_file(tmp_path):
    for name in ("_00000.modraw", "modsom_00001.modraw", "modsom_00000.modraw"):
        (tmp_path / name).write_bytes(b"")
    assert [f.name for f in load.find_files(tmp_path)] == ["modsom_00000.modraw", "modsom_00001.modraw"]


def test_rr2610_hour_rate_matches_matlab():
    """One hour per unit (`modsom_00010`) against the whole-tow fit in `align_RR2610.mat`."""
    raw = os.environ.get("MODFISH_RR2610_RAW")
    if not raw:
        pytest.skip("MODFISH_RR2610_RAW not set")
    for i, folder in enumerate(("minnow1_bottom", "minnow2_top")):
        files = load.find_files(Path(raw) / folder)
        if not files:
            pytest.skip(f"no raw files in {folder}")
        ds = load.read_unit(files)
        assert ds.attrs["fs"] == pytest.approx(ref.align()[i]["fs"], abs=5e-4)
        assert ds.attrs["n_runs"] == 1


def test_setup_from_another_file(excerpt, unit, tmp_path):
    """DY203 firmware writes $SOM3 only into modsom_0; later files need its setup."""
    from modfish.modraw.framer import frame
    from modraw_frames import reframe

    packets, _ = frame(excerpt.read_bytes())
    stripped = tmp_path / "modsom_1.modraw"
    stripped.write_bytes(reframe([p for p in packets if p.tag != "SOM3"]))
    with pytest.raises(ValueError, match="no \\$SOM3"):
        load.read_unit([stripped])
    ds = load.read_unit([stripped], setup=load.channel_setup(excerpt))
    np.testing.assert_array_equal(ds.t1.values, unit.t1.values)


def test_unknown_channel_raises(excerpt):
    with pytest.raises(ValueError, match="not in the EFE setup"):
        load.read_unit([excerpt], channels=("t1", "s1"))
