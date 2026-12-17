"""Loaders for the RR2610 rosette-minnow Matlab reference (Matthew Alford, Oct 2026).

The reference is not in the repository. Point `MODFISH_RR2610_REF` at a folder
holding copies of these files from the MOD archive,
`MURI/Cruises/RR2609_RR2610/02_science_share/MOD/`:

- `MHA/minnow_chi/align_RR2610.mat` (v5): lags, clock fit, calibrations `A(1:2)`
- `MHA/minnow_chi/minnow_chi_RR2610.mat` (v7.3): `Seg`, `U`, `Clean` tables and grids
- `MHA/minnow_chi/ctd24_towyo_RR2610.mat` (v7.3): 24 Hz CTD `C`
- `N-Line_Tow-Yo_20261024/Processed_Data/towyo_RR2610_profiles_1m_full_v20261025.mat`
  (v5): `Profiles` table, `Gridded` 1 m profiles, `Depth`

`Seg`, `U`, `Clean` and `Profiles` are MATLAB tables, read with `mat-io` (dev dependency).
Tests that use these loaders skip when the variable is unset or a file is
missing. See `minnow_validation_notes.md`.
"""

import functools
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

DATENUM_1970 = 719529.0  # Matlab datenum of 1970-01-01

FILES = {
    "align": "align_RR2610.mat",
    "product": "minnow_chi_RR2610.mat",
    "ctd24": "ctd24_towyo_RR2610.mat",
    "profiles": "towyo_RR2610_profiles_1m_full_v20261025.mat",
}


def ref_file(key):
    """Path of one reference file, or skip the calling test."""
    root = os.environ.get("MODFISH_RR2610_REF")
    if not root:
        pytest.skip("MODFISH_RR2610_REF not set")
    path = Path(root) / FILES[key]
    if not path.exists():
        pytest.skip(f"RR2610 reference file missing: {path}")
    return path


def datenum_to_datetime64(dn):
    """Matlab datenum (days) to datetime64[ns]."""
    dn = np.asarray(dn, dtype=float)
    ns = np.round((dn - DATENUM_1970) * 86400e9)
    out = np.full(dn.shape, np.datetime64("NaT", "ns"))
    ok = np.isfinite(ns)
    out[ok] = ns[ok].astype("int64").astype("datetime64[ns]")
    return out


def _unwrap(x):
    """Matlab struct record or object array to plain Python, recursively."""
    if isinstance(x, np.ndarray) and x.dtype.names:
        recs = [{k: _unwrap(r[k]) for k in x.dtype.names} for r in x.ravel()]
        return recs[0] if len(recs) == 1 else recs
    if isinstance(x, np.ndarray) and x.dtype == object:
        if x.size == 1:
            return _unwrap(x.ravel()[0])
        return np.array([_unwrap(v) for v in x.ravel()]).reshape(x.shape)
    if isinstance(x, np.ndarray):
        x = np.squeeze(x)
        return x.item() if x.ndim == 0 else x
    return x


def _load(key, names):
    from matio import load_from_mat

    return load_from_mat(ref_file(key), variable_names=list(names))


@functools.cache
def align():
    """`A(1:2)` as two dicts. `cal` holds `t1`, `t2` dicts (`p`, `xc`, `xs`, `pdeep`, `xcdeep`, `xsdeep`, ...)."""
    return _unwrap(_load("align", ["A"])["A"])


@functools.cache
def segments():
    """`Seg` as a DataFrame, `time` as datetime64 (CTD clock).

    Product values, not the chi script's: `chi` of low-SNR rows is χ_obs floored
    at 1e-13, and `N2`, `dTdz`, flag bit 16 come from 40 m fits. The chi script's
    gradients are `N2_10`, `dTdz_10`. There is no `seg_start` column.
    """
    seg = _load("product", ["Seg"])["Seg"]
    seg["time"] = datenum_to_datetime64(seg["time"].to_numpy())
    for c in ("unit", "sensor", "cast", "dirn", "flag"):
        seg[c] = seg[c].astype("int64")
    for c in ("lowsnr", "qc", "epsB_ok"):
        seg[c] = seg[c].astype(bool)
    return seg


def _unit_table(name):
    t = _load("product", [name])[name].copy()
    t["time"] = datenum_to_datetime64(t["time"].to_numpy())
    for c in ("unit", "cast", "dirn", "flag", "nsens"):
        t[c] = t[c].astype("int64")
    return t


@functools.cache
def units():
    """`U` as a DataFrame: both units, thermistor pair combined per segment, `time` as datetime64.

    `chi` is the geometric mean of the thermistors that pass QC (the one that
    passes, else NaN), `nsens` how many pass. `flag` is the OR of both.
    """
    return _unit_table("U")


@functools.cache
def clean():
    """`Clean`: the rows of `U` from the leading unit (downcasts unit 1, upcasts unit 2)."""
    return _unit_table("Clean")


@functools.cache
def grids():
    """Product grids as a Dataset.

    `chiZ`, `epsZ`, `KZ` on (`depth`, `cast`) and `chiH`, `epsH`, `KH` on
    (`hab`, `cast`) from the clean unit. `chiZu`, `epsZu`, `chiHu`, `epsHu` per
    unit (all directions) with a trailing `unit` dimension (1 bottom, 2 top).
    Bin values are arithmetic means of the segments centred in the bin.
    """
    names = ["Z", "H", "chiZ", "epsZ", "KZ", "chiH", "epsH", "KH", "chiZu", "epsZu", "chiHu", "epsHu"]
    m = _load("product", names)
    depth = np.asarray(m["Z"], dtype=float).ravel()
    hab = np.asarray(m["H"], dtype=float).ravel()
    data = {}
    for k in names[2:]:
        v = np.asarray(m[k], dtype=float)
        dims = ("depth" if k[-1] == "Z" or k.endswith("Zu") else "hab", "cast") + (("unit",) if v.ndim == 3 else ())
        data[k] = (dims, v)
    ds = xr.Dataset(data, coords={"depth": depth, "hab": hab})
    return ds.assign_coords(cast=np.arange(1, ds.sizes["cast"] + 1), unit=[1, 2])


@functools.cache
def ctd24():
    """Matthew's 24 Hz CTD `C` as a Dataset on `time` (CTD clock)."""
    c = _unwrap(_load("ctd24", ["C"])["C"])
    time = datenum_to_datetime64(c["time"])
    names = ("p", "z", "T1", "C1", "lat", "SA", "CT", "theta1", "seg")
    ds = xr.Dataset({k: ("time", np.asarray(c[k])) for k in names}, coords={"time": time})
    return ds.assign_attrs(readme=str(c.get("readme", "")))


@functools.cache
def profiles():
    """Alex Andriatis' `Profiles` table, `tstart`/`tstop` as datetime64; row i is cast i + 1."""
    p = _load("profiles", ["Profiles"])["Profiles"].copy()
    for c in ("tstart", "tstop"):
        p[c] = datenum_to_datetime64(p[c].to_numpy())
    return p


@functools.cache
def gridded():
    """`Gridded` 1 m profiles as a Dataset (`depth` × `cast`), plus `Depth`."""
    m = _load("profiles", ["Gridded", "Depth"])
    g = _unwrap(m["Gridded"])
    depth = np.asarray(m["Depth"], dtype=float).ravel()
    nz = depth.size
    data = {}
    for k, v in g.items():
        v = np.asarray(v)
        if v.ndim == 2 and v.shape[0] == nz:
            data[k] = (("depth", "cast"), v)
    ds = xr.Dataset(data, coords={"depth": depth})
    return ds.assign_coords(cast=np.arange(1, ds.sizes["cast"] + 1))


def counts_from_volts(volts, full_range=2.5, bipolar=False):
    """Invert `modfish.modraw.efe.decode_efe4` to 24-bit ADC counts."""
    v = np.asarray(volts, dtype=float)
    c = (v / full_range + 1.0) * 2**23 if bipolar else v / full_range * 2**24
    return np.round(c)


def segment_table(frame: pd.DataFrame, unit: int, sensor: int):
    """Rows of one thermistor, sorted by time."""
    sel = frame[(frame["unit"] == unit) & (frame["sensor"] == sensor)]
    return sel.sort_values("time").reset_index(drop=True)
