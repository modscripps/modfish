"""Read one Epsi minnow's `.modraw` files into a single FP07 time series.

Port of `minnow_read_RR2610.m` and step 1 of `minnow_align_RR2610.m`
(Matthew Alford, RR2610). The EFE4 records carry integer-millisecond SOM
timestamps, 3 or 4 ms apart at 325.52 Hz. A linear fit of time against sample
index gives the sample rate and a smooth sample time.
"""

import itertools
import logging
from pathlib import Path

import numpy as np
import xarray as xr

from modfish.modraw.efe import decode_efe4
from modfish.modraw.framer import frame
from modfish.modraw.header import parse_som3

log = logging.getLogger(__name__)

#: Matlab `minnow_read_RR2610.m` globs `modsom_*.modraw`, which skips the stray
#: 20 kB `_00000.modraw` (dated 2097) of the RR2610 units.
FILE_PATTERN = "modsom_*.modraw"


def find_files(folder, pattern=FILE_PATTERN):
    """Sorted `.modraw` files of one unit folder."""
    return sorted(Path(folder).glob(pattern))


def _setup_from(packets):
    som3 = next((p for p in packets if p.tag == "SOM3"), None)
    return None if som3 is None else parse_som3(som3.payload)


def channel_setup(file):
    """EFE channel setup (`parse_som3`) from the first `$SOM3` frame of a file."""
    setup = _setup_from(frame(Path(file).read_bytes())[0])
    if setup is None:
        raise ValueError(f"no $SOM3 frame in {file}")
    return setup


def _seconds(t):
    return (t - np.datetime64("1970-01-01", "ns")).astype("int64") * 1e-9


def read_unit(files, channels=("t1", "t2"), name=None, min_gap=0.1, setup=None):
    """Concatenate one unit's EFE4 channels on a fitted sample time.

    Parameters
    ----------
    files : sequence of path
        `.modraw` files of one unit, any order. Files without EFE4 data are
        skipped with a warning.
    channels : sequence of str
        EFE channels to keep, volts as `decode_efe4` returns them.
    name : str, optional
        Unit name stored in the attrs, e.g. "minnow1".
    min_gap : float
        s, timestamp steps longer than this split the record into runs that
        are fitted separately. RR2610 has no gap above 0.1 s, so its record is
        one run, as in Matlab's single fit.
    setup : dict, optional
        EFE channel setup (`channel_setup` of the deployment's first file).
        The RR2610 firmware writes a `$SOM3` frame into every file. The DY203
        firmware (Jan 2026) writes it only into `modsom_0`, so a subset of
        later files needs `setup` passed in. Default: the first `$SOM3` frame
        found in `files`, applied to all of them.

    Returns
    -------
    xr.Dataset
        On `time` (fitted, SOM clock): the channels (V, float64; float32
        would lose the bottom ADC bits of the FP07 channels), `time_raw` (the
        record timestamps). Attrs: `fs` (Hz, from the longest run), `fs_runs`,
        `time_resid_rms` (s, record timestamps against the fit, as
        `align.log` reports it), `n_runs`, `n_duplicates`, `files`, and per
        channel `adc_conf_<ch>`, `full_range_<ch>` to recover counts.
    """
    framed = []
    for f in sorted(Path(f) for f in files):
        packets, _ = frame(f.read_bytes())
        framed.append((f, packets))
        if setup is None:
            setup = _setup_from(packets)
    if setup is None:
        raise ValueError("no $SOM3 channel setup in these files; pass setup=channel_setup(<first file>)")
    missing = [c for c in channels if c not in setup["channels"]]
    if missing:
        raise ValueError(f"channels {missing} not in the EFE setup {setup['channels']}")
    pieces, used = [], []
    for f, packets in framed:
        efe4 = [p for p in packets if p.tag == "EFE4"]
        try:
            efe = decode_efe4(efe4, setup)
        except ValueError as err:
            log.warning("skipping %s: %s", f, err)
            continue
        pieces.append(efe[list(channels)])
        used.append(f.name)
    del framed
    if not pieces:
        raise ValueError("no file with EFE4 data")
    ds = xr.concat(pieces, dim="time")

    # sort, then keep the first of each duplicated timestamp (Matlab sort + unique)
    t = ds.time.values
    order = np.argsort(t, kind="stable")
    t_sorted = t[order]
    first = np.r_[True, t_sorted[1:] != t_sorted[:-1]]
    keep = order[first]
    n_dup = int(t.size - keep.size)
    ds = ds.isel(time=keep)

    traw = _seconds(ds.time.values)
    breaks = np.flatnonzero(np.diff(traw) > min_gap) + 1
    bounds = np.r_[0, breaks, traw.size]
    tfit = np.empty_like(traw)
    fs_runs = []
    for i0, i1 in itertools.pairwise(bounds):
        n = np.arange(i1 - i0, dtype=float)
        p = np.polyfit(n, traw[i0:i1] - traw[i0], 1)
        tfit[i0:i1] = traw[i0] + np.polyval(p, n)
        fs_runs.append(1.0 / p[0] if i1 - i0 > 1 else np.nan)
    longest = int(np.argmax(np.diff(bounds)))

    time = np.round(tfit * 1e9).astype("int64").astype("datetime64[ns]")
    out = xr.Dataset(
        {ch: ("time", ds[ch].values.astype("float64")) for ch in channels},
        coords={"time": time},
    )
    out["time_raw"] = ("time", ds.time.values)
    for ch in channels:
        i = setup["channels"].index(ch)
        out.attrs[f"adc_conf_{ch}"] = setup["adc_conf"][i]
        out.attrs[f"full_range_{ch}"] = setup["full_range"][i]
        out[ch].attrs.update(units="V")
    out.attrs.update(
        name=name or "",
        fs=float(fs_runs[longest]),
        fs_runs=np.asarray(fs_runs, dtype=float),
        n_runs=len(fs_runs),
        time_resid_rms=float(np.std(traw - tfit)),
        n_duplicates=n_dup,
        files=used,
    )
    return out


def counts(ds, ch):
    """24-bit ADC counts of channel `ch`, inverting `decode_efe4` (exact)."""
    v = ds[ch].values
    fr = ds.attrs[f"full_range_{ch}"]
    if ds.attrs[f"adc_conf_{ch}"] == "bipolar":
        return np.round((v / fr + 1.0) * 2**23)
    return np.round(v / fr * 2**24)
