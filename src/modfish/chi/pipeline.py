"""Assemble the `/chi` group of an L1 tree from the L0 `efe/c1` files."""

import logging

import numpy as np
import pandas as pd
import xarray as xr

from modfish.chi.batchelor import BandResponse
from modfish.chi.closure import _interp_at, closure, stratification
from modfish.chi.config import FLAG_MEANINGS, FLAG_NOENV, ChiParams
from modfish.chi.load import load_c1
from modfish.chi.noise import resolve
from modfish.chi.spectra import dtdc, run_range, welch_dof, window_slices
from modfish.utils import gap_aware_rate, provenance

logger = logging.getLogger(__name__)


def _closure(chi, spd, fs, strat: xr.Dataset, params: ChiParams) -> xr.Dataset:
    """`closure` with one `BandResponse` per Welch segment length.

    Ranges differ in `fs` by the ppm scatter of their measured rates, so
    one table per segment length `M`, built at the median `fs` of its
    windows, serves all of them; `r_of` takes each window's own `fs` for
    the bins it sums. The speed grid reaches the fastest window with a
    finite `chi`.

    Parameters
    ----------
    chi, spd, fs : numpy.ndarray
        Per window: band chi (K^2/s), fall rate (m/s), sampling rate (Hz).
    strat : xarray.Dataset
        `stratification` output on the windows.
    params : ChiParams
        Chi parameters.

    Returns
    -------
    xarray.Dataset
        `closure` output on all windows.
    """
    M = np.round(params.nsec * fs)
    use = np.isfinite(chi) & np.isfinite(spd)
    out = None
    for m in np.unique(M):
        idx = np.flatnonzero(M == m)
        live = idx[use[idx]]
        spd_max = max(float(spd[live].max()) if live.size else 0.0,
                      params.min_spd + 0.02)
        table = BandResponse.build(params, float(np.median(fs[idx])), spd_max)
        part = closure(chi[idx], spd[idx], fs[idx], strat.isel(time=idx), params, table)
        if idx.size == M.size:
            return part
        if out is None:
            out = closure(np.full(M.size, np.nan), spd, fs, strat, params, table)
        for name in part.data_vars:
            out[name].values[idx] = part[name].values
    return out


def _label_casts(centers, casts: xr.Dataset):
    """Cast id and direction of each window center.

    Parameters
    ----------
    centers : numpy.ndarray
        datetime64, window center times.
    casts : xarray.Dataset
        `casts` group with dim `cast` and variables `start_time`,
        `end_time`, `direction`.

    Returns
    -------
    label : numpy.ndarray of int
        Cast id at each center, 0 where the center falls outside every
        cast interval.
    direction : numpy.ndarray of object
        "down" or "up" from the cast's `direction`, "none" outside every
        cast.
    """
    label = np.zeros(centers.size, dtype=int)
    direction = np.full(centers.size, "none", dtype=object)
    for cid, t0, t1, d in zip(casts["cast"].values, casts["start_time"].values,
                              casts["end_time"].values, casts["direction"].values, strict=True):
        inside = (centers >= t0) & (centers <= t1)
        label[inside] = int(cid)
        direction[inside] = str(d)
    return label, direction


def _record_floor(diag, deep_frac=80, qs=(0.02, 0.05, 0.30),
                  ref_f=(4.0, 10.0, 20.0, 37.5)):
    """The record's own floor estimate and its lower-tail flatness.

    Pools the subsampled raw PSDs kept by `run_range`, takes the deepest
    `100 - deep_frac` percent of them and inverts the chi-square quantile,
    `N_hat(q) = P_q / Q(q)`, with `Q` the quantile of `chi^2_nu / nu` at
    the degrees of freedom of the pooled spectra. The result is an upper
    bound on this record's floor. Flatness is `N_hat(0.30) / N_hat(0.02)`
    at 20 Hz; near 1 means a stationary additive level dominates the tail.

    Parameters
    ----------
    diag : list of tuple
        One `(Pf, depth, f, nu)` entry per range: captured raw PSDs (one
        row per window), the window depths, the shared frequency axis and
        the Welch degrees of freedom (`welch_dof`) of those spectra.
    deep_frac : float, optional
        Depth percentile above which windows are pooled.
    qs : tuple of float, optional
        Probabilities of the lower-tail quantiles. The flatness uses the
        first and last, the returned estimate the second.
    ref_f : tuple of float, optional
        Hz, frequencies at which the estimate is reported.

    Returns
    -------
    ref_f : numpy.ndarray
        Hz, the reporting frequencies.
    n_hat : numpy.ndarray
        V^2/Hz, the floor estimate at `qs[1]` on `ref_f`.
    flatness : float
        `N_hat(qs[2]) / N_hat(qs[0])` at 20 Hz.

    All of `n_hat` and `flatness` are NaN when fewer than 200 spectra
    survive either guard.
    """
    from scipy.stats import chi2

    ref = np.asarray(ref_f, dtype=float)
    if not diag:
        return ref, np.full(ref.size, np.nan), np.nan
    # Each range carries its own fs, and run_range's Welch grid depends on
    # fs, so two ranges of one deployment can produce frequency grids of
    # different length (or the same length from a different fs). Ranges in
    # one deployment do not always share a grid, so pool only the entries
    # that share one, keeping the largest group.
    groups = {}
    for Pf, dep, fg, nu in diag:
        groups.setdefault(np.asarray(fg, dtype=float).tobytes(), []).append((Pf, dep, fg, nu))
    best = max(groups.values(), key=lambda g: sum(int(d[0].shape[0]) for d in g))
    P = np.concatenate([d[0] for d in best])
    dep = np.concatenate([d[1] for d in best])
    f = np.asarray(best[0][2], dtype=float)
    # one grid means one (fs, nperseg) pair, so one nu
    nu = float(best[0][3])
    good = np.isfinite(dep)
    if good.sum() < 200:
        return ref, np.full(ref.size, np.nan), np.nan
    P, dep = P[good], dep[good]
    deep = dep >= np.nanpercentile(dep, deep_frac)
    if deep.sum() < 200:
        return ref, np.full(ref.size, np.nan), np.nan
    Q = chi2.ppf(np.asarray(qs), nu) / nu
    emp = np.percentile(P[deep], 100 * np.asarray(qs), axis=0)
    nhat = emp / Q[:, None]
    j = int(np.argmin(np.abs(f - 20.0)))
    flat = float(nhat[2, j] / nhat[0, j])
    at_ref = 10 ** np.interp(ref, f, np.log10(nhat[1]))
    return ref, at_ref, flat


def chi_dataset(ctd: xr.Dataset, casts: xr.Dataset, c1, ranges: pd.DataFrame,
                params: ChiParams) -> xr.Dataset:
    """Build the window-level chi Dataset from an L1 `ctd` group, its
    `casts` table and the loaded `efe/c1` column.

    Every gap-free range in `ranges` is windowed with `window_slices`, its
    environment (`depth`, `p`, `lon`, `lat`, `t`, `SP`, fall rate) is
    interpolated from `ctd` onto the window centers, and `run_range`
    computes chi over the window. Ranges are concatenated along `time`.
    When `params.closure` is set, `stratification` and `closure` add
    `chi_tot`, `eps_chi`, `r`, `n2`, `Tz`, `Sz`, `Rrho` and their flag bits
    are folded into `chi_flag`.

    Parameters
    ----------
    ctd : xarray.Dataset
        L1 `ctd` group (16 Hz), with `time`, `depth`, `p`, `lon`, `lat`,
        `t`, `SP`, `SA`, `CT`.
    casts : xarray.Dataset
        L1 `casts` group, dim `cast`, with `start_time`, `end_time`.
    c1 : numpy.ndarray
        float32 volts, the concatenated `efe/c1` stream from `load_c1`.
    ranges : pandas.DataFrame
        Gap-free range table from `load_c1` (columns `i0`, `n`, `start`,
        `fs`).
    params : ChiParams
        `enabled` must be True and `gain` set.

    Returns
    -------
    xarray.Dataset
        On dim `time` (window centers), with data variables `depth`,
        `p`, `lon`, `lat`, `spd`, `chi`, `phi`, `kmax`, `n_bins`,
        `range_id`, `chi_flag`, `direction` ("down", "up", or "none"
        outside every cast; `spd` is the speed magnitude, so upcast
        windows, where the sensor is likely in the wake, are only told
        apart by this variable), coordinate `cast`, and, when
        `params.closure` is True, `chi_tot`, `eps_chi`, `r`, `n2`, `Tz`,
        `Sz`, `Rrho`. Group attrs carry every `ChiParams` field,
        `flag_meanings`, `range_fs`, `n_ranges`, `n_windows` and
        `modfish.utils.provenance` (`modfish_version`, `modfish_commit`
        when running from a git checkout), and, when `params.noise` resolves to a floor,
        that floor's provenance (`noise_source`, `noise_records`,
        `noise_measured`, `noise_nu`) and the record's own floor estimate
        (`record_floor_f`, `record_floor_n`, `record_flatness_20hz`) for
        comparison; the estimate never feeds back into the subtraction.

    Raises
    ------
    ValueError
        When `params.enabled` is False or `params.gain` is None, or when
        no range yields a full window.
    """
    if not params.enabled or params.gain is None:
        raise ValueError("chi_dataset needs ChiParams with enabled=True and a gain")
    floor = resolve(params.noise)
    time_ns = ctd["time"].values.astype("datetime64[ns]").astype("int64")
    spd16 = np.abs(gap_aware_rate(ctd["depth"].values, ctd["time"].values, params.spd_smooth))

    # _record_floor pools across ranges, so size the stride from the
    # deployment's total window count. Targeting about 5000 retained
    # spectra leaves roughly 1000 in the deepest 20 percent whatever way
    # the record is split into ranges. 5000 x 82 bins x 8 bytes is 3.3 MB.
    total_win = sum(int(r.n) / (params.step * float(r.fs))
                    for _, r in ranges.iterrows()
                    if np.isfinite(r.fs) and r.n >= 2)
    stride = 0 if floor is None else max(int(round(total_win / 5000)), 1)

    pieces = []
    diag = []
    for rid, r in ranges.iterrows():
        if not np.isfinite(r.fs) or r.n < 2:
            continue
        starts, centers_s = window_slices(int(r.n), float(r.fs), params)
        if starts.size == 0:
            continue
        # Only the range start is needed here (element 0 of range_time's
        # full per-sample grid, by construction); building that whole
        # grid just to read one scalar is a multi-hundred-MB transient
        # on a single-range 12 h deployment at 320 Hz.
        start_ns = np.datetime64(r.start, "ns").astype("int64")
        centers_ns = start_ns + np.round(centers_s * 1e9).astype("int64")
        env = {name: _interp_at(centers_ns, time_ns, ctd[name].values)
               for name in ("depth", "p", "lon", "lat", "t", "SP")}
        spd = _interp_at(centers_ns, time_ns, spd16)
        dt_dc = dtdc(env["SP"], env["t"], env["p"])
        seg = c1[int(r.i0):int(r.i0) + int(r.n)]
        out = run_range(seg, float(r.fs), spd, dt_dc, params,
                        noise=floor, diag_stride=stride)
        pieces.append(xr.Dataset(
            dict(depth=("time", env["depth"]), p=("time", env["p"]), lon=("time", env["lon"]),
                 lat=("time", env["lat"]), spd=("time", spd), chi=("time", out["chi"]),
                 phi=("time", out["phi"]),
                 kmax=("time", out["kmax"]), n_bins=("time", out["n_bins"]),
                 range_id=("time", np.full(starts.size, int(rid), dtype=int)),
                 chi_flag=("time", out["flag"])),
            coords=dict(time=centers_ns.astype("datetime64[ns]"))))
        if out["diag_idx"].size:
            diag.append((out["diag_Pf"], env["depth"][out["diag_idx"]], out["diag_f"],
                         welch_dof(float(r.fs), params.window, params.nsec)))
    if not pieces:
        raise ValueError("no full chi window in any range")
    ds = xr.concat(pieces, dim="time")
    label, direction = _label_casts(ds["time"].values, casts)
    ds = ds.assign_coords(cast=("time", label))
    ds["direction"] = ("time", direction)

    if params.closure:
        strat = stratification(ctd, ds["time"].values, params)
        fs_win = ranges.fs.values[ds["range_id"].values]
        clo = _closure(ds["chi"].values, ds["spd"].values, fs_win, strat, params)
        ds = ds.assign(**{k: strat[k] for k in ("n2", "Tz", "Sz", "Rrho")},
                       chi_tot=clo["chi_tot"], eps_chi=clo["eps_chi"], r=clo["r"])
        flag = ds["chi_flag"].values | clo["flag"].values
        # a window with a spectrum but no closure input is missing
        # environment (bit 64), not inverted stratification (bit 16)
        noenv = np.isfinite(ds["chi"].values) & ~(
            np.isfinite(strat["n2"].values)
            & np.isfinite(strat["alpha"].values)
            & np.isfinite(strat["Rrho"].values))
        flag[noenv] |= FLAG_NOENV
        ds["chi_flag"] = ("time", flag.astype(np.uint8))

    ds["chi"].attrs = dict(long_name="temperature-gradient variance dissipation, resolved band", units="K^2/s")
    ds["phi"].attrs = dict(long_name="noise fraction of the band integral", units="1",
                           comment="inf where the raw band integral is not positive")
    ds["kmax"].attrs = dict(long_name="upper integration limit", units="cpm")
    ds["spd"].attrs = dict(long_name="fall rate", units="m/s")
    ds["direction"].attrs = dict(long_name="profiling direction of the enclosing cast",
                                 flag_values="down up none")
    for name in ("depth", "p", "lon", "lat"):
        ds[name].attrs = dict(ctd[name].attrs)
    ds["chi_flag"].attrs = dict(long_name="quality flag bitmask", flag_meanings=FLAG_MEANINGS)
    attrs = {k: (v if v is not None else "") for k, v in vars(params).items()}
    attrs["flag_meanings"] = FLAG_MEANINGS
    attrs["range_fs"] = [float(x) for x in ranges.fs.values]
    attrs["n_ranges"] = int(len(ranges))
    attrs["n_windows"] = int(ds.sizes["time"])
    attrs.update(provenance())
    attrs["enabled"] = int(params.enabled)
    attrs["closure"] = int(params.closure)
    if params.closure:
        attrs["r_model"] = "welch_response"
    if floor is not None:
        attrs["noise_source"] = floor.source
        attrs["noise_records"] = floor.records
        attrs["noise_measured"] = floor.measured
        attrs["noise_nu"] = float(floor.nu)
        rf, rn, flat = _record_floor(diag)
        attrs["record_floor_f"] = [float(v) for v in rf]
        attrs["record_floor_n"] = [float(v) for v in rn]
        attrs["record_flatness_20hz"] = float(flat)
        ref = floor.at(rf)
        j20 = int(np.argmin(np.abs(rf - 20.0)))
        ratio_20 = float(rn[j20] / ref[j20])
        if np.all(np.isfinite(rn)) and ratio_20 > 10 and flat < 1.6:
            logger.warning(
                "record floor estimate is %.1fx the shipped floor at 20 Hz "
                "with a flat lower tail (%.2f). The shipped floor may not "
                "suit this record; see chi.noise per-entry override.",
                ratio_20, flat)
    ds.attrs = attrs
    return ds


def add_chi(l1: xr.DataTree, l0_files, params: ChiParams) -> xr.DataTree:
    """Return `l1` with a `/chi` group computed from `l0_files`' `efe/c1`.

    Loads and range-splits the raw conductivity-channel stream
    (`load_c1`), builds the window-level product (`chi_dataset`) from the
    L1 `ctd` and `casts` groups, and assembles a new tree carrying every
    existing group over unchanged plus the new `chi` group.

    Parameters
    ----------
    l1 : xr.DataTree
        Output of `modfish.fctd.l1.make_l1` (groups `ctd`, `casts`, ...).
    l0_files : sequence of Path
        Per-file L0 netCDF paths of the same deployment.
    params : ChiParams
        `enabled` must be True and `gain` set.

    Returns
    -------
    xr.DataTree
        A new tree: every existing group carried over, plus `chi`.

    Raises
    ------
    ValueError
        When `params.enabled` is False or `params.gain` is None, or
        propagated from `chi_dataset`/`load_c1` when no data survive.
    """
    # checked here as well so a bad config fails before load_c1 reads files
    if not params.enabled or params.gain is None:
        raise ValueError("add_chi needs ChiParams with enabled=True and a gain")
    c1, ranges = load_c1(l0_files, gap=params.gap)
    ctd = l1["ctd"].to_dataset()
    casts = l1["casts"].to_dataset()
    ds = chi_dataset(ctd, casts, c1, ranges, params)
    groups = {f"/{name}": child.to_dataset() for name, child in l1.children.items()}
    groups["/chi"] = ds
    out = xr.DataTree.from_dict(groups)
    out.attrs = dict(l1.attrs)
    return out
