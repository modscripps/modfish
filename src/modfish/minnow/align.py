"""Clock offset, drift and mount height of a minnow against the 24 Hz CTD.

Port of steps 2 and 3 of `minnow_align_RR2610.m` (Matthew Alford, RR2610).
FP07 samples are block-averaged onto the CTD scans. In windows of `window`
seconds, dT/dt of the CTD T and of the FP07 (both low-passed) are
cross-correlated, separately on downcasts and upcasts. A thermistor `dz` above
the CTD T sensor (positive up) sees a feature `dz/|W|` later on downcasts and
earlier on upcasts, so

    lag_down = c + dz/Wd,   lag_up = c - dz/Wu,   c = c0 + drift (t - t0)

with lag = minnow time minus CTD time of the same water and Wd, Wu the median
package speeds. A robust least-squares fit gives c0, drift and dz. The sign of
dz tells which unit is mounted at the top of the rosette.
"""

import dataclasses

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt


@dataclasses.dataclass
class AlignParams:
    """Lag search and fit settings. Defaults are the RR2610 values except `max_lag`.

    Parameters
    ----------
    window : float
        s, length of the cross-correlation windows, counted from `t0`.
    max_lag : float
        s, half-width of the lag search around `lag0`. RR2610 used 6 s with
        clocks synced to within 2 s. The default 60 s covers an unsynced
        laptop clock.
    lag0 : float
        s, trial lag the FP07 record is shifted by before block averaging.
        RR2610: 2 s.
    lowpass : float
        Hz, 4th-order Butterworth low pass (zero phase) on T before dT/dt.
    w_min : float
        dbar/s, |dp/dt| above which a scan counts as downcast or upcast.
    min_dir : float
        s, minimum time per direction inside a window.
    r_min : float
        Windows with |r| at or below this are left out of the fit.
    n_iter, mad_k : int, float
        Outlier passes of the fit, each dropping lags more than `mad_k`
        scaled MADs from the previous fit.
    ctd_gap : float
        s, CTD scan steps above this break the record for filtering.
    fit_drift : bool
        Fit the clock drift. Over a few hours the drift is not resolved
        (DY203 station B, 6 h: -1.8 and +0.9 s/day for the two units, against
        0.06 s/day over the 41 h RR2610 tow); False fixes it at 0.
    """

    window: float = 3600.0
    max_lag: float = 60.0
    lag0: float = 0.0
    lowpass: float = 2.0
    w_min: float = 0.3
    min_dir: float = 600.0
    r_min: float = 0.1
    n_iter: int = 2
    mad_k: float = 3.0
    ctd_gap: float = 0.2
    fit_drift: bool = True

    def __post_init__(self):
        if self.n_iter < 1:
            raise ValueError("n_iter must be at least 1")
        if self.max_lag <= 0 or self.window <= 0:
            raise ValueError("max_lag and window must be positive")

    @classmethod
    def rr2610(cls):
        """Settings of `minnow_align_RR2610.m`."""
        return cls(max_lag=6.0, lag0=2.0)


def seconds(t):
    """datetime64 to float seconds since 1970."""
    return (np.asarray(t, dtype="datetime64[ns]") - np.datetime64("1970-01-01", "ns")).astype("int64") * 1e-9


def matlab_filtfilt(b, a, x):
    """Zero-phase filter with Matlab's `filtfilt` padding, 3 (nfilt - 1) samples, odd reflection."""
    return filtfilt(b, a, x, padtype="odd", padlen=3 * (max(len(a), len(b)) - 1))


def _fill_nearest(x):
    """Replace NaN by the nearest finite sample (Matlab `interp1(..., 'nearest', 'extrap')`)."""
    ok = np.isfinite(x)
    if ok.all() or not ok.any():
        return x
    j = np.flatnonzero(ok)
    if j.size == 1:
        return np.full_like(x, x[j[0]])
    idx = np.arange(x.size)
    pos = np.clip(np.searchsorted(j, idx), 1, j.size - 1)
    left, right = j[pos - 1], j[pos]
    pick = np.where(idx - left < right - idx, left, right)  # ties to the right, as interp1
    pick = np.clip(pick, j[0], j[-1])
    pick[idx <= j[0]] = j[0]
    pick[idx >= j[-1]] = j[-1]
    return x[pick]


def _runs(gap):
    seg = np.cumsum(gap)
    return seg, np.split(np.arange(gap.size), np.flatnonzero(gap)[1:])


def prepare_ctd(ctd, temp="t1", params=None, fc=24.0):
    """Low-passed dT/dt and dp/dt of the CTD on its own scans.

    Parameters
    ----------
    ctd : xr.Dataset
        24 Hz CTD on `time`, with `p` and the temperature `temp`.

    Returns
    -------
    dict
        `tc` (s since 1970), `T` (filled), `Tf`, `dT` (K/s, NaN at record
        breaks), `dp` (dbar/s), `seg` (record-run index), `fc`.
    """
    params = params or AlignParams()
    tc = seconds(ctd.time.values)
    gap = np.r_[True, np.diff(tc) > params.ctd_gap]
    seg, runs = _runs(gap)
    b, a = butter(4, params.lowpass / (fc / 2))
    T = _fill_nearest(np.asarray(ctd[temp].values, dtype=float))
    p = np.asarray(ctd["p"].values, dtype=float)
    Tf = T.copy()
    dp = np.full(T.shape, np.nan)
    for j in runs:
        if j.size < 100:
            continue
        Tf[j] = matlab_filtfilt(b, a, T[j])
        dp[j] = np.gradient(matlab_filtfilt(b, a, p[j])) * fc
    dT = np.r_[0.0, np.diff(Tf)] * fc
    dT[gap] = np.nan
    return {"tc": tc, "T": T, "Tf": Tf, "dT": dT, "dp": dp, "seg": seg, "fc": fc}


def block_average(ts, x, tc):
    """Mean of samples `x` (times `ts`, s) in each CTD scan interval (edges at scan midpoints)."""
    e = np.r_[tc[0] - 1 / 48, (tc[:-1] + tc[1:]) / 2, tc[-1] + 1 / 48]
    k = np.searchsorted(e, ts, side="right") - 1
    ok = (k >= 0) & (k < tc.size) & np.isfinite(x)
    s = np.bincount(k[ok], weights=x[ok], minlength=tc.size)
    n = np.bincount(k[ok], minlength=tc.size)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, s / n, np.nan)


def _xcorr_peak(a, b, maxlag):
    """Normalized cross-correlation `sum a(n+lag) b(n)` for |lag| <= maxlag, peak of |cc| with parabolic refinement."""
    n = a.size
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    cc_full = np.fft.irfft(np.fft.rfft(a, nfft) * np.conj(np.fft.rfft(b, nfft)), nfft)
    lags = np.arange(-maxlag, maxlag + 1)
    cc = cc_full[lags % nfft] / np.sqrt(np.sum(a**2) * np.sum(b**2))
    i = int(np.argmax(np.abs(cc)))
    di = 0.0
    if 0 < i < cc.size - 1:
        y = np.abs(cc[i - 1 : i + 2])
        den = y[0] - 2 * y[1] + y[2]
        di = 0.5 * (y[0] - y[2]) / den if den != 0 else 0.0
    return lags[i] + di, cc[i]


def window_lags(prep, ts, x, t0=None, params=None):
    """Lags per window and direction.

    Parameters
    ----------
    prep : dict
        `prepare_ctd` output.
    ts : array
        s since 1970, FP07 sample times on the minnow clock.
    x : array
        FP07 record (counts or volts; only the shape matters).
    t0 : float, optional
        s since 1970, start of the first window. Default the first CTD scan,
        as in Matlab.

    Returns
    -------
    pandas.DataFrame
        One row per window: `t_mid`, `lag_down`, `r_down`, `lag_up`, `r_up`
        (s, lag = minnow time minus CTD time). NaN where a window has too
        little data.
    """
    params = params or AlignParams()
    tc, fc = prep["tc"], prep["fc"]
    t0 = tc[0] if t0 is None else t0
    b, a = butter(4, params.lowpass / (fc / 2))
    X = block_average(np.asarray(ts) - params.lag0, np.asarray(x, dtype=float), tc)
    maxlag = round(params.max_lag * fc)
    nw = int((tc[-1] - t0) // params.window)
    rows = np.full((nw, 5), np.nan)
    for w in range(nw):
        j = np.flatnonzero((tc >= t0 + w * params.window) & (tc < t0 + (w + 1) * params.window))
        if j.size < params.window * fc / 2:
            continue
        xm = X[j]
        ok = np.isfinite(xm)
        if ok.sum() < j.size / 2:
            continue
        xm = _fill_nearest(xm)
        dxm = np.r_[0.0, np.diff(matlab_filtfilt(b, a, xm))] * fc
        rows[w, 0] = tc[j].mean()
        for d, sel in ((0, prep["dp"][j] > params.w_min), (1, prep["dp"][j] < -params.w_min)):
            if sel.sum() < params.min_dir * fc:
                continue
            ca = np.where(sel & np.isfinite(prep["dT"][j]), prep["dT"][j], 0.0)
            cb = np.where(sel, dxm, 0.0)
            lg, r = _xcorr_peak(ca, cb, maxlag)
            rows[w, 1 + 2 * d] = params.lag0 - lg / fc
            rows[w, 2 + 2 * d] = r
    return pd.DataFrame(rows, columns=["t_mid", "lag_down", "r_down", "lag_up", "r_up"])


def fit_lags(lagtab, Wd, Wu, t0, params=None):
    """Robust fit of `lag = c0 + drift (t - t0) +- dz/W` to the window lags.

    Parameters
    ----------
    lagtab : pandas.DataFrame
        `window_lags` output.
    Wd, Wu : float
        Median downcast and upcast package speed (dbar/s, used as m/s).
    t0 : float
        s since 1970, reference time of the clock offset.

    Returns
    -------
    dict
        `c0` (s), `drift` (s/day), `dz` (m, thermistor height above the CTD
        T sensor, positive up), `t0`, `Wd`, `Wu`, `lag_rms` (s, sample std of
        the kept residuals), `nlag` (kept lags), `n_used` (lags offered).
    """
    params = params or AlignParams()
    lt = lagtab
    gd = np.isfinite(lt.lag_down) & (np.abs(lt.r_down) > params.r_min)
    gu = np.isfinite(lt.lag_up) & (np.abs(lt.r_up) > params.r_min)
    td = (lt.t_mid[gd].to_numpy() - t0) / 86400
    tu = (lt.t_mid[gu].to_numpy() - t0) / 86400
    G = np.r_[
        np.c_[np.ones(td.size), td, np.full(td.size, 1 / Wd)],
        np.c_[np.ones(tu.size), tu, np.full(tu.size, -1 / Wu)],
    ]
    y = np.r_[lt.lag_down[gd].to_numpy(), lt.lag_up[gu].to_numpy()]
    cols = [0, 1, 2] if params.fit_drift else [0, 2]
    keep = np.ones(y.size, bool)
    for _ in range(params.n_iter):
        qc = np.linalg.lstsq(G[keep][:, cols], y[keep], rcond=None)[0]
        q = np.zeros(3)
        q[cols] = qc
        r = y - G @ q
        rk = r[keep]
        keep = np.abs(r) < params.mad_k * 1.4826 * np.median(np.abs(rk - np.median(rk)))
    return {
        "c0": float(q[0]), "drift": float(q[1]), "dz": float(q[2]), "t0": float(t0), "Wd": float(Wd),
        "Wu": float(Wu), "lag_rms": float(np.std(r[keep], ddof=1)), "nlag": int(keep.sum()), "n_used": int(y.size),
    }


def align(ctd, unit, ch="t1", temp="t1", t0=None, params=None):
    """Window lags and the clock/height fit of one unit.

    Parameters
    ----------
    ctd : xr.Dataset
        24 Hz CTD (`time`, `p`, `temp`).
    unit : xr.Dataset
        `minnow.load.read_unit` output (fitted SOM time).
    ch : str
        FP07 channel to correlate. RR2610 used t1.

    Returns
    -------
    dict
        `fit_lags` output plus `lagtab`.
    """
    params = params or AlignParams()
    prep = prepare_ctd(ctd, temp, params)
    t0 = prep["tc"][0] if t0 is None else t0
    lagtab = window_lags(prep, seconds(unit.time.values), unit[ch].values, t0, params)
    dp = prep["dp"]
    Wd = float(np.nanmedian(dp[dp > params.w_min]))
    Wu = float(np.nanmedian(-dp[dp < -params.w_min]))
    out = fit_lags(lagtab, Wd, Wu, t0, params)
    out["lagtab"] = lagtab
    return out


def ctd_clock(unit_time, fit):
    """Minnow sample times (datetime64, SOM clock) on the CTD clock: t - (c0 + drift (t - t0))."""
    t = seconds(unit_time)
    tc = t - (fit["c0"] + fit["drift"] * (t - fit["t0"]) / 86400)
    return np.round(tc * 1e9).astype("int64").astype("datetime64[ns]")
