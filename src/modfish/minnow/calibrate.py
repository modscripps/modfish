"""FP07 volts to temperature against the CTD, in situ.

Port of step 4 of `minnow_align_RR2610.m` (Matthew Alford, RR2610). FP07
samples are put on the CTD clock (`align.ctd_clock`), block-averaged onto the
CTD scans and low-passed together with the CTD T. The CTD T is shifted by
`dz/|W|` in time to the water the thermistor saw. A polynomial in the
normalized FP07 signal is fitted where the package moves faster than `w_min`.

RR2610 fitted a quadratic below 2000 dbar, valid because all its analysed data
lie below ~2700 dbar. Madeira profiles span ~6-19 degC over 0-1800 dbar. On
DY203 station B a single cubic over the full range keeps the local slope, which
chi scales with squared, within 1.5 % below 250 dbar (`minnow_validation_notes.md`).
"""

import dataclasses

import numpy as np
import pandas as pd
from scipy.signal import butter

from modfish.minnow import align

BANDS = ((0, 250), (250, 500), (500, 750), (750, 1000), (1000, 1250), (1250, 1500), (1500, 2000),
         (2000, 2500), (2500, 3000), (3000, 6000))


@dataclasses.dataclass
class CalParams:
    """Calibration fit settings.

    Parameters
    ----------
    order : int
        Polynomial order in the normalized signal (x - xc) / xs, xc the median
        and xs the standard deviation of the fitted samples.
    pmin, pmax : float or None
        dbar, pressure range of the fitted samples.
    lowpass : float
        Hz, 2nd-order Butterworth low pass (zero phase) on both signals.
    w_min : float
        dbar/s, minimum |dp/dt| of a fitted scan.
    min_run : int
        Scans, shorter CTD runs with FP07 data are not filtered or fitted.
    """

    order: int = 3
    pmin: float | None = None
    pmax: float | None = None
    lowpass: float = 0.5
    w_min: float = 0.3
    min_run: int = 200

    @classmethod
    def rr2610(cls):
        """`pdeep` of `minnow_align_RR2610.m`: quadratic below 2000 dbar."""
        return cls(order=2, pmin=2000.0)


@dataclasses.dataclass
class Calibration:
    """T = sum c_i ((x - xc) / xs)^i, x the FP07 signal (volts by default)."""

    coef: np.ndarray  # increasing order
    xc: float
    xs: float
    units: str = "V"

    def __call__(self, x):
        return np.polynomial.polynomial.polyval((np.asarray(x, dtype=float) - self.xc) / self.xs, self.coef)

    def slope(self, x):
        """dT/dx at x."""
        d = np.polynomial.polynomial.polyder(self.coef)
        return np.polynomial.polynomial.polyval((np.asarray(x, dtype=float) - self.xc) / self.xs, d) / self.xs

    @classmethod
    def from_matlab(cls, p, xc, xs, full_range=2.5, bipolar=False):
        """A Matlab calibration in counts (`polyval(p, (counts - xc)/xs)`), re-expressed in volts.

        The normalization is affine in x, so the polynomial coefficients carry
        over unchanged when xc and xs are converted to volts.
        """
        if bipolar:
            xc_v = full_range * (xc / 2**23 - 1.0)
            xs_v = full_range * xs / 2**23
        else:
            xc_v = full_range * xc / 2**24
            xs_v = full_range * xs / 2**24
        return cls(coef=np.asarray(p, dtype=float)[::-1].copy(), xc=float(xc_v), xs=float(xs_v))


def matchup(ctd, unit, ch, fit, temp="t1", params=None, prep=None):
    """FP07 signal and CTD T at the thermistor's depth, on the CTD scans.

    Parameters
    ----------
    ctd : xr.Dataset
        24 Hz CTD (`time`, `p`, `temp`).
    unit : xr.Dataset
        `load.read_unit` output.
    ch : str
        FP07 channel.
    fit : dict
        `align.align` or `align.fit_lags` output (c0, drift, t0, dz).
    prep : dict, optional
        `align.prepare_ctd(ctd, temp)` output, reused across channels.

    Returns
    -------
    pandas.DataFrame
        Per CTD scan: `t` (s since 1970), `p`, `dpdt`, `x` (low-passed FP07),
        `T` (low-passed CTD T shifted to the thermistor), `ok` (fit mask
        before the pressure range).
    """
    params = params or CalParams()
    prep = prep or align.prepare_ctd(ctd, temp)
    tc, fc, seg, dpf = prep["tc"], prep["fc"], prep["seg"], prep["dp"]
    x = align.block_average(align.seconds(align.ctd_clock(unit.time.values, fit)), unit[ch].values, tc)
    b, a = butter(2, params.lowpass / (fc / 2))
    xf, Tz = x.copy(), prep["Tf"].copy()
    gap = np.r_[True, np.diff(tc) > 0.2]
    for j in np.split(np.arange(tc.size), np.flatnonzero(gap)[1:]):
        jj = j[np.isfinite(x[j])]  # Matlab: j = seg == s & isfinite(x)
        if jj.size < params.min_run:
            continue
        xf[jj] = align.matlab_filtfilt(b, a, x[jj])
        Tz[jj] = align.matlab_filtfilt(b, a, prep["T"][jj])
    dd = np.nan_to_num(dpf)
    sh = (-np.round(fit["dz"] / np.maximum(np.abs(dd), params.w_min) * fc) * np.sign(dd)).astype(int)
    jj = np.clip(np.arange(tc.size) + sh, 0, tc.size - 1)
    ok = np.isfinite(x) & np.isfinite(prep["T"]) & (np.abs(dpf) > params.w_min) & (seg[jj] == seg)
    return pd.DataFrame({"t": tc, "p": np.asarray(ctd["p"].values, float), "dpdt": dpf,
                         "x": xf, "T": Tz[jj], "ok": ok})


def fit(match, params=None):
    """Fit a `Calibration` to a `matchup` table.

    Returns
    -------
    Calibration
    """
    params = params or CalParams()
    m = _fit_mask(match, params)
    xs = match.x[m].to_numpy()
    xc, sd = float(np.median(xs)), float(np.std(xs, ddof=1))
    c = np.polynomial.polynomial.polyfit((xs - xc) / sd, match["T"][m].to_numpy(), params.order)
    return Calibration(coef=c, xc=xc, xs=sd)


def _fit_mask(match, params):
    m = match.ok.to_numpy().copy()
    if params.pmin is not None:
        m &= match.p.to_numpy() > params.pmin
    if params.pmax is not None:
        m &= match.p.to_numpy() < params.pmax
    return m


def diagnostics(match, cal, bands=BANDS, hour=3600.0):
    """Residuals of a calibration by pressure band and by hour.

    Per band: rms and mean residual, and `chi_factor` = (dT/dx of the
    calibration / slope of a straight line fitted inside the band)^2, the
    factor by which the calibration's gain error scales chi there. A dead or
    intermittent thermistor shows as rms of 0.1-10 degC or as hourly means that
    step by more than the hourly rms (DY203 MINNOW3 t2: +-0.3 degC steps).

    Returns
    -------
    by_band, by_hour : pandas.DataFrame
    """
    ok = match.ok.to_numpy()
    res = match["T"].to_numpy() - cal(match.x.to_numpy())
    p = match.p.to_numpy()
    rows = []
    for a, b in bands:
        m = ok & (p >= a) & (p < b)
        if m.sum() < 500:
            continue
        x = match.x.to_numpy()[m]
        sl = np.polyfit(x, match["T"].to_numpy()[m], 1)[0]
        rows.append({"pmin": a, "pmax": b, "n": int(m.sum()), "rms": float(np.sqrt(np.mean(res[m] ** 2))),
                     "mean": float(res[m].mean()), "chi_factor": float((cal.slope(np.median(x)) / sl) ** 2)})
    h = ((match.t.to_numpy() - match.t.to_numpy()[0]) // hour).astype(int)
    hrows = [{"hour": int(k), "n": int((ok & (h == k)).sum()), "mean": float(res[ok & (h == k)].mean()),
              "rms": float(res[ok & (h == k)].std())} for k in np.unique(h[ok])]
    return pd.DataFrame(rows), pd.DataFrame(hrows)
