"""Chi per thermistor and segment from FP07 dT/dt spectra.

Port of `minnow_chi_RR2610.m` (Matthew Alford, RR2610). Per segment:

- spectrum corrected for first difference, ADC filter and FP07 response, then
  converted to wavenumber with the package speed U = abs(W) (Taylor);
- cutoff kc: last bin before the first two consecutive bins below
  `snr_cut` x noise, above 2 cpm, capped at `fmax` Hz;
- chi_obs = 6 D sum (Pk - Nk) dk over bins 1..kc (k1 = the 1 Hz bin);
- unresolved variance: the Kraichnan fraction F of the gradient spectrum in
  [k1, kc] with kB from eps (Osborn-Cox), iterated, chi = chi_obs / F;
- a Kraichnan maximum-likelihood kB fit (Ruddick et al. 2000) as a diagnostic.

`MinnowChiParams.rr2610()` reproduces the Matlab result. Departures from it
are switches, logged in `minnow_validation_notes.md`.
"""

import dataclasses

import gsw
import numpy as np
import pandas as pd
from scipy.signal import butter

from modfish.minnow import align, noise as mnoise, spectra

FLAG_SLOW = 1  # Wmin < slow_w anywhere in the segment
FLAG_DECEL = 2  # abs(W) 2-6 s earlier exceeds abs(W) now by > decel_dw
FLAG_LOWSNR = 4  # kc < 3 k1 or chi_obs <= 0
FLAG_F = 8  # F < f_flag
FLAG_GRAD = 16  # abs(dTdz) < grad_min or N2 < n2_min: eps_chi NaN
FLAG_SPIKE = 32  # max abs(dT/dt) > spike_k robust std
FLAG_NOENV = 64  # N2 or dTdz undefined; F not applied (default preset only)


@dataclasses.dataclass
class MinnowChiParams:
    """Segment chi settings. Defaults are the RR2610 values unless noted.

    Parameters
    ----------
    L, step, nw, nov : int
        Samples: segment length, step, Welch piece and overlap.
    tau0s : tuple of float
        s, FP07 tau0 values. The first is the product, the others are the
        sensitivity runs (`chi_tau003`, `chi_tau008`), with the same
        `fp07_model`.
    tau_exp : float
        tau = tau0 U^tau_exp.
    fp07_model : str
        "double" or "single" pole. tau0 belongs to the model it was fitted
        with. `default()` uses the single pole with 4.5 ms fitted on mako2,
        `rr2610()` the double pole with 5 ms of the Matlab code.
    D : float
        m^2/s, thermal diffusivity.
    gamma, q : float
        Mixing efficiency, Kraichnan constant.
    snr_cut, kmin_cut, fmax : float
        kc rules: bins below snr_cut x noise, searched above kmin_cut cpm,
        capped at fmax Hz.
    n_iter, F_min : int, float
        eps-F iterations, floor on F.
    eps_floor : float
        W/kg, floor on eps inside the iteration.
    grad_floor : float
        K/m, floor on dTdz inside the iteration.
    matlab_nan_max : bool
        Matlab `max(NaN, floor)` returns the floor. True reproduces that:
        a NaN N2 or dTdz, or N2 <= 0, puts eps at its floor (kB ~ 12 cpm) and
        F at the Kraichnan fraction for that kB. False: F = 1 there, flag 64.
    grad_for_F : str
        Key of `background` (a dict) whose N2, dTdz enter the F iteration
        and eps_chi: "run10" (Matlab) or "fit40" (the product's gradients).
    F_band : str
        Band of the Kraichnan fraction: "k1_kc" [k1, kc] (Matlab) or "bins"
        [k1 - dk/2, kc + dk/2], the edges of the bins summed into chi_obs.
    noise_estimator : str
        "p5": the `noise_q` percentile of the segment spectra, as in Matlab.
        "mean": that percentile scaled to the mean noise, with the low-f min
        rule (`modfish.minnow.noise.record_noise`).
    noise_domain : str
        "T": noise estimated from the calibrated temperature spectra, one
        spectrum for the record (Matlab). "volts": estimated from the
        thermistor voltage spectra, where count noise is stationary, and
        converted per segment with the calibration slope squared at the
        segment's mean voltage. The FP07 slope dT/dV changes with
        temperature (RR2610 `pdeep`: 36 K/V median, under 18 K/V in 3.9 % of
        segments), so a record-wide temperature noise mixes levels.
    noise_q : float
        Percentile of the segment spectra.
    noise_band : tuple
        Hz, pure-noise bins for nu and the low-f alternatives ("mean").
    noise_nu : float or None
        Fixed degrees of freedom per bin. None measures it in `noise_band`.
    noise_pair : bool
        "mean": use the (t1 - t2)/sqrt(2) spectrum of quiet segments as the
        low-f alternative when both thermistors are processed. Otherwise, or
        with one thermistor, the fitted count-noise shape.
    kB_grid : tuple
        cpm, (min, max, n) log-spaced kB of the MLE fit.
    mle_dof : float
        Degrees of freedom per bin of the MLE fit.
    slow_w, decel_dw, f_flag, grad_min, n2_min, spike_k : float
        Flag thresholds.
    nu_rr2610 : bool
        Viscosity from the Matlab deep-water fit (x 1.02). False:
        `viscosity_seawater` from CTD T, SA, p at the segment (needs SA, p in
        the environment).
    """

    L: int = 653
    step: int = 326
    nw: int = 326
    nov: int = 163
    tau0s: tuple = (0.005, 0.003, 0.008)
    tau_exp: float = -0.32
    fp07_model: str = "double"
    D: float = 1.4e-7
    gamma: float = 0.2
    q: float = 5.26
    snr_cut: float = 3.0
    kmin_cut: float = 2.0
    fmax: float = 130.0
    U_min: float = 0.2
    n_iter: int = 10
    F_min: float = 0.1
    eps_floor: float = 1e-12
    grad_floor: float = 2e-5
    matlab_nan_max: bool = True
    grad_for_F: str = "run10"
    F_band: str = "k1_kc"
    noise_estimator: str = "p5"
    noise_domain: str = "T"
    noise_q: float = 5.0
    noise_band: tuple = (60.0, 140.0)
    noise_nu: float | None = None
    noise_pair: bool = True
    kB_grid: tuple = (5.0, 600.0, 60)
    mle_dof: float = 6.0
    slow_w: float = 0.4
    decel_dw: float = 0.2
    f_flag: float = 0.3
    grad_min: float = 2e-5
    n2_min: float = 1e-8
    spike_k: float = 12.0
    nu_rr2610: bool = True

    @classmethod
    def rr2610(cls):
        """Settings of `minnow_chi_RR2610.m`."""
        return cls()

    @classmethod
    def default(cls):
        """modfish defaults: the RR2610 settings with the review corrections (`minnow_validation_notes.md`)."""
        return cls(noise_estimator="mean", noise_domain="volts", matlab_nan_max=False, grad_for_F="fit40", F_band="bins",
                   nu_rr2610=False, fp07_model="single", tau0s=(0.0045, 0.003, 0.008))

    @property
    def aK(self):
        return np.sqrt(6 * self.q)


def kfrac(y, a):
    """Fraction of the Kraichnan gradient spectrum y exp(-a y) below y."""
    return 1 - np.exp(-a * y) * (1 + a * y)


def environment(ctd, z="z", temp="t1", fc=24.0, ctd_gap=0.2):
    """CTD depth (1 Hz low pass) and W = dz/dt on the CTD scans.

    Parameters
    ----------
    ctd : xr.Dataset
        24 Hz CTD with depth `z` (m, positive down) or `p` and `lat` to
        compute it with gsw.

    Returns
    -------
    dict
        `tc` (s), `zf` (m), `W` (m/s, positive down), `T` (degC), and `SA`,
        `p` when present.
    """
    tc = align.seconds(ctd.time.values)
    if z in ctd:
        zz = np.asarray(ctd[z].values, dtype=float)
    else:
        lat = float(np.nanmedian(ctd["lat"].values)) if "lat" in ctd else 0.0
        zz = -gsw.z_from_p(np.asarray(ctd["p"].values, dtype=float), lat)
    gap = np.r_[True, np.diff(tc) > ctd_gap]
    b, a = butter(4, 1 / (fc / 2))
    zf = zz.copy()
    W = np.full(zz.shape, np.nan)
    for j in np.split(np.arange(tc.size), np.flatnonzero(gap)[1:]):
        if j.size < 100:
            continue
        zj = align._fill_nearest(zz[j])
        zf[j] = align.matlab_filtfilt(b, a, zj)
        W[j] = np.gradient(zf[j]) * fc
    env = {"tc": tc, "zf": zf, "W": W, "T": np.asarray(ctd[temp].values, dtype=float)}
    for k in ("SA", "p"):
        if k in ctd:
            env[k] = np.asarray(ctd[k].values, dtype=float)
    return env


def background_run10(SA, CT, theta, g0=9.81):
    """N2 and dtheta/dz per profile, Matlab `minnow_chi_RR2610.m` (sorted, 11-point running mean).

    Parameters
    ----------
    SA, CT, theta : array (nz, ncast)
        1 m profiles, depth increasing down the first axis.

    Returns
    -------
    N2, dTdz : ndarray (nz, ncast)
        s^-2, K/m (positive warmer above).
    """
    sig3 = gsw.rho(SA, CT, 3000) - 1000
    N2 = np.full(sig3.shape, np.nan)
    dT = np.full(sig3.shape, np.nan)
    for i in range(sig3.shape[1]):
        s, th = sig3[:, i].copy(), theta[:, i].copy()
        ok = np.isfinite(s) & np.isfinite(th)
        if ok.sum() < 20:
            continue
        s[ok] = np.sort(s[ok])
        th[ok] = np.sort(th[ok])[::-1]
        ss = pd.Series(s).rolling(11, center=True, min_periods=1).mean().to_numpy()
        tt = pd.Series(th).rolling(11, center=True, min_periods=1).mean().to_numpy()
        N2[:, i] = g0 / (1000 + ss) * _matlab_gradient(ss)
        dT[:, i] = -_matlab_gradient(tt)
        N2[~ok, i] = np.nan
        dT[~ok, i] = np.nan
    return N2, dT


def background_fit40(SA, CT, theta, depth, half=20.0, min_pts=20, min_ok=50, g0=9.81):
    """N2 and dtheta/dz from 40 m linear fits, `minnow_chi_product_RR2610.m`."""
    sig3 = gsw.rho(SA, CT, 3000) - 1000
    N2 = np.full(sig3.shape, np.nan)
    dT = np.full(sig3.shape, np.nan)
    depth = np.asarray(depth, dtype=float)
    for i in range(sig3.shape[1]):
        s, th = sig3[:, i], theta[:, i]
        ok = np.isfinite(s) & np.isfinite(th)
        if ok.sum() < min_ok:
            continue
        zz, ss, tt = depth[ok], np.sort(s[ok]), np.sort(th[ok])[::-1]
        a1 = np.full(zz.size, np.nan)
        a2 = np.full(zz.size, np.nan)
        for j in range(zz.size):
            q = np.abs(zz - zz[j]) <= half
            if q.sum() < min_pts:
                continue
            a1[j] = np.polyfit(zz[q], ss[q], 1)[0]
            a2[j] = -np.polyfit(zz[q], tt[q], 1)[0]
        N2[ok, i] = g0 / (1000 + ss) * a1
        dT[ok, i] = a2
    return N2, dT


def _matlab_gradient(x):
    """Matlab `gradient` with unit spacing; NaN propagates as in Matlab."""
    g = np.empty_like(x)
    g[1:-1] = (x[2:] - x[:-2]) / 2
    g[0] = x[1] - x[0]
    g[-1] = x[-1] - x[-2]
    return g


def viscosity_rr2610(T):
    """m^2/s, the deep-water fit of `minnow_chi_RR2610.m` (S ~ 34.6, ~3000 dbar)."""
    return 1e-6 * (1.792747 - 0.052126 * T + 0.0005918 * T**2) * 1.02


def viscosity_seawater(T, SA, p):
    """m^2/s, kinematic viscosity 1e-4 (17.91 - 0.5381 t + 0.00694 t^2 + 0.02305 S) / rho.

    Same formula as `ctdchipod.seawater.viscosity`, with S = SA / 1.0047 and
    rho = `gsw.rho_t_exact(SA, t, p)`. T in situ, degC.
    """
    T = np.asarray(T, dtype=float)
    SA = np.asarray(SA, dtype=float)
    return 1e-4 * (17.91 - 0.5381 * T + 0.00694 * T**2 + 0.02305 * SA / 1.0047) / gsw.rho_t_exact(SA, T, p)


def select_background(background, params):
    """(N2, dTdz) for the F iteration: `background[grad_for_F]` from a dict, a tuple as given."""
    if isinstance(background, dict):
        return background[params.grad_for_F]
    return background


def _fmax(a, floor, matlab):
    return np.fmax(a, floor) if matlab else np.maximum(a, floor)


def segment_chi(Phi, f, fs, U, N2, dTdz, nu, params=None, noise=None):
    """Chi and its pieces for every segment of one thermistor.

    Parameters
    ----------
    Phi : array (nf, nseg)
        `spectra.welch_dtdt` output.
    f : array
        Hz.
    U : array (nseg)
        m/s, segment speed (abs W), floored at `U_min`.
    N2, dTdz, nu : array (nseg)
        Background at the segment.
    noise : array (nf) or (nf, nseg), or noise.RecordNoise, optional
        Noise spectrum in the frequency domain, uncorrected, one for all
        segments or one per segment. Default
        `noise.record_noise` of `Phi` with `noise_estimator` (no pair).

    Returns
    -------
    dict of ndarray (nseg)
        chi, chi_obs, var_Tz, var_Tz_lowk, F, kB, k1, kc, kB_fit, eps_B,
        chi_B, chi_tau<...> for the sensitivity tau0 values, lowsnr_test,
        noise (nf).
    """
    p = params or MinnowChiParams.rr2610()
    Phi = np.asarray(Phi, dtype=float)
    nf, nseg = Phi.shape
    if noise is None:
        noise = mnoise.record_noise(Phi, f, fs, p.noise_estimator, p.noise_q, p.noise_band, p.noise_nu)
    noisef = np.asarray(noise.n if isinstance(noise, mnoise.RecordNoise) else noise, dtype=float)
    N2d = noisef if noisef.ndim == 2 else noisef[:, None]
    N2 = np.asarray(N2, dtype=float)
    dTdz = np.asarray(dTdz, dtype=float)
    noenv = ~(np.isfinite(N2) & np.isfinite(dTdz))
    if not p.matlab_nan_max:  # N2 <= 0 has no Osborn-Cox eps either: same as NaN
        with np.errstate(invalid="ignore"):
            noenv |= N2 <= 0
        N2 = np.where(noenv, np.nan, N2)
    U = np.maximum(np.asarray(U, dtype=float), p.U_min)
    kk = f[:, None] / U[None, :]
    D = p.D
    aK = p.aK
    out = {"noise": noisef}
    for it, tau0 in enumerate(p.tau0s):
        H = spectra.transfer(f, fs, U, tau0, p.tau_exp, p.fp07_model)
        Pk = Phi / H / U[None, :]
        Nk = N2d / H / U[None, :]
        if it == 0:
            good = Phi > p.snr_cut * N2d
            bad2 = ~good & np.vstack([~good[1:], np.ones((1, nseg), bool)])
            bad2[f > p.fmax, :] = True
            bad2[kk < p.kmin_cut] = False
            first = np.argmax(bad2, axis=0)  # 0-based first bad bin (0 if none)
            ic = np.maximum(first - 1, 1)  # 0-based last good bin, at least the 1 Hz bin
            kc = kk[ic, np.arange(nseg)]
            k1 = kk[1, :]
            if p.F_band == "bins":
                kFlo, kFhi = k1 / 2, kc + k1 / 2  # bin spacing dk = k1
            elif p.F_band == "k1_kc":
                kFlo, kFhi = k1, kc
            else:
                raise ValueError(f"F_band {p.F_band!r}: use 'k1_kc' or 'bins'")
            msk = (np.arange(nf)[:, None] >= 1) & (np.arange(nf)[:, None] <= ic[None, :])
        dk = f[1] / U
        vobs = np.sum((Pk - Nk) * msk, axis=0) * dk
        chio = 6 * D * vobs
        chi = chio.copy()
        ok = chio > 0
        mx = p.matlab_nan_max
        for _ in range(p.n_iter):
            e = _fmax(N2 * chi / (2 * p.gamma * _fmax(dTdz, p.grad_floor, mx) ** 2), p.eps_floor, mx)
            kB = (e / nu / D**2) ** 0.25 / (2 * np.pi)
            Fr = kfrac(kFhi / kB, aK) - kfrac(kFlo / kB, aK)
            Fr = _fmax(Fr, p.F_min, mx)
            if not mx:
                Fr = np.where(np.isfinite(Fr), Fr, 1.0)
            chi = chio / Fr
        chi[~ok] = np.nan
        if it == 0:
            out.update(chi=chi, chi_obs=chio, var_Tz=vobs, F=Fr, kB=kB, k1=k1, kc=kc)
            out["var_Tz_lowk"] = np.sum((Pk - Nk) * (msk & (kk <= 3)), axis=0) * dk
            out.update(_mle(Pk, Nk, kk, msk, kc, k1, chio, nu, p))
        else:
            out[f"chi_tau{round(tau0 * 1e3):03d}"] = chi
    # kc < 3 k1 on bin indices: kc / k1 = ic exactly, and the float test at kc = 3 k1 is decided by the
    # last bit of U (RR2610: 0.65 % of segments, Matlab flagged 26 % of them)
    out["lowsnr_test"] = (ic < 3) | ~(out["chi_obs"] > 0)
    out["ic"] = ic
    out["noenv"] = noenv
    return out


def _mle(Pk, Nk, kk, msk, kc, k1, chio, nu, p):
    """Kraichnan MLE fit of kB (Ruddick et al. 2000), model + noise."""
    nseg = Pk.shape[1]
    aK, D = p.aK, p.D
    Lk = np.full(nseg, -np.inf)
    kBfit = np.full(nseg, np.nan)
    chiB = np.full(nseg, np.nan)
    for g in np.logspace(np.log10(p.kB_grid[0]), np.log10(p.kB_grid[1]), int(p.kB_grid[2])):
        Fg = kfrac(kc / g, aK) - kfrac(k1 / g, aK)
        cg = np.maximum(chio, 0) / np.maximum(Fg, 1e-3)
        y = kk / g
        Sk = (cg / (6 * D))[None, :] * (aK**2 / g) * y * np.exp(-aK * y)
        mod = Sk + Nk
        with np.errstate(divide="ignore", invalid="ignore"):
            ll = -np.nansum(msk * (np.log(mod) + Pk / mod), axis=0) * p.mle_dof / 2
        b = ll > Lk
        Lk[b] = ll[b]
        kBfit[b] = g
        chiB[b] = cg[b]
    return {"kB_fit": kBfit, "eps_B": (2 * np.pi * kBfit) ** 4 * nu * D**2, "chi_B": chiB}


def flags(Wmin, Wprev, Um, res, N2, dTdz, spike, params=None):
    """Flag bits of `minnow_chi_RR2610.m`, plus 64 for no environment."""
    p = params or MinnowChiParams.rr2610()
    with np.errstate(invalid="ignore"):
        fl = (
            FLAG_SLOW * (Wmin < p.slow_w)
            + FLAG_DECEL * (Wprev - Um > p.decel_dw)
            + FLAG_LOWSNR * res["lowsnr_test"]
            + FLAG_F * (res["F"] < p.f_flag)
            + FLAG_GRAD * ~((np.abs(dTdz) >= p.grad_min) & (N2 >= p.n2_min))
            + FLAG_SPIKE * spike
        )
        if not p.matlab_nan_max:
            fl = fl + FLAG_NOENV * res["noenv"]
    return fl.astype(np.uint8)


def unit_segments(unit, fit, cals, env, casts, background, params=None, depth=None, channels=("t1", "t2"),
                  testmode=None, phase=0, noise=None):
    """Chi table of one unit, every thermistor and segment.

    Parameters
    ----------
    unit : xr.Dataset
        `load.read_unit` output.
    fit : dict
        `align` fit (c0, drift, t0, dz).
    cals : dict
        Channel -> `calibrate.Calibration`.
    env : dict
        `environment` output.
    casts : pandas.DataFrame
        `tstart`, `tstop` (datetime64, CTD clock), `dirn` (+1 down), `hbot`
        (m, bottom depth; NaN if unknown).
    background : tuple (N2, dTdz) or dict of them
        Arrays (nz, ncast) on the depth grid `depth`, columns in `casts` order.
        A dict is keyed by gradient name ("run10", "fit40"): `grad_for_F`
        picks the one for F and eps_chi, and every entry is written to the
        table as `N2_<name>`, `dTdz_<name>`. A tuple is used as given.
    depth : array
        m, depth grid of `background`. Default 0, 1, 2, ... m.
    testmode : int, optional
        Process only this many segments from the middle of the record.
    phase : int
        Segment grid offset, samples (`spectra.segment_starts`).
    noise : dict, optional
        Channel -> noise spectrum (frequency domain, uncorrected) or
        `noise.RecordNoise`. Default `noise.record_noise` of this record's
        segments with `noise_estimator`.

    Returns
    -------
    table : pandas.DataFrame
        One row per segment and thermistor: time (datetime64, CTD clock), z,
        hab, W, Wmin, Wprev, dirn, cast (0-based row of `casts`), sensor,
        chi and pieces, eps_chi, N2, dTdz, nu, T, flag, seg_start.
    info : dict
        `f` (Hz), `fs`, `noise` (channel -> noise spectrum, frequency domain),
        `noise_record` (channel -> `noise.RecordNoise`, when estimated here).
    """
    p = params or MinnowChiParams.rr2610()
    ts = align.seconds(align.ctd_clock(unit.time.values, fit))
    fs = float(unit.attrs["fs"])
    st, prof = spectra.segment_starts(ts, casts, p.L, p.step, phase)
    if testmode:
        mid = st.size // 2
        st = st[mid : mid + testmode]
    half = p.L // 2
    tm = ts[st + half]
    tc, W, zf = env["tc"], env["W"], env["zf"]
    Wm = np.interp(tm, tc, W, left=np.nan, right=np.nan)
    Um = np.abs(Wm)
    Wmin = np.min(np.abs(np.interp(ts[st][:, None] + np.arange(0, 2.0001, 0.25), tc, W)), axis=1)
    Wprev = np.max(np.abs(np.interp(tm[:, None] - np.arange(2, 6.0001, 0.5), tc, W)), axis=1)
    zc = np.interp(tm, tc, zf) - fit["dz"]
    cast = prof[st + half]
    hbot = casts["hbot"].to_numpy(dtype=float) if "hbot" in casts else np.full(len(casts), np.nan)
    hab = hbot[cast] - zc
    dirn = casts["dirn"].to_numpy()[cast]
    N2g, dTg = select_background(background, p)
    depth = np.arange(N2g.shape[0], dtype=float) if depth is None else np.asarray(depth, float)
    zi = np.clip(np.round(zc - depth[0]).astype(int), 0, depth.size - 1)  # Matlab round(zc) + 1 on a 0, 1, 2 grid
    N2 = N2g[zi, cast]
    dTdz = dTg[zi, cast]
    extra = {}
    if isinstance(background, dict):
        for name, (n2, dt) in background.items():
            extra[f"N2_{name}"], extra[f"dTdz_{name}"] = n2[zi, cast], dt[zi, cast]
    Tz = np.interp(tm, tc, env["T"])
    if p.nu_rr2610:
        nu = viscosity_rr2610(Tz)
    else:
        if "SA" not in env or "p" not in env:
            raise ValueError("nu_rr2610=False needs SA and p in the environment (CTD)")
        nu = viscosity_seawater(Tz, np.interp(tm, tc, env["SA"]), np.interp(tm, tc, env["p"]))
    rows, info = [], {"fs": fs, "noise": {}, "noise_record": {}}
    T, Phi, spike = {}, {}, {}
    for ch in channels:
        T[ch] = cals[ch](unit[ch].values)
        f, Phi[ch], spike[ch] = spectra.welch_dtdt(T[ch], st, fs, p.L, p.nw, p.nov, spike_k=p.spike_k)
    if noise is None:
        noise, info["noise_record"] = _record_noises(T, Phi, f, fs, st, p, unit, cals)
    for v, ch in enumerate(channels, start=1):
        res = segment_chi(Phi[ch], f, fs, Um, N2, dTdz, nu, p, noise=noise[ch])
        fl = flags(Wmin, Wprev, Um, res, N2, dTdz, spike[ch], p)
        with np.errstate(divide="ignore", invalid="ignore"):
            eps_chi = N2 * res["chi"] / (2 * p.gamma * dTdz**2)
        eps_chi[((fl & FLAG_GRAD) > 0) | res["noenv"]] = np.nan
        tbl = {
            "time": (np.round(tm * 1e9).astype("int64")).astype("datetime64[ns]"),
            "z": zc, "hab": hab, "W": Wm, "Wmin": Wmin, "Wprev": Wprev, "dirn": dirn, "cast": cast,
            "sensor": v, "eps_chi": eps_chi, "N2": N2, "dTdz": dTdz, "nu": nu, "T": Tz, "flag": fl,
            "seg_start": st, **extra,
        }
        tbl.update({k: val for k, val in res.items() if k not in ("noise", "lowsnr_test", "noenv", "ic")})
        rows.append(pd.DataFrame(tbl))
        info["noise"][ch] = res["noise"] if res["noise"].ndim == 1 else None  # per-segment noise not kept
        info["f"] = f
    return pd.concat(rows, ignore_index=True), info


def _segment_mean(x, st, L):
    c = np.concatenate([[0.0], np.cumsum(np.asarray(x, dtype=float))])
    return (c[st + L] - c[st]) / L


def _record_noises(T, Phi, f, fs, st, p, unit=None, cals=None):
    """Channel -> noise for `segment_chi`, and channel -> `noise.RecordNoise`.

    "T" domain: one temperature spectrum per channel. "volts": the record
    noise of the voltage spectra times the calibration slope squared of each
    segment, (nf, nseg). The t1 - t2 alternative is taken from the
    temperature difference divided by the segment's mean slope squared.
    """
    kw = dict(estimator=p.noise_estimator, q=p.noise_q, band=p.noise_band, nu=p.noise_nu)
    chans = list(T)
    pair = p.noise_estimator == "mean" and p.noise_pair and {"t1", "t2"} <= set(chans)
    other = {"t1": "t2", "t2": "t1"}
    if p.noise_domain == "T":
        if not pair:
            rec = {ch: mnoise.record_noise(Phi[ch], f, fs, **kw) for ch in chans}
        else:
            _, Pd, _ = spectra.welch_dtdt((T["t1"] - T["t2"]) / np.sqrt(2), st, fs, p.L, p.nw, p.nov)
            rec = {ch: mnoise.record_noise(Phi[ch], f, fs, diff=Pd if ch in other else None,
                                           other=Phi[other[ch]] if ch in other else None, **kw) for ch in chans}
        return rec, rec
    if p.noise_domain != "volts":
        raise ValueError(f"noise_domain {p.noise_domain!r}: use 'T' or 'volts'")
    g2, PV = {}, {}
    for ch in chans:
        V = np.asarray(unit[ch].values, dtype=float)
        g2[ch] = cals[ch].slope(_segment_mean(V, st, p.L)) ** 2
        PV[ch] = np.asarray(spectra.welch_dtdt(V, st, fs, p.L, p.nw, p.nov)[1], dtype=float)
    Pd = None
    if pair:
        _, Pd, _ = spectra.welch_dtdt((T["t1"] - T["t2"]) / np.sqrt(2), st, fs, p.L, p.nw, p.nov)
        Pd = np.asarray(Pd, dtype=float) / ((g2["t1"] + g2["t2"]) / 2)[None, :]
    rec = {ch: mnoise.record_noise(PV[ch], f, fs, diff=Pd if (pair and ch in other) else None,
                                   other=PV[other[ch]] if (pair and ch in other) else None, **kw) for ch in chans}
    return {ch: rec[ch].n[:, None] * g2[ch][None, :] for ch in chans}, rec
