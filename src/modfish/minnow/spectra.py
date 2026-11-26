"""Segments and dT/dt spectra of the FP07 thermistors.

Port of the segment and spectral part of `minnow_chi_RR2610.m` (Matthew
Alford, RR2610): 2 s segments (653 samples at 325.52 Hz) stepped by 1 s inside
the CTD profiles. dT/dt by first difference, Welch spectrum from three 1 s
periodic-Hann pieces at 50 % overlap, each linearly detrended.
"""

import numpy as np
from scipy.signal import detrend

from modfish.chi.response import antialias


def segment_starts(ts, casts, L=653, step=326, phase=0):
    """Start indices of segments that lie inside one cast.

    Parameters
    ----------
    ts : array
        s, sample times on the CTD clock.
    casts : pandas.DataFrame
        One row per profile with `tstart`, `tstop` (datetime64, CTD clock).
        Later rows win where profiles overlap, as in Matlab.
    L, step : int
        Segment length and step, samples.
    phase : int
        First start, samples. Matlab starts at the first sample of the whole
        record; a record that begins later needs `phase` to land on the same
        grid (`(-n0) % step` for a record starting at global sample n0).

    Returns
    -------
    st : ndarray
        0-based segment starts.
    prof : ndarray
        0-based cast row of every sample, -1 outside every cast.
    """
    prof = np.full(ts.size, -1, dtype=np.int64)
    t0 = _sec(casts.tstart.to_numpy())
    t1 = _sec(casts.tstop.to_numpy())
    for k in range(len(casts)):
        i0 = np.searchsorted(ts, t0[k], side="left")  # ts >= tstart
        i1 = np.searchsorted(ts, t1[k], side="right")  # ts <= tstop
        prof[i0:i1] = k
    st = np.arange(phase % step, ts.size - L, step)
    keep = (prof[st] >= 0) & (prof[st + L - 1] >= 0) & (prof[st] == prof[st + L - 1])
    return st[keep], prof


def _sec(t):
    return (np.asarray(t, dtype="datetime64[ns]") - np.datetime64("1970-01-01", "ns")).astype("int64") * 1e-9


def hann_periodic(n):
    """Matlab `hann(n, 'periodic')`, scaled to unit rms."""
    w = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)
    return w / np.sqrt(np.mean(w**2))


def welch_dtdt(T, st, fs, L=653, nw=326, nov=163, chunk=20000, spike_k=12.0):
    """One-sided PSD of dT/dt per segment, and the spike test.

    Parameters
    ----------
    T : array
        degC, calibrated thermistor record.
    st : array
        0-based segment starts.
    fs : float
        Hz.

    Returns
    -------
    f : ndarray
        Hz, `(0 .. nw/2) fs/nw`.
    Phi : ndarray
        (nf, nseg) float32, K^2 s^-2 / Hz, uncorrected.
    spike : ndarray of bool
        max abs(dT/dt - median) above `spike_k` scaled MADs of the segment.
    """
    nf = nw // 2 + 1
    f = np.arange(nf) * fs / nw
    hw = hann_periodic(nw)
    npieces = (L - 1 - nw) // nov + 1
    Phi = np.zeros((nf, st.size), dtype=np.float32)
    spike = np.zeros(st.size, dtype=bool)
    idx = np.arange(L)
    for c0 in range(0, st.size, chunk):
        jj = slice(c0, min(st.size, c0 + chunk))
        X = T[st[jj, None] + idx]  # n x L
        dX = np.diff(X, axis=1) * fs
        med = np.median(dX, axis=1, keepdims=True)
        r = 1.4826 * np.median(np.abs(dX - med), axis=1)
        spike[jj] = np.max(np.abs(dX - med), axis=1) > spike_k * r
        pw = np.zeros((dX.shape[0], nf))
        for p in range(npieces):
            y = detrend(dX[:, p * nov : p * nov + nw], axis=1, type="linear")
            pw += np.abs(np.fft.rfft(y * hw, axis=1)) ** 2
        pw = pw / npieces / (fs * nw)
        pw[:, 1:-1] *= 2
        Phi[:, jj] = pw.T.astype(np.float32)
    return f, Phi, spike


def noise_percentile(Phi, q=5.0):
    """Per-frequency percentile over segments, Matlab `prctile` (Hazen positions)."""
    return np.percentile(np.asarray(Phi, dtype=float), q, axis=1, method="hazen")


def transfer(f, fs, U, tau0=0.005, tau_exp=-0.32, fp07_model="double"):
    """Power transfer of first difference, SOM ADC filter and FP07, (nf, nseg).

    First difference sinc^2(f/fs), ADC sinc^8(f/fs) (`modfish.chi.response.antialias("som_sinc4")`),
    FP07 with tau = tau0 U^tau_exp: double pole (1 + (2 pi f tau)^2)^-2 or
    single pole (1 + (2 pi f tau)^2)^-1.
    """
    f = np.asarray(f, dtype=float)[:, None]
    tau = tau0 * np.asarray(U, dtype=float)[None, :] ** tau_exp
    base = 1 + (2 * np.pi * f * tau) ** 2
    hf = base**-2 if fp07_model == "double" else base**-1
    return np.sinc(f / fs) ** 2 * antialias(f, fs, "som_sinc4") * hf
