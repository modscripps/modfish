import numpy as np
import pandas as pd
import pytest
from modfish.minnow import chi, spectra
from scipy.signal.windows import hann

FS = 325.52


def test_hann_periodic_matches_scipy():
    w = hann(326, sym=False)
    np.testing.assert_allclose(spectra.hann_periodic(326), w / np.sqrt(np.mean(w**2)))


def test_welch_integrates_to_variance():
    rng = np.random.default_rng(0)
    T = np.cumsum(rng.standard_normal(200_000)) * 1e-5  # white dT/dt
    st = np.arange(0, 100_000, 326)
    f, Phi, spike = spectra.welch_dtdt(T, st, FS)
    var = np.var(np.diff(T) * FS)
    assert np.median(Phi.sum(axis=0) * (f[1] - f[0])) == pytest.approx(var, rel=0.05)
    assert not spike.any()


def test_segment_starts_respect_casts_and_phase():
    ts = np.arange(0, 100.0, 1 / FS)
    t0 = np.datetime64("1970-01-01", "ns")
    casts = pd.DataFrame({"tstart": [t0 + np.timedelta64(10, "s"), t0 + np.timedelta64(50, "s")],
                          "tstop": [t0 + np.timedelta64(40, "s"), t0 + np.timedelta64(90, "s")]})
    st, prof = spectra.segment_starts(ts, casts, phase=100)
    assert (st % 326 == 100).all()
    s0, s1 = ts[st], ts[st + 652]
    inside = ((s0 >= 10) & (s1 <= 40)) | ((s0 >= 50) & (s1 <= 90))
    assert inside.all()
    assert prof[0] == -1 and prof[int(20 * FS)] == 0 and prof[int(60 * FS)] == 1


def test_kfrac_limits():
    a = np.sqrt(6 * 5.26)
    assert chi.kfrac(0.0, a) == 0.0
    assert chi.kfrac(1e3, a) == pytest.approx(1.0)


def _kraichnan_case(chi_true=1e-8, kB=150.0, U=0.8, nu=1.6e-6, dTdz=1e-3):
    """Frequency spectrum of a Kraichnan gradient spectrum seen through the instrument response."""
    p = chi.MinnowChiParams.rr2610()
    D, aK = p.D, p.aK
    f = np.arange(164) * FS / 326
    k = f / U
    y = k / kB
    Sk = chi_true / (6 * D) * (aK**2 / kB) * y * np.exp(-aK * y)  # (K/m)^2/cpm, integrates to chi/(6D)
    H = spectra.transfer(f, FS, np.array([U]), p.tau0s[0], p.tau_exp)[:, 0]
    Phi_f = Sk * U * H  # back to frequency, through the response
    eps = (2 * np.pi * kB) ** 4 * nu * D**2
    N2 = eps * 2 * p.gamma * dTdz**2 / chi_true
    return f, Phi_f, U, N2, dTdz, nu, p


def test_segment_chi_recovers_kraichnan():
    f, Phi_f, U, N2, dTdz, nu, p = _kraichnan_case()
    noise = np.full(f.size, Phi_f.max() * 1e-6)
    Phi = np.repeat(Phi_f[:, None] + noise[:, None], 3, axis=1)
    res = chi.segment_chi(Phi, f, FS, np.full(3, U), np.full(3, N2), np.full(3, dTdz), np.full(3, nu), p, noise=noise)
    assert res["chi"][0] == pytest.approx(1e-8, rel=0.05)
    assert res["kB"][0] == pytest.approx(150.0, rel=0.05)
    assert res["F"][0] < 1


def test_nan_background_matlab_vs_default():
    f, Phi_f, U, _N2, dTdz, nu, _ = _kraichnan_case()
    noise = np.full(f.size, Phi_f.max() * 1e-6)
    Phi = (Phi_f + noise)[:, None]
    args = (Phi, f, FS, np.array([U]), np.array([np.nan]), np.array([dTdz]), np.array([nu]))
    p = chi.MinnowChiParams.rr2610()
    mat = chi.segment_chi(*args, p, noise=noise)
    # Matlab max(NaN, 1e-12) = 1e-12: kB collapses to ~12 cpm and F is the Kraichnan fraction for that kB
    kB = (1e-12 / nu / p.D**2) ** 0.25 / (2 * np.pi)
    assert mat["kB"][0] == pytest.approx(kB, rel=1e-9)
    F = chi.kfrac(mat["kc"][0] / kB, p.aK) - chi.kfrac(mat["k1"][0] / kB, p.aK)
    assert mat["F"][0] == pytest.approx(max(F, 0.1), rel=1e-9)
    assert mat["chi"][0] == pytest.approx(mat["chi_obs"][0] / mat["F"][0])
    fixed = chi.segment_chi(*args, chi.MinnowChiParams(matlab_nan_max=False), noise=noise)
    assert fixed["F"][0] == 1.0 and fixed["chi"][0] == pytest.approx(fixed["chi_obs"][0])
    assert fixed["noenv"][0]


def test_background_run10_linear_profile():
    z = np.arange(400.0)
    theta = 10 - 0.01 * z
    SA = np.full_like(z, 35.0)
    CT = theta.copy()
    N2, dT = chi.background_run10(SA[:, None], CT[:, None], theta[:, None])
    assert np.nanmedian(dT) == pytest.approx(0.01, rel=1e-6)
    assert np.nanmedian(N2) > 0
    N2f, dTf = chi.background_fit40(SA[:, None], CT[:, None], theta[:, None], z)
    assert np.nanmedian(dTf) == pytest.approx(0.01, rel=1e-6)
    assert np.nanmedian(N2f) == pytest.approx(np.nanmedian(N2), rel=1e-2)  # sigma3 not exactly linear in theta
