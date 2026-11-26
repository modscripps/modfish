import numpy as np
import pytest
from modfish.minnow import noise, spectra

FS = 325.52
NF = 164
F = np.arange(NF) * FS / 326


def _white_T(n, sigma, rng):
    return sigma * rng.standard_normal(n)


def test_quantile_scale_inverts_chi2_quantile():
    rng = np.random.default_rng(1)
    x = rng.chisquare(6.0, 2_000_000) / 6.0
    assert np.mean(x) / np.percentile(x, 5) == pytest.approx(noise.quantile_scale(6.0, 5.0), rel=0.01)


def test_nu_and_mean_level_from_welch_of_white_noise():
    """White T noise through the RR2610 Welch setup (3 Hann pieces, 50 % overlap): nu near 5.9."""
    rng = np.random.default_rng(2)
    sigma = 1e-4
    T = _white_T(3_000_000, sigma, rng)
    st = np.arange(0, T.size - 653, 326)
    f, Phi, _ = spectra.welch_dtdt(T, st, FS)
    Phi = np.asarray(Phi, float)
    nu = noise.nu_from_spread(Phi, f)
    assert 5.5 < nu < 6.3
    est = noise.record_noise(Phi, f, FS, estimator="mean", shape=None)
    truth = 8 * sigma**2 * FS * np.sin(np.pi * f / FS) ** 2  # one-sided PSD of first-differenced white noise, x fs
    band = (f > 5) & (f < 150)
    np.testing.assert_allclose(est.n[band] / truth[band], 1.0, atol=0.06)
    p5 = noise.record_noise(Phi, f, FS, estimator="p5")
    assert np.median(p5.n[band] / truth[band]) == pytest.approx(1 / noise.quantile_scale(nu, 5.0), rel=0.05)


def _synthetic_pair(rng, nseg=4000, nu=6.0):
    """Two thermistors: shared red ocean signal (strong at low f, varying per segment) plus independent noise."""
    shape = noise.count_noise_shape(F, FS)
    N = 1e-6 * shape / shape[(F > 60) & (F < 140)].mean()
    amp = 10 ** rng.uniform(-2, 1, nseg)  # segment-to-segment variability of the signal
    S = 1e-6 * (1.0 / np.maximum(F, 1.0) ** 2)[:, None] * amp[None, :] * 50
    S[F > 40] = 0
    draw = lambda: rng.chisquare(nu, (NF, nseg)) / nu  # noqa: E731
    sig = S * draw()  # shared signal realisation (identical on both)
    P1 = sig + N[:, None] * draw()
    P2 = sig + N[:, None] * draw()
    Pd = N[:, None] * draw()  # (t1 - t2)/sqrt(2): signal cancels, noise level unchanged
    return N, P1, P2, Pd


def test_min_rule_with_difference_spectrum_recovers_low_f_noise():
    rng = np.random.default_rng(3)
    N, P1, P2, Pd = _synthetic_pair(rng)
    est = noise.record_noise(P1, F, FS, estimator="mean", diff=Pd, other=P2)
    assert est.method == "mean+diff"
    band = (F >= 1) & (F < 60)
    np.testing.assert_allclose(est.n[band] / N[band], 1.0, atol=0.15)
    p5s = noise.quantile_scale(est.nu, 5.0) * np.percentile(P1, 5, axis=1)
    assert (est.n <= p5s * (1 + 1e-12)).all()  # never above the scaled percentile
    assert np.median(p5s[(F >= 1) & (F < 10)] / N[(F >= 1) & (F < 10)]) > 3  # p5 alone over-subtracts there


def test_min_rule_falls_back_to_fitted_shape():
    rng = np.random.default_rng(4)
    N, P1, _, _ = _synthetic_pair(rng)
    est = noise.record_noise(P1, F, FS, estimator="mean")
    assert est.method == "mean+shape"
    band = (F >= 1) & (F < 60)
    # where the percentile is pure noise the min rule picks the lower of two estimates, biased low by the
    # percentile scatter (a few % per bin with 4000 segments)
    np.testing.assert_allclose(est.n[band] / N[band], 1.0, atol=0.08)
    assert np.median(est.n[band] / N[band]) == pytest.approx(1.0, abs=0.01)


def test_fixed_nu_and_bad_estimator():
    rng = np.random.default_rng(5)
    _, P1, _, _ = _synthetic_pair(rng)
    est = noise.record_noise(P1, F, FS, estimator="mean", nu=6.0)
    assert est.nu == 6.0
    with pytest.raises(ValueError):
        noise.record_noise(P1, F, FS, estimator="median")
