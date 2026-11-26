"""Record noise spectrum of one FP07 thermistor.

`minnow_chi_RR2610.m` takes the 5th percentile of all segment spectra as the
noise and subtracts it as if it were the mean (finding 1 in
`minnow_validation_notes.md`). A Welch bin at true level N is distributed as
N chi^2_nu / nu, so its q-th percentile is N chi2.ppf(q, nu) / nu. Where the
spectra are pure noise the mean follows as `p_q * nu / chi2.ppf(q, nu)`, with
nu measured from the spread (median / p_q) of the same bins. For three
periodic-Hann pieces at 50 % overlap nu is near 5.9 (RR2610: 5.94-5.95).
`modfish.chi.spectra.welch_dof` assumes a Hamming window and does not apply.

Below the pure-noise band the percentile still holds ocean signal and the
scaled percentile over-subtracts. There the noise is the smaller of the scaled
percentile and an alternative estimate:

- "diff": the (t1 - t2)/sqrt(2) spectrum averaged over the quietest segments
  (the README's second estimator), rescaled to this thermistor's level in the
  pure-noise band;
- "shape": the count-noise shape, first difference of white noise through
  the SOM ADC filter, 4 sin^2(pi f / fs) sinc^8(f / fs), fitted to the
  pure-noise band. RR2610 quiet-segment t1 - t2 spectra follow it within
  0.76-1.05 from 8 to 140 Hz and lie 1.3-12x above it below 5 Hz.
"""

import dataclasses

import numpy as np
from scipy.optimize import brentq
from scipy.stats import chi2

from modfish.chi.response import antialias
from modfish.minnow.spectra import noise_percentile


@dataclasses.dataclass(frozen=True)
class RecordNoise:
    """Noise spectrum of one thermistor record, frequency domain, uncorrected.

    Attributes
    ----------
    n : ndarray
        K^2 s^-2 / Hz, noise subtracted from the segment spectra.
    method : str
        "p5", "mean", "mean+diff" or "mean+shape".
    nu : float
        Degrees of freedom per bin used for the scaling (NaN for "p5").
    scale : float
        Mean / q-th percentile of chi^2_nu / nu.
    p_q : ndarray
        The raw percentile spectrum.
    alt : ndarray or None
        The low-f alternative before the min rule.
    """

    n: np.ndarray
    method: str
    nu: float
    scale: float
    p_q: np.ndarray
    alt: np.ndarray | None = None


def quantile_scale(nu, q=5.0):
    """Mean over the q-th percentile of chi^2_nu / nu."""
    return nu / chi2.ppf(q / 100, nu)


def nu_from_spread(Phi, f, band=(60.0, 140.0), q=5.0):
    """Degrees of freedom per bin from median / p_q of the pure-noise bins.

    Parameters
    ----------
    Phi : array (nf, nseg)
        Segment spectra.
    f : array
        Hz.
    band : tuple
        Hz, bins taken as pure noise.
    """
    Phi = np.asarray(Phi, dtype=float)
    b = (f >= band[0]) & (f <= band[1])
    r = np.median(np.median(Phi[b], axis=1) / np.percentile(Phi[b], q, axis=1, method="hazen"))

    def g(nu):
        return chi2.median(nu) / chi2.ppf(q / 100, nu) - r

    lo, hi = 0.5, 500.0
    if not (g(lo) > 0 > g(hi)):
        raise ValueError(f"median/p{q:g} = {r:.3f} outside the chi-square range; band {band} Hz is not pure noise")
    return float(brentq(g, lo, hi, xtol=1e-4))


def count_noise_shape(f, fs):
    """Shape of white count noise in the dT/dt spectrum: first difference and SOM ADC filter."""
    f = np.asarray(f, dtype=float)
    return 4 * np.sin(np.pi * f / fs) ** 2 * antialias(f, fs, "som_sinc4")


def difference_noise(diff, Phi, other=None, f=None, quiet_band=(2.0, 20.0), quiet_q=5.0):
    """Mean (t1 - t2)/sqrt(2) spectrum over the quietest segments.

    Quiet: band power of `Phi` (+ `other`) in `quiet_band` Hz at or below its
    `quiet_q` percentile.
    """
    Phi = np.asarray(Phi, dtype=float)
    b = (f >= quiet_band[0]) & (f <= quiet_band[1])
    bp = Phi[b].sum(axis=0)
    if other is not None:
        bp = bp + np.asarray(other, dtype=float)[b].sum(axis=0)
    quiet = bp <= np.percentile(bp, quiet_q)
    return np.asarray(diff, dtype=float)[:, quiet].mean(axis=1)


def record_noise(Phi, f, fs, estimator="mean", q=5.0, band=(60.0, 140.0), nu=None, diff=None, other=None,
                 quiet_band=(2.0, 20.0), quiet_q=5.0, shape="count"):
    """Noise spectrum of one thermistor record.

    Parameters
    ----------
    Phi : array (nf, nseg)
        Segment spectra of this thermistor (`spectra.welch_dtdt`).
    f : array
        Hz.
    fs : float
        Hz.
    estimator : str
        "p5": the q-th percentile (Matlab). "mean": the scaled percentile with
        the min rule below `band`.
    q : float
        Percentile.
    band : tuple
        Hz, pure-noise bins for nu and for fitting the alternatives.
    nu : float, optional
        Fixed degrees of freedom. Default measured from the spread in `band`.
    diff, other : array (nf, nseg), optional
        Spectra of (t1 - t2)/sqrt(2) and of the other thermistor of the unit,
        same segments. With `diff` the alternative is the difference spectrum.
    quiet_band, quiet_q
        Selection of quiet segments for the difference spectrum.
    shape : str or None
        Alternative without `diff`: "count" fits `count_noise_shape`, None
        uses the scaled percentile at every frequency.

    Returns
    -------
    RecordNoise
    """
    Phi = np.asarray(Phi, dtype=float)
    f = np.asarray(f, dtype=float)
    p_q = noise_percentile(Phi, q)
    if estimator == "p5":
        return RecordNoise(n=p_q, method="p5", nu=np.nan, scale=1.0, p_q=p_q)
    if estimator != "mean":
        raise ValueError(f"noise estimator {estimator!r}: use 'p5' or 'mean'")
    nu = nu_from_spread(Phi, f, band, q) if nu is None else float(nu)
    s = quantile_scale(nu, q)
    hi = s * p_q
    b = (f >= band[0]) & (f <= band[1])
    if diff is not None:
        alt = difference_noise(diff, Phi, other, f, quiet_band, quiet_q)
        method = "mean+diff"
    elif shape == "count":
        alt = count_noise_shape(f, fs)
        method = "mean+shape"
    elif shape is None:
        return RecordNoise(n=hi, method="mean", nu=nu, scale=s, p_q=p_q)
    else:
        raise ValueError(f"noise shape {shape!r}: use 'count' or None")
    alt = alt * np.median(hi[b] / alt[b])
    n = hi.copy()
    lo = f < band[0]
    n[lo] = np.minimum(hi[lo], alt[lo])
    return RecordNoise(n=n, method=method, nu=nu, scale=s, p_q=p_q, alt=alt)
