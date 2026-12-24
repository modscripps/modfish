"""Alford and Pinkel (2000b) closure, appendix (A2) to (A6), with the
resolved fraction `r` from `modfish.chi.batchelor.BandResponse`."""

import gsw
import numpy as np
import xarray as xr
from scipy.ndimage import uniform_filter1d

from modfish.chi.batchelor import BandResponse
from modfish.chi.config import FLAG_N2, FLAG_RCLIP, FLAG_RRHO, ChiParams
from modfish.utils import sampling_interval


def _interp_at(centers_ns, time_ns, values):
    """Linear interpolation of one CTD variable onto window centers.

    Parameters
    ----------
    centers_ns : numpy.ndarray of int64
        Window center times, nanoseconds since the epoch.
    time_ns : numpy.ndarray of int64
        CTD timestamps, nanoseconds since the epoch, increasing.
    values : array_like
        CTD variable, same length as `time_ns`.

    Returns
    -------
    numpy.ndarray of float
        `values` linearly interpolated at `centers_ns`. NaN outside the
        span of `time_ns`.
    """
    return np.interp(centers_ns, time_ns, np.asarray(values, dtype=float), left=np.nan, right=np.nan)


def stratification(ctd: xr.Dataset, centers, params: ChiParams) -> xr.Dataset:
    r"""n2, Tz, Sz, alpha, beta and Rrho over `closure_window` at `centers`.

    Boxcar means of `p`, `t`, `SP`, `SA`, `CT`, `lat` over the window,
    gradients of the smoothed series against the smoothed pressure,
    interpolated to the window centers. `alpha`, `beta` from gsw at the
    smoothed state.

    The buoyancy frequency is referenced to the local pressure,

    $$ N^2 = g^2 \rho \left( \beta \frac{dS_A}{dP}
    - \alpha \frac{d\Theta}{dP} \right) $$

    with $P$ in Pa, $g$ from `gsw.grav` and $\rho$, $\alpha$, $\beta$ from
    `gsw.rho_alpha_beta` at the smoothed state. `Tz` and `Sz` are converted
    from per dbar to per meter with hydrostatic balance, $dP = \rho g\,dz$,
    $z$ positive down.

    Parameters
    ----------
    ctd : xarray.Dataset
        CTD record on dim `time`, with data variables `p`, `t`, `SP`,
        `SA`, `CT`, `lon`, `lat`.
    centers : numpy.ndarray
        datetime64, window centers at which the gradients and derived
        variables are evaluated.
    params : ChiParams
        Supplies `closure_window` (s).

    Returns
    -------
    xarray.Dataset
        On dim `time` (coordinate `centers`), with data variables `n2`
        (1/s^2), `Tz` (K/m), `Sz` (1/m), `alpha` (1/K), `beta` (kg/g) and
        `Rrho` (dimensionless).
    """
    fs = 1.0 / sampling_interval(ctd["time"].values)
    size = max(int(round(params.closure_window * fs)), 3)
    time_ns = ctd["time"].values.astype("datetime64[ns]").astype("int64")
    centers_ns = np.asarray(centers).astype("datetime64[ns]").astype("int64")

    def smooth(name):
        """Boxcar mean over `size` samples, NaN-aware.

        The values are filtered with NaN replaced by zero and the validity
        mask with the same window; a center whose window is less than half
        valid returns NaN. A plain `uniform_filter1d` spreads one missing
        L1 sample over the whole `closure_window`, costing about 125
        windows of stratification.
        """
        v = ctd[name].values.astype(float)
        ok = np.isfinite(v)
        num = uniform_filter1d(np.where(ok, v, 0.0), size, mode="nearest")
        den = uniform_filter1d(ok.astype(float), size, mode="nearest")
        with np.errstate(divide="ignore", invalid="ignore"):
            mean = num / den
        return np.where(den < 0.5, np.nan, mean)

    ps, ts, SPs = smooth("p"), smooth("t"), smooth("SP")
    SAs, CTs, lats = smooth("SA"), smooth("CT"), smooth("lat")
    dp = np.gradient(ps)
    rho, alpha_ct, beta_ct = gsw.rho_alpha_beta(SAs, CTs, ps)
    grav = gsw.grav(lats, ps)
    dbar_to_pa = 1e4
    dp_dz = rho * grav / dbar_to_pa  # dbar/m, hydrostatic balance
    with np.errstate(divide="ignore", invalid="ignore"):
        n2 = grav * dp_dz * (beta_ct * np.gradient(SAs) - alpha_ct * np.gradient(CTs)) / dp
        Tz = np.gradient(ts) / dp * dp_dz
        Sz = np.gradient(SPs) / dp * dp_dz
    small = np.abs(dp) < 1e-6
    n2[small] = Tz[small] = Sz[small] = np.nan

    p_c = _interp_at(centers_ns, time_ns, ps)
    t_c = _interp_at(centers_ns, time_ns, ts)
    SP_c = _interp_at(centers_ns, time_ns, SPs)
    lon_c = _interp_at(centers_ns, time_ns, ctd["lon"].values.astype(float))
    lat_c = _interp_at(centers_ns, time_ns, ctd["lat"].values.astype(float))
    SA = gsw.SA_from_SP(SP_c, p_c, lon_c, lat_c)
    CT = gsw.CT_from_t(SA, t_c, p_c)
    alpha = gsw.alpha(SA, CT, p_c)
    beta = gsw.beta(SA, CT, p_c)
    Tz_c, Sz_c, n2_c = (_interp_at(centers_ns, time_ns, v) for v in (Tz, Sz, n2))
    with np.errstate(divide="ignore", invalid="ignore"):
        Rrho = alpha * Tz_c / (beta * Sz_c)
    out = xr.Dataset(
        dict(n2=("time", n2_c), Tz=("time", Tz_c), Sz=("time", Sz_c),
             alpha=("time", alpha), beta=("time", beta), Rrho=("time", Rrho)),
        coords=dict(time=np.asarray(centers).astype("datetime64[ns]")))
    out["n2"].attrs = dict(long_name="buoyancy frequency squared", units="1/s^2")
    out["Tz"].attrs = dict(long_name="vertical temperature gradient", units="K/m",
                           note="z positive down")
    out["Sz"].attrs = dict(long_name="vertical practical salinity gradient", units="1/m",
                           note="z positive down")
    out["alpha"].attrs = dict(long_name="thermal expansion coefficient", units="1/K")
    out["beta"].attrs = dict(long_name="haline contraction coefficient", units="kg/g")
    out["Rrho"].attrs = dict(long_name="density ratio alpha Tz / (beta Sz)", units="1")
    return out


def solve_epsilon(chi_pe_hat, spd, fs, table: BandResponse, gamma):
    """Invert `2 gamma eps r(eps) = chi_pe_hat` per window.

    Parameters
    ----------
    chi_pe_hat : array_like
        W/kg, the potential-energy dissipation rate implied by the
        measured chi (`stratification` and `closure`'s `chi_pe`). NaN or
        non-positive entries return NaN.
    spd : array_like
        m/s, fall rate of each window, same shape as `chi_pe_hat`.
    fs : array_like
        Hz, sampling rate of each window's range, same shape.
    table : BandResponse
        Tabulated resolved fraction, evaluated per window with
        `table.r_of(spd, fs)`.
    gamma : float
        Mixing efficiency.

    Returns
    -------
    eps, r : numpy.ndarray
        W/kg and the resolved fraction. In the interior of the table
        (`g[0] < x < g[-1]`), both are log-log interpolated from the
        table and `clipped` is False. Below the table (`x <= g[0]`),
        `eps` is `table.eps_grid[0]` and `r` is the table's own floor
        value `r_of(spd, fs)[0]` (never 1). Above the table (`x >= g[-1]`),
        both are NaN: the closure cannot be inverted there. NaN where the
        input is NaN or not positive.
    clipped : numpy.ndarray of bool
        True where the solve hit an edge of the eps table (below or
        above), so `eps` and/or `r` are pinned or undefined rather than
        interpolated.
    """
    chi_pe_hat = np.asarray(chi_pe_hat, dtype=float)
    spd = np.asarray(spd, dtype=float)
    fs = np.asarray(fs, dtype=float)
    eps = np.full(chi_pe_hat.shape, np.nan)
    r = np.full(chi_pe_hat.shape, np.nan)
    clipped = np.zeros(chi_pe_hat.shape, dtype=bool)
    log_eps = np.log10(table.eps_grid)
    for j in range(chi_pe_hat.size):
        x = chi_pe_hat[j]
        if not (np.isfinite(x) and x > 0 and np.isfinite(spd[j]) and np.isfinite(fs[j])):
            continue
        r_col = table.r_of(spd[j], fs[j])
        g = 2 * gamma * table.eps_grid * r_col
        if x <= g[0]:
            # below the table: hold eps at the floor and r at its own floor value
            eps[j], r[j], clipped[j] = table.eps_grid[0], r_col[0], True
            continue
        if x >= g[-1]:
            # above the table: the closure cannot be inverted, flag it
            clipped[j] = True
            continue
        le = np.interp(np.log10(x), np.log10(g), log_eps)
        eps[j] = 10**le
        r[j] = np.interp(le, log_eps, r_col)
    return eps, r, clipped


def closure(chi, spd, fs, strat: xr.Dataset, params: ChiParams,
            table: BandResponse) -> xr.Dataset:
    """chi_pe, eps_chi, r and chi_tot at every window, with flags 8, 16, 128.

    Parameters
    ----------
    chi : array_like
        K^2/s, measured temperature-variance dissipation per window.
    spd, fs : array_like
        m/s and Hz, fall rate and sampling rate per window, same shape as
        `chi`.
    strat : xarray.Dataset
        `stratification` output on dim `time`, with `n2`, `alpha` and
        `Rrho`; supplies the `time` coordinate of the returned Dataset.
    params : ChiParams
        Supplies `g`, `rrho_factor_max` and `gamma`.
    table : BandResponse
        Passed through to `solve_epsilon`.

    Returns
    -------
    xarray.Dataset
        On dim `time`, with data variables `chi_pe` (W/kg), `eps_chi`
        (W/kg), `r` (dimensionless), `chi_tot` (K^2/s) and `flag`
        (uint8, bits `FLAG_RCLIP` (8), `FLAG_N2` (16) and `FLAG_RRHO`
        (128) only). `FLAG_RCLIP` marks a window where the epsilon solve
        hit an edge of the eps table: below it `r` is held at the
        table's own floor value and `eps_chi` at the eps floor; above it
        `eps_chi`, `r` and `chi_tot` are NaN. `FLAG_N2` marks a finite
        `n2 <= 0` under a finite `chi`, undefined closure; a NaN `n2` gives NaN outputs
        without this bit (`chi_dataset` marks it `FLAG_NOENV`). `FLAG_RRHO` marks a capped
        `(1 + 1/Rrho^2)` factor (Rrho = 0 or the factor above
        `rrho_factor_max`); a NaN `Rrho` instead propagates as NaN
        `chi_pe`, `eps_chi` and `chi_tot` with no flag bit set here
        (`chi_dataset` sets `FLAG_NOENV` for missing environment).

    Notes
    -----
    The prefactor `(g alpha)^2 / n2` follows from the paper's own (A4)
    `J_b = Gamma eps`, (A5) `J_b = chi_pe / 2` and the Osborn-Cox balance
    `K_T = K_rho = chi / (2 Tz^2)` at `N^2 = g alpha Tz`, and carries
    units of W/kg. The printed (A2),
    `chi_pe = (g alpha / rho_0) (chi / N^2) (1 + 1/Rrho^2)`, is not in
    W/kg. It equals the form used here only where `g alpha rho_0 = 1`
    in SI units, i.e. at alpha of about 1e-4 per K. The paper states
    that its (A7) reduces to the Osborn-Cox result (A5) for a perfect
    probe, which the form used here does. The paper uses a constant
    `Rrho = -1`. This implementation uses the in situ `Rrho` from
    `stratification`, capped through `rrho_factor_max`.
    """
    chi = np.asarray(chi, dtype=float)
    n2 = strat["n2"].values
    alpha = strat["alpha"].values
    flag = np.zeros(chi.shape, dtype=np.uint8)
    with np.errstate(divide="ignore", invalid="ignore"):
        factor = 1.0 + 1.0 / strat["Rrho"].values ** 2
    # a NaN Rrho (missing/unknown) stays NaN; only Rrho = 0 (factor = inf)
    # or a finite factor above the cap gets capped and flagged
    capped = np.isinf(factor) | (np.isfinite(factor) & (factor > params.rrho_factor_max))
    factor = np.where(capped, params.rrho_factor_max, factor)
    flag[capped & np.isfinite(chi)] |= FLAG_RRHO
    # only a measured, non-positive n2 is inverted stratification; a NaN n2
    # is missing environment and stays for chi_dataset's FLAG_NOENV
    bad_n2 = np.isfinite(n2) & (n2 <= 0)
    flag[bad_n2 & np.isfinite(chi)] |= FLAG_N2
    with np.errstate(divide="ignore", invalid="ignore"):
        chi_pe = (params.g * alpha) ** 2 * chi / n2 * factor
    chi_pe[bad_n2] = np.nan
    eps, r, clipped = solve_epsilon(chi_pe, spd, fs, table, params.gamma)
    flag[clipped] |= FLAG_RCLIP
    chi_tot = chi / r
    out = xr.Dataset(
        dict(chi_pe=("time", chi_pe), eps_chi=("time", eps), r=("time", r),
             chi_tot=("time", chi_tot), flag=("time", flag)),
        coords=dict(time=strat["time"].values))
    out["chi_pe"].attrs = dict(long_name="measured potential energy dissipation", units="W/kg")
    out["eps_chi"].attrs = dict(long_name="dissipation rate from the chi closure", units="W/kg")
    out["r"].attrs = dict(long_name="resolved fraction of the Batchelor variance", units="1")
    out["chi_tot"].attrs = dict(long_name="chi corrected for the unresolved band", units="K^2/s")
    return out
