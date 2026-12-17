"""Minnow chi product: QC, thermistor pair per unit, clean (leading) unit, grids.

Port of `minnow_chi_product_RR2610.m:37-135` (Matthew Alford, RR2610). Input is
the per-segment table of `modfish.minnow.chi.unit_segments` for every unit,
with a `unit` column added (any label: 1, 2 or "minnow1", ...). Steps:

1. `segment_qc`: low-SNR rows (flag bit 4), eps_chi and K_T from the product
   gradients (`N2_<grad>`, `dTdz_<grad>`, 40 m fits), flag bit 16 from those
   gradients, and `qc` (no excluded flag bit, `Wmin >= w_min`, finite chi).
2. `unit_pairs`: both thermistors of a unit combined per segment, geometric
   mean where both pass QC, else the one that passes.
3. `clean`: per direction the unit that leads the rosette (ahead of its wake).
4. `grid`: per cast on a depth grid and on height above bottom.

`ProductParams.rr2610()` reproduces the Matlab product. `ProductParams.default()`
keeps chi_obs of low-SNR segments without the 1e-13 floor, drops a thermistor
whose cutoff alone reaches the frequency cap (finding 9 in
`minnow_validation_notes.md`), flags pairs that disagree, and grids geometric
means of positive values.
"""

import dataclasses
import json

import numpy as np
import pandas as pd
import xarray as xr

from modfish.minnow.chi import FLAG_GRAD, FLAG_LOWSNR, FLAG_SPIKE

FLAG_CAP = 128  # unit row: one thermistor had f(kc) >= f_cap while its partner did not; it was dropped
FLAG_PAIR = 256  # unit row: the two thermistors' chi differ by more than pair_ratio (diagnostic only)

_SENSORS = {1: 1, 2: 2, "t1": 1, "t2": 2}  # unit_segments writes 1, 2; madcruise segment files "t1", "t2"


@dataclasses.dataclass
class ProductParams:
    """Product settings. Defaults are the RR2610 values.

    Parameters
    ----------
    lowsnr : str
        Low-SNR segments (flag bit 4). "floor": chi = max(chi_obs, chi_floor),
        as in Matlab. "keep": chi = chi_obs, which can be zero or negative.
    chi_floor : float
        K^2/s, floor for "floor".
    w_min : float or dict
        m/s, QC needs `Wmin >= w_min`. A dict maps unit -> threshold.
    qc_flags : int
        Flag bits that fail QC.
    grad : str or None
        The product gradients are columns `N2_<grad>`, `dTdz_<grad>`. None
        uses `N2`, `dTdz` as they are.
    gamma : float
        Mixing efficiency: eps_chi = N2 chi / (2 gamma dTdz^2).
    grad_min, n2_min : float
        K/m, s^-2: below either, flag bit 16 and eps_chi NaN.
    kt_dtdz_min : float
        K/m: K_T = chi / (2 dTdz^2) is NaN below it.
    cap_test : bool
        Drop a thermistor with f(kc) >= f_cap when its partner passes QC
        below the cap. Sets FLAG_CAP on the unit row.
    f_cap : float
        Hz, f(kc) = kc max(abs(W), U_min).
    U_min : float
        m/s, speed floor of the chi computation.
    pair_ratio : float or None
        Set FLAG_PAIR where both thermistors pass with positive chi that
        differ by more than this factor. Excludes nothing.
    grid_stat : str
        "mean" (Matlab) or "geomean" of the positive values in a bin.
    epsB_kc_frac, epsB_kB_max : float
        The Batchelor fit `eps_B` of a thermistor counts where
        kc >= epsB_kc_frac kB_fit and kB_fit < epsB_kB_max cpm (Matlab
        `epsB_ok`, the fit resolved the roll-off and is below the top of the
        kB grid).
    carry : tuple of str
        Columns copied to the unit rows when present.
    """

    lowsnr: str = "floor"
    chi_floor: float = 1e-13
    w_min: float | dict = 0.5
    qc_flags: int = FLAG_SPIKE
    grad: str | None = "fit40"
    gamma: float = 0.2
    grad_min: float = 2e-5
    n2_min: float = 1e-8
    kt_dtdz_min: float = 1e-4
    cap_test: bool = False
    f_cap: float = 100.0
    U_min: float = 0.2
    pair_ratio: float | None = None
    grid_stat: str = "mean"
    epsB_kc_frac: float = 0.5
    epsB_kB_max: float = 590.0
    carry: tuple = ("phM2", "hbbl", "T")

    def __post_init__(self):
        if self.lowsnr not in ("floor", "keep"):
            raise ValueError(f"lowsnr {self.lowsnr!r}: use 'floor' or 'keep'")
        if self.grid_stat not in ("mean", "geomean"):
            raise ValueError(f"grid_stat {self.grid_stat!r}: use 'mean' or 'geomean'")

    @classmethod
    def rr2610(cls):
        """Settings of `minnow_chi_product_RR2610.m`."""
        return cls()

    @classmethod
    def default(cls):
        """modfish defaults (decided 2026-12-17, `minnow_validation_notes.md`)."""
        return cls(lowsnr="keep", cap_test=True, pair_ratio=10.0, grid_stat="geomean")


def _w_min(unit, p):
    if isinstance(p.w_min, dict):
        missing = sorted(set(unit) - set(p.w_min), key=str)
        if missing:
            raise ValueError(f"w_min has no threshold for units {missing}")
        return unit.map(p.w_min).to_numpy(dtype=float)
    return np.full(len(unit), float(p.w_min))


def segment_qc(seg, params=None):
    """Per thermistor and segment: product chi, eps_chi, K_T, flag bit 16, `lowsnr` and `qc`.

    `N2`, `dTdz` become the product gradients (see `ProductParams.grad`).
    """
    p = params or ProductParams.rr2610()
    s = seg.copy()
    if p.grad is not None:
        s["N2"], s["dTdz"] = s[f"N2_{p.grad}"], s[f"dTdz_{p.grad}"]
    flag = s["flag"].to_numpy().astype(np.int64)
    s["lowsnr"] = (flag & FLAG_LOWSNR) > 0
    chi = s["chi"].to_numpy(dtype=float).copy()
    obs = s["chi_obs"].to_numpy(dtype=float)
    lo = s["lowsnr"].to_numpy()
    chi[lo] = np.fmax(obs[lo], p.chi_floor) if p.lowsnr == "floor" else obs[lo]  # fmax: Matlab max skips NaN
    s["chi"] = chi
    N2, dT = s["N2"].to_numpy(dtype=float), s["dTdz"].to_numpy(dtype=float)
    weak = ~((dT >= p.grad_min) & (N2 >= p.n2_min))
    s["flag"] = (flag & ~FLAG_GRAD) | (FLAG_GRAD * weak)
    with np.errstate(divide="ignore", invalid="ignore"):
        s["eps_chi"] = np.where(weak, np.nan, N2 * chi / (2 * p.gamma * dT**2))
        s["K_T"] = np.where(dT >= p.kt_dtdz_min, chi / (2 * dT**2), np.nan)
    if "eps_B" in s and "kB_fit" in s:
        kB = s["kB_fit"].to_numpy(dtype=float)
        s["epsB_ok"] = (s["kc"].to_numpy(dtype=float) >= p.epsB_kc_frac * kB) & (kB < p.epsB_kB_max)
    wmin = s["Wmin"].to_numpy(dtype=float)
    s["qc"] = ((s["flag"].to_numpy() & p.qc_flags) == 0) & (wmin >= _w_min(s["unit"], p)) & np.isfinite(chi)
    return s


def unit_pairs(s, params=None):
    """Thermistor pair combined per unit and segment (`segment_qc` output in).

    Thermistors are paired on `time` (and `seg_start` when present), so tables of
    several files can be concatenated. `sensor` is 1, 2 or "t1", "t2". A unit
    with only one thermistor in the table gets that one. `chi` is the
    geometric mean where both pass QC with positive chi, their arithmetic mean
    where both pass and one is not positive ("keep" low-SNR rows), else the
    chi of the one that passes. `nsens` counts the thermistors used. With
    `eps_B` in the table, the unit `eps_B` is the geometric mean of the
    resolved Batchelor fits (`epsB_ok`) of the thermistors that pass QC.
    """
    p = params or ProductParams.rr2610()
    sensor = s["sensor"].map(_SENSORS)
    if sensor.isna().any():
        bad = sorted(set(s["sensor"][sensor.isna()].astype(str)))
        raise ValueError(f"sensor labels {bad}: use 1, 2 or 't1', 't2'")
    key = ["time", "seg_start"] if "seg_start" in s else ["time"]
    base = ["z", "hab", "W", "Wmin", "dirn", "cast", "N2", "dTdz", *[c for c in p.carry if c in s]]
    base = list(dict.fromkeys(c for c in base if c in s))
    out = []
    for u, su in s.assign(sensor=sensor).groupby("unit", sort=True):
        a = su[su.sensor == 1].set_index(key)
        b = su[su.sensor == 2].set_index(key)
        for x in (a, b):
            if x.index.has_duplicates:
                raise ValueError(f"unit {u}: repeated {'/'.join(key)} for one thermistor")
        idx = a.index.union(b.index)
        a, b = a.reindex(idx), b.reindex(idx)
        R = a[base].combine_first(b[base]).reset_index()
        qa, qb = a.qc.fillna(False).to_numpy(bool), b.qc.fillna(False).to_numpy(bool)
        ca, cb = a.chi.to_numpy(float), b.chi.to_numpy(float)
        cap = np.zeros(len(idx), bool)
        if p.cap_test:
            fa = a.kc.to_numpy(float) * np.maximum(np.abs(a.W.to_numpy(float)), p.U_min)
            fb = b.kc.to_numpy(float) * np.maximum(np.abs(b.W.to_numpy(float)), p.U_min)
            da = qa & qb & (fa >= p.f_cap) & (fb < p.f_cap)
            db = qa & qb & (fb >= p.f_cap) & (fa < p.f_cap)
            qa, qb, cap = qa & ~da, qb & ~db, da | db
        both, oa, ob = qa & qb, qa & ~qb, ~qa & qb
        pos = (ca > 0) & (cb > 0)
        c = np.full(len(idx), np.nan)
        with np.errstate(invalid="ignore"):
            c[both & pos] = np.sqrt(ca[both & pos] * cb[both & pos])
        c[both & ~pos] = (ca[both & ~pos] + cb[both & ~pos]) / 2
        c[oa], c[ob] = ca[oa], cb[ob]
        nsens = qa.astype(np.uint8) + qb.astype(np.uint8)
        la, lb = a.lowsnr.fillna(False).to_numpy(bool), b.lowsnr.fillna(False).to_numpy(bool)
        flag = a.flag.fillna(0).to_numpy(np.int64) | b.flag.fillna(0).to_numpy(np.int64) | (FLAG_CAP * cap)
        if p.pair_ratio is not None:
            with np.errstate(divide="ignore", invalid="ignore"):
                big = both & pos & (np.abs(np.log10(ca / cb)) > np.log10(p.pair_ratio))
            flag = flag | (FLAG_PAIR * big)
        N2, dT = R.N2.to_numpy(float), R.dTdz.to_numpy(float)
        weak = ~((dT >= p.grad_min) & (N2 >= p.n2_min))
        with np.errstate(divide="ignore", invalid="ignore"):
            eps = np.where(weak | (nsens == 0), np.nan, N2 * c / (2 * p.gamma * dT**2))
            K_T = np.where(dT >= p.kt_dtdz_min, c / (2 * dT**2), np.nan)
        if "epsB_ok" in s:
            R["eps_B"] = _pair_eps_B(a, b, qa, qb)
        R = R.assign(unit=u, chi=c, eps_chi=eps, K_T=K_T, nsens=nsens,
                     lowsnr=(la | ~qa) & (lb | ~qb) & (nsens > 0),
                     chi_t1=ca, chi_t2=cb, qc_t1=qa, qc_t2=qb, flag=flag)
        out.append(R)
    return pd.concat(out, ignore_index=True)


def _pair_eps_B(a, b, qa, qb):
    """Geometric mean of the resolved, positive Batchelor-fit eps of the thermistors that pass QC."""
    ea, eb = a.eps_B.to_numpy(float), b.eps_B.to_numpy(float)
    with np.errstate(invalid="ignore"):
        ua = qa & a.epsB_ok.fillna(False).to_numpy(bool) & (ea > 0)
        ub = qb & b.epsB_ok.fillna(False).to_numpy(bool) & (eb > 0)
    e = np.full(ea.size, np.nan)
    both = ua & ub
    e[both] = np.sqrt(ea[both] * eb[both])
    e[ua & ~ub], e[ub & ~ua] = ea[ua & ~ub], eb[ub & ~ua]
    return e


def clean(units, leading):
    """Rows of the unit that leads in each segment's direction.

    `leading` maps unit -> direction (+1 down, -1 up) in which it leads.
    """
    return units[units.dirn.to_numpy() == units.unit.map(leading).to_numpy()].reset_index(drop=True)


def grid(rows, coord, centers, casts, params=None, variables=None):
    """Bin unit rows per cast on a uniform grid of `coord` ("z" or "hab").

    A segment goes to the bin whose centre is nearest (Matlab `round`). Each
    variable averages its own finite values (`grid_stat`: arithmetic mean, or
    geometric mean of the positive ones). `n` counts segments with finite
    chi, `lowsnr_share` the low-SNR share among them. Default `variables`:
    chi, eps_chi, K_T and eps_B when the rows have it.
    """
    p = params or ProductParams.rr2610()
    if variables is None:
        variables = [v for v in ("chi", "eps_chi", "K_T", "eps_B") if v in rows]
    dim = "depth" if coord == "z" else coord
    centers = np.asarray(centers, dtype=float)
    casts = np.asarray(casts)
    nz, nc = centers.size, casts.size
    dz = centers[1] - centers[0]
    iz = np.floor((rows[coord].to_numpy(float) - centers[0]) / dz + 0.5)
    ic = pd.Index(casts).get_indexer(rows["cast"].to_numpy())
    inside = np.isfinite(iz) & (iz >= 0) & (iz < nz) & (ic >= 0)
    flat = np.where(inside, np.nan_to_num(iz).astype(np.int64) * nc + ic, -1)

    def acc(w, keep):
        return np.bincount(flat[keep], weights=w[keep], minlength=nz * nc).reshape(nz, nc)

    data = {}
    for v in variables:
        x = rows[v].to_numpy(float)
        keep = inside & np.isfinite(x)
        if p.grid_stat == "geomean":
            keep &= x > 0
            with np.errstate(divide="ignore", invalid="ignore"):
                x = np.log10(x)
        n = acc(np.ones(x.size), keep)
        with np.errstate(divide="ignore", invalid="ignore"):
            m = acc(x, keep) / n
        data[v] = ((dim, "cast"), 10**m if p.grid_stat == "geomean" else m)
    fin = inside & np.isfinite(rows["chi"].to_numpy(float))
    n = acc(np.ones(len(rows)), fin)
    with np.errstate(divide="ignore", invalid="ignore"):
        share = acc(rows["lowsnr"].to_numpy(float), fin) / n
    data["n"] = ((dim, "cast"), n.astype(np.int64))
    data["lowsnr_share"] = ((dim, "cast"), share)
    return xr.Dataset(data, coords={dim: centers, "cast": casts}).assign_attrs(grid_stat=p.grid_stat)


@dataclasses.dataclass
class Product:
    """Tables (`seg`, `units`, `clean`) and grids (`z` on depth, `hab`) of one product run.

    Grids hold the clean unit's chi, eps_chi, K_T, n, lowsnr_share and, with a
    trailing `unit` dimension, every unit in all directions (`<name>_unit`).
    """

    seg: pd.DataFrame
    units: pd.DataFrame
    clean: pd.DataFrame
    z: xr.Dataset
    hab: xr.Dataset
    params: ProductParams

    def to_netcdf(self, prefix):
        """Write `<prefix>_seg.nc`, `_units.nc`, `_clean.nc`, `_grid_z.nc`, `_grid_hab.nc`."""
        attrs = {"product_params": json.dumps(dataclasses.asdict(self.params), default=str)}
        for name in ("seg", "units", "clean"):
            df = getattr(self, name).reset_index(drop=True)
            df = df.astype({c: "int8" for c in df.columns if df[c].dtype == bool})
            ds = xr.Dataset.from_dataframe(df.rename_axis("row")).assign_attrs(attrs)
            ds.to_netcdf(f"{prefix}_{name}.nc")
        self.z.assign_attrs(attrs).to_netcdf(f"{prefix}_grid_z.nc")
        self.hab.assign_attrs(attrs).to_netcdf(f"{prefix}_grid_hab.nc")


def _grids(units, cl, coord, centers, casts, p):
    g = grid(cl, coord, centers, casts, p)
    us = sorted(units.unit.unique())
    per = xr.concat([grid(units[units.unit == u], coord, centers, casts, p) for u in us], dim="unit")
    per = per.assign_coords(unit=us).transpose(..., "unit")
    return g.merge(per.rename({v: f"{v}_unit" for v in per.data_vars}))


def product(seg, leading, depth, hab=None, casts=None, params=None):
    """Run the product on a segment table of all units.

    Parameters
    ----------
    seg : pandas.DataFrame
        `chi.unit_segments` rows of every unit with a `unit` column.
    leading : dict
        Unit -> direction (+1 down, -1 up) in which it leads the rosette.
    depth : array
        m, uniform depth grid (bin centres).
    hab : array, optional
        m, uniform height-above-bottom grid. Default 0, 1, ..., 400.
    casts : array, optional
        Cast labels of the grid columns. Default the casts in `seg`.
    """
    p = params or ProductParams.rr2610()
    hab = np.arange(0.0, 401.0) if hab is None else hab
    casts = np.unique(seg["cast"]) if casts is None else np.asarray(casts)
    s = segment_qc(seg, p)
    u = unit_pairs(s, p)
    cl = clean(u, leading)
    return Product(s, u, cl, _grids(u, cl, "z", depth, casts, p), _grids(u, cl, "hab", hab, casts, p), p)
