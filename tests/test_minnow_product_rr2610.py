"""`minnow.product` in rr2610 mode against `U`, `Clean` and the grids of `minnow_chi_RR2610.mat`.

The input is Matthew Alford's own `Seg` table, so these tests check the port of
`minnow_chi_product_RR2610.m` alone, apart from the chi computation. `Seg` is
stored in single precision, `U` and the grids were computed in double, hence
the 1e-5 tolerances and the agreement fractions where a threshold is met by a
value within single-precision rounding. Needs `MODFISH_RR2610_REF`.
"""

import numpy as np
import pytest
import rr2610_reference as ref

from modfish.minnow import product

P = product.ProductParams.rr2610()
LEADING = {1: 1, 2: -1}  # minnow1 (bottom) leads downcasts, minnow2 (top) upcasts


@pytest.fixture(scope="module")
def run():
    seg = ref.segments()
    s = seg.rename(columns={"N2": "N2_fit40", "dTdz": "dTdz_fit40"}).drop(
        columns=["eps_chi", "K_T", "qc", "lowsnr", "N2_10", "dTdz_10", "eps_chi10"])
    g = ref.grids()
    return product.product(s, LEADING, depth=g.depth.values, hab=g.hab.values, casts=g.cast.values, params=P), g


def _match(mine, theirs):
    m = mine.sort_values(["unit", "time"]).reset_index(drop=True)
    t = theirs.sort_values(["unit", "time"]).reset_index(drop=True)
    assert len(m) == len(t)
    assert (m.time.to_numpy() == t.time.to_numpy()).all() and (m.unit.to_numpy() == t.unit.to_numpy()).all()
    return m, t


@pytest.mark.parametrize("table", ["units", "clean"])
def test_unit_rows(run, table):
    m, t = _match(getattr(run[0], table), getattr(ref, table)())
    assert (m.nsens == t.nsens).mean() > 0.9999
    assert (m.lowsnr == t.lowsnr).mean() > 0.9999
    assert (m.flag == t.flag).mean() > 0.9999
    same = m.nsens == t.nsens
    for v in ("chi", "eps_chi", "K_T", "chi_t1", "chi_t2", "N2", "dTdz"):
        assert (np.isfinite(m[v]) == np.isfinite(t[v]))[same].mean() > 0.9999, v
        ok = same & np.isfinite(m[v]) & np.isfinite(t[v])
        np.testing.assert_allclose(m[v][ok], t[v][ok], rtol=1e-5, err_msg=v)


@pytest.mark.parametrize("name, coord, var, unit", [
    ("chiZ", "z", "chi", None), ("epsZ", "z", "eps_chi", None), ("KZ", "z", "K_T", None),
    ("chiH", "hab", "chi", None), ("epsH", "hab", "eps_chi", None), ("KH", "hab", "K_T", None),
    ("chiHu", "hab", "chi_unit", 1), ("chiHu", "hab", "chi_unit", 2), ("epsZu", "z", "eps_chi_unit", 2),
])
def test_grids(run, name, coord, var, unit):
    p, g = run
    a = getattr(p, coord)[var]
    b = g[name]
    if unit is not None:
        a, b = a.sel(unit=unit), b.sel(unit=unit)
    a, b = a.values, b.values
    assert a.shape == b.shape
    both = np.isfinite(a) & np.isfinite(b)
    assert (np.isfinite(a) == np.isfinite(b)).mean() > 0.9999
    r = np.abs(a[both] / b[both] - 1)
    assert np.quantile(r, 0.999) < 1e-5 and np.median(r) < 1e-6
