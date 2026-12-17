"""`minnow.product` rules on small synthetic segment tables."""

import numpy as np
import pandas as pd
import pytest

from modfish.minnow import product
from modfish.minnow.chi import FLAG_LOWSNR, FLAG_SPIKE

R = product.ProductParams.rr2610()
D = product.ProductParams.default()


def _seg(chi1, chi2, unit=1, dirn=1, W=0.8, kc1=10.0, kc2=10.0, flag1=0, flag2=0, chi_obs1=None, chi_obs2=None,
         Wmin=0.8, z=None, hab=None, cast=1, N2=1e-6, dTdz=1e-3):
    """Rows of one unit, both thermistors, one per value of chi1/chi2."""
    chi1, chi2 = np.atleast_1d(np.asarray(chi1, float)), np.atleast_1d(np.asarray(chi2, float))
    n = chi1.size
    z = np.arange(n, dtype=float) + 100 if z is None else np.broadcast_to(z, n)
    hab = np.arange(n, dtype=float) + 10 if hab is None else np.broadcast_to(hab, n)
    base = {
        "unit": unit, "seg_start": np.arange(n) * 326, "time": np.datetime64("2026-12-01") + np.arange(n) * 10**9,
        "z": z, "hab": hab, "W": W * dirn, "Wmin": Wmin, "dirn": dirn, "cast": cast,
        "N2_fit40": N2, "dTdz_fit40": dTdz,
    }
    rows = []
    for s, c, co, kc, fl in ((1, chi1, chi_obs1, kc1, flag1), (2, chi2, chi_obs2, kc2, flag2)):
        rows.append(pd.DataFrame({**base, "sensor": s, "chi": c, "chi_obs": c if co is None else co, "kc": kc,
                                  "flag": fl}))
    return pd.concat(rows, ignore_index=True)


def test_lowsnr_floored_in_rr2610_kept_in_default():
    s = _seg([np.nan], [1e-9], flag1=FLAG_LOWSNR, chi_obs1=[-2e-12])
    r = product.segment_qc(s, R)
    d = product.segment_qc(s, D)
    assert r.chi[r.sensor == 1].item() == 1e-13
    assert d.chi[d.sensor == 1].item() == -2e-12
    assert r.lowsnr[r.sensor == 1].item() and d.lowsnr[d.sensor == 1].item()


def test_qc_drops_spike_and_slow_segments():
    s = _seg([1e-9, 1e-9, 1e-9], [1e-9, 1e-9, 1e-9], flag1=[0, FLAG_SPIKE, 0], Wmin=[0.8, 0.8, 0.4])
    q = product.segment_qc(s, R)
    assert q.qc[q.sensor == 1].tolist() == [True, False, False]
    assert q.qc[q.sensor == 2].tolist() == [True, True, False]


def test_w_min_per_unit():
    s = pd.concat([_seg([1e-9], [1e-9], unit="minnow1", Wmin=0.3), _seg([1e-9], [1e-9], unit="minnow3", Wmin=0.3)])
    q = product.segment_qc(s, product.ProductParams(w_min={"minnow1": 0.25, "minnow3": 0.5}))
    assert q.groupby("unit").qc.all().to_dict() == {"minnow1": True, "minnow3": False}


def test_eps_chi_and_K_T_from_40m_gradients_with_masks():
    s = _seg([1e-8, 1e-8, 1e-8], [1e-8, 1e-8, 1e-8], dTdz=np.repeat([1e-3, 5e-5, 1e-5], 1))
    q = product.segment_qc(s, R)
    a = q[q.sensor == 1]
    np.testing.assert_allclose(a.eps_chi.iloc[0], 1e-6 * 1e-8 / (0.4 * 1e-6))
    np.testing.assert_allclose(a.K_T.iloc[0], 1e-8 / (2 * 1e-6))
    assert np.isfinite(a.eps_chi.iloc[1]) and np.isnan(a.K_T.iloc[1])  # dTdz < 1e-4: K_T masked only
    assert np.isnan(a.eps_chi.iloc[2]) and (a.flag.iloc[2] & 16)  # dTdz < 2e-5: weak gradient


def test_pair_geometric_mean_or_single_passing_thermistor():
    s = _seg([1e-9, 4e-9, np.nan], [4e-9, 1e-9, 2e-9], flag1=[0, FLAG_SPIKE, 0])
    u = product.unit_pairs(product.segment_qc(s, R), R)
    np.testing.assert_allclose(u.chi, [2e-9, 1e-9, 2e-9])
    assert u.nsens.tolist() == [2, 1, 1]


def test_cap_drops_lone_capped_thermistor_in_default_only():
    # U = 0.8 m/s: kc 150 cpm is 120 Hz, at the cap; 50 cpm is 40 Hz
    s = _seg([1e-6, 1e-6], [1e-10, 1e-6], kc1=150.0, kc2=[50.0, 150.0])
    d = product.unit_pairs(product.segment_qc(s, D), D)
    r = product.unit_pairs(product.segment_qc(s, R), R)
    np.testing.assert_allclose(d.chi, [1e-10, 1e-6])  # lone cap dropped; both at the cap kept
    assert d.nsens.tolist() == [1, 2] and (d.flag.iloc[0] & product.FLAG_CAP) and not (d.flag.iloc[1] & product.FLAG_CAP)
    np.testing.assert_allclose(r.chi, [1e-8, 1e-6])


def test_pair_ratio_flags_without_excluding():
    s = _seg([1e-9, 1e-9], [2e-8, 2e-9])
    d = product.unit_pairs(product.segment_qc(s, D), D)
    assert [bool(f & product.FLAG_PAIR) for f in d.flag] == [True, False]
    np.testing.assert_allclose(d.chi, [np.sqrt(2e-17), np.sqrt(2e-18)])
    r = product.unit_pairs(product.segment_qc(s, R), R)
    assert not (r.flag & product.FLAG_PAIR).any()


def test_default_pair_with_non_positive_chi_is_arithmetic_mean_and_lowsnr():
    s = _seg([np.nan], [3e-12], flag1=FLAG_LOWSNR, chi_obs1=[-1e-12], flag2=FLAG_LOWSNR)
    u = product.unit_pairs(product.segment_qc(s, D), D)
    np.testing.assert_allclose(u.chi, [1e-12])
    assert u.lowsnr.item() and u.nsens.item() == 2


def test_clean_takes_the_leading_unit_per_direction():
    parts = [_seg([1e-9], [1e-9], unit=1, dirn=1), _seg([2e-9], [2e-9], unit=1, dirn=-1),
             _seg([3e-9], [3e-9], unit=2, dirn=1), _seg([4e-9], [4e-9], unit=2, dirn=-1)]
    s = pd.concat([x.assign(time=x.time + np.timedelta64(i, "m")) for i, x in enumerate(parts)])
    u = product.unit_pairs(product.segment_qc(s, R), R)
    c = product.clean(u, {1: 1, 2: -1})
    np.testing.assert_allclose(sorted(c.chi), [1e-9, 4e-9])


def test_grid_mean_in_rr2610_geomean_of_positive_values_in_default():
    s = _seg([1e-9, 1e-7, 1e-9], [1e-9, 1e-7, 1e-9], z=[10.2, 9.9, 11.0], cast=3, flag1=[0, 0, FLAG_LOWSNR],
             flag2=[0, 0, FLAG_LOWSNR], chi_obs1=[1e-9, 1e-7, -1e-12], chi_obs2=[1e-9, 1e-7, -1e-12])
    depth, casts = np.arange(0.0, 20.0), np.array([1, 2, 3])
    gr = product.grid(product.unit_pairs(product.segment_qc(s, R), R), "z", depth, casts, R)
    gd = product.grid(product.unit_pairs(product.segment_qc(s, D), D), "z", depth, casts, D)
    assert gr.chi.dims == ("depth", "cast")
    np.testing.assert_allclose(gr.chi.sel(depth=10, cast=3), (1e-9 + 1e-7) / 2)
    np.testing.assert_allclose(gd.chi.sel(depth=10, cast=3), 1e-8)
    np.testing.assert_allclose(gr.chi.sel(depth=11, cast=3), 1e-13)  # floored low-SNR
    assert np.isnan(gd.chi.sel(depth=11, cast=3)) and gd.n.sel(depth=11, cast=3) == 1
    assert gd.lowsnr_share.sel(depth=11, cast=3) == 1 and gd.lowsnr_share.sel(depth=10, cast=3) == 0
    assert np.isnan(gd.chi.sel(cast=1)).all() and (gd.n.sel(cast=1) == 0).all()


def test_product_runs_end_to_end(tmp_path):
    s = pd.concat([_seg([1e-9, 2e-9], [1e-9, 2e-9], unit=1, dirn=1), _seg([3e-9], [3e-9], unit=2, dirn=1)])
    p = product.product(s, {1: 1, 2: -1}, depth=np.arange(0.0, 200.0), casts=[1], params=D)
    assert len(p.clean) == 2 and set(p.units.unit) == {1, 2}
    assert p.z.chi_unit.dims == ("depth", "cast", "unit") and p.hab.chi.dims == ("hab", "cast")
    p.to_netcdf(tmp_path / "rr")
    assert {f.name for f in tmp_path.iterdir()} >= {"rr_clean.nc", "rr_grid_z.nc", "rr_grid_hab.nc"}


def test_presets_differ_only_in_documented_switches():
    diff = {f for f in R.__dataclass_fields__ if getattr(R, f) != getattr(D, f)}
    assert diff == {"lowsnr", "cap_test", "pair_ratio", "grid_stat"}
    with pytest.raises(ValueError):
        product.ProductParams(lowsnr="drop")


def test_sensor_labels_t1_t2_as_in_madcruise_files():
    s = _seg([1e-9], [4e-9])
    s["sensor"] = s.sensor.map({1: "t1", 2: "t2"})
    u = product.unit_pairs(product.segment_qc(s, R), R)
    np.testing.assert_allclose(u.chi, [2e-9])


def test_unknown_sensor_label_raises():
    s = _seg([1e-9], [4e-9])
    s["sensor"] = s.sensor.map({1: "a", 2: "b"})
    with pytest.raises(ValueError, match="sensor"):
        product.unit_pairs(product.segment_qc(s, R), R)


def test_pairs_stay_within_file_when_seg_start_repeats():
    # two cast files concatenated: seg_start restarts, times differ
    f1 = _seg([1e-9], [4e-9])
    f2 = _seg([9e-9], [1e-8])
    f2["time"] = f2.time + np.timedelta64(3600, "s")
    s = pd.concat([f1, f2], ignore_index=True)
    s = pd.concat([s[s.sensor == 1], s[s.sensor == 2].iloc[::-1]], ignore_index=True)  # t2 rows in reverse order
    u = product.unit_pairs(product.segment_qc(s, R), R)
    np.testing.assert_allclose(sorted(u.chi), [2e-9, np.sqrt(9e-17)])


def test_w_min_dict_missing_a_unit_raises():
    s = pd.concat([_seg([1e-9], [1e-9], unit="minnow1"), _seg([1e-9], [1e-9], unit="minnow3")])
    with pytest.raises(ValueError, match="minnow3"):
        product.segment_qc(s, product.ProductParams(w_min={"minnow1": 0.25}))


def _with_eps_B(s, eps_B1, eps_B2, kB1, kB2):
    s = s.copy()
    one = s.sensor == 1
    s.loc[one, "eps_B"], s.loc[~one, "eps_B"] = eps_B1, eps_B2
    s.loc[one, "kB_fit"], s.loc[~one, "kB_fit"] = kB1, kB2
    return s


def test_eps_B_geometric_mean_of_resolved_fits():
    # kc = 10 cpm: a fit counts when kB_fit <= 2 kc = 20 cpm and kB_fit < 590
    s = _with_eps_B(_seg([1e-9] * 3, [1e-9] * 3), [1e-9, 1e-9, 1e-9], [4e-9, 4e-9, 4e-9],
                    [15.0, 30.0, 30.0], [15.0, 15.0, 30.0])
    u = product.unit_pairs(product.segment_qc(s, D), D)
    np.testing.assert_allclose(u.eps_B, [2e-9, 4e-9, np.nan])


def test_eps_B_at_kB_grid_top_is_unresolved():
    s = _with_eps_B(_seg([1e-9], [1e-9], kc1=400.0, kc2=400.0), [1e-9], [4e-9], [595.0], [500.0])
    u = product.unit_pairs(product.segment_qc(s, D), D)
    np.testing.assert_allclose(u.eps_B, [4e-9])


def test_grid_includes_eps_B_when_present():
    s = _with_eps_B(_seg([1e-9], [1e-9], z=[10.0]), [1e-9], [4e-9], [15.0], [15.0])
    g = product.grid(product.unit_pairs(product.segment_qc(s, D), D), "z", np.arange(0.0, 20.0), [1], D)
    np.testing.assert_allclose(g.eps_B.sel(depth=10, cast=1), 2e-9)
    g = product.grid(product.unit_pairs(product.segment_qc(_seg([1e-9], [1e-9]), D), D), "z", np.arange(0.0, 20.0), [1], D)
    assert "eps_B" not in g
