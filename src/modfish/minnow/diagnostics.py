r"""Rosette wake, fall speed and thermistor-pair diagnostics of minnow chi.

Input is the per-segment table of `modfish.minnow.chi.unit_segments` for every
unit with a `unit` column added, or the same table read back from file. The
functions use the raw `chi` and `flag` columns and need no product step, so
they run after the first cast to choose the QC speed `w_min` and the leading
unit for `modfish.minnow.product`.

- `chi_profiles`: chi binned in depth per unit, thermistor and direction.
- `wake_ratios`: trailing over leading unit per direction, and leading unit
  down over leading unit up, over one depth range.
- `wake_table`: the same ratios in classes of `Wmin` or height above bottom.
- `leading_speed_response`: chi of the leading unit against fall speed.
- `sensor_ratios`: t1 over t2 of simultaneous segments.

`leading` maps unit -> direction (+1 down, -1 up) in which the unit leads the
rosette, as in `modfish.minnow.product.clean`.

Ratios between units compare medians in the same depth bin,

$$r = \mathrm{median}_z \left[ \frac{\tilde\chi_{a}(z)}{\tilde\chi_{b}(z)} \right],$$

so the decrease of chi with depth does not enter. Low-SNR segments (flag bit
4) stay in, with chi at the noise level. Dropping them would bias the quieter
unit high.

A trailing unit can read below the leading one. On JC299 it read high in quiet
water and 10-100 times low near the bottom, so a ratio pooled over depth can be
near 1 in spite of a strong wake. Check `wake_table` with `by="hab"`.
"""

import itertools
import logging

import numpy as np
import pandas as pd

from modfish.minnow.chi import FLAG_DECEL, FLAG_SLOW, FLAG_SPIKE
from modfish.minnow.product import _SENSORS

logger = logging.getLogger(__name__)

EXCLUDE_WAKE = FLAG_SLOW | FLAG_DECEL | FLAG_SPIKE  # segments left out of the wake comparison
SPEED_BINS = (0.0, 0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 1.3)  # m/s
WMIN_EDGES = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.3)  # m/s
HAB_EDGES = (0.0, 20.0, 50.0, 100.0, 200.0, 400.0)  # m


def _zbin(z, dz):
    return (np.floor(z / dz) + 0.5) * dz


def chi_profiles(seg, dz=50.0, exclude=EXCLUDE_WAKE, var="chi"):
    """Chi binned in depth per unit, thermistor and direction.

    Parameters
    ----------
    seg : pandas.DataFrame
        Segment table (`unit`, `sensor`, `dirn`, `z`, `flag`, `var`).
    dz : float
        m, bin size. Bins are labeled by their centers.
    exclude : int
        Flag bits that drop a segment. Default slow, decelerating and spike.
    var : str
        Column to bin.

    Returns
    -------
    pandas.DataFrame
        One row per unit, sensor, dirn and bin: `zbin` (m, center), `n`,
        `median`, `gmean` (geometric mean of positive values), `p25`, `p75`.
    """
    s = seg[(seg["flag"].to_numpy() & exclude) == 0]
    v = s[var].astype(float)
    logger.info("chi_profiles: %d of %d rows dropped by flag bits %d, %d kept rows not positive (left out of gmean)",
                len(seg) - len(s), len(seg), exclude, int((v <= 0).sum()))
    s = s.assign(zbin=_zbin(s["z"], dz), v=v, logv=np.log(v.where(v > 0)))
    g = s.groupby(["unit", "sensor", "dirn", "zbin"])
    out = pd.DataFrame({"n": g.size(), "median": g["v"].median(), "gmean": np.exp(g["logv"].mean()),
                        "p25": g["v"].quantile(0.25), "p75": g["v"].quantile(0.75)})
    return out.reset_index()


def _leading_units(leading):
    """(unit that leads down, unit that leads up)."""
    if sorted(leading.values()) != [-1, 1]:
        raise ValueError(f"leading {leading!r}: needs two units, one leading down (+1) and one leading up (-1)")
    by_dirn = {d: u for u, d in leading.items()}
    return by_dirn[1], by_dirn[-1]


def _unit_ratios(seg, ud, uu, dz, exclude, n_min=1):
    """Ratio per depth bin for each kind of comparison."""
    p = chi_profiles(seg, dz=dz, exclude=exclude)
    p = p[(p["n"] >= n_min) & (p["median"] > 0)]
    lm = p.assign(lm=np.log(p["median"])).groupby(["unit", "dirn", "zbin"])["lm"].mean()

    def get(unit, dirn):
        k = (lm.index.get_level_values("unit") == unit) & (lm.index.get_level_values("dirn") == dirn)
        return lm[k].droplevel(["unit", "dirn"])

    return {"trailing/leading down": np.exp((get(uu, 1) - get(ud, 1)).dropna()),
            "trailing/leading up": np.exp((get(ud, -1) - get(uu, -1)).dropna()),
            "leading down/leading up": np.exp((get(ud, 1) - get(uu, -1)).dropna())}


def _summary(r):
    return {"median": r.median(), "p25": r.quantile(0.25), "p75": r.quantile(0.75), "nbins": r.size}


def wake_ratios(seg, leading, zmin=200.0, zmax=1500.0, w_min=0.8, dz=50.0):
    """Median chi ratios between units, trailing over leading and leading over leading.

    Per depth bin the chi of a unit is the geometric mean of its thermistors'
    bin medians (`chi_profiles`). Ratios are taken bin by bin and summarized
    over the bins. The third row compares the two leading units, down against
    up. It should be near 1 where both read ocean turbulence.

    Parameters
    ----------
    seg : pandas.DataFrame
        Segment tables of both units.
    leading : dict
        Unit -> direction it leads in (+1 down, -1 up), exactly two units.
    zmin, zmax : float
        m, depth range.
    w_min : float
        m/s, only segments with abs(W) above it.
    dz : float
        m, bin size.

    Returns
    -------
    pandas.DataFrame
        One row per comparison: `median`, `p25`, `p75` of the bin ratios and
        `nbins` (0 where a direction has no data).
    """
    ud, uu = _leading_units(leading)
    sel = (seg["z"] >= zmin) & (seg["z"] < zmax) & (np.abs(seg["W"]) > w_min)
    logger.info("wake_ratios: %d of %d rows in %.0f-%.0f m with abs(W) > %s m/s", int(sel.sum()), len(seg), zmin,
                zmax, w_min)
    r = _unit_ratios(seg[sel], ud, uu, dz, EXCLUDE_WAKE)
    names = {"trailing/leading down": f"down: {uu} / {ud} (trailing / leading)",
             "trailing/leading up": f"up: {ud} / {uu} (trailing / leading)",
             "leading down/leading up": f"{ud} down / {uu} up (leading / leading)"}
    return pd.DataFrame([{"comparison": names[k], **_summary(v)} for k, v in r.items()]).set_index("comparison")


def wake_table(seg, leading, by="Wmin", edges=None, dz=50.0, n_min=5, exclude=None):
    """Wake ratios in classes of segment speed or height above bottom.

    The ratios of `wake_ratios`, computed separately for the segments in each
    class. Within a class units are still compared in the same depth bin.

    Parameters
    ----------
    seg : pandas.DataFrame
        Segment tables of both units.
    leading : dict
        Unit -> direction it leads in (+1 down, -1 up), exactly two units.
    by : str
        Column that defines the classes, usually "Wmin" (m/s) or "hab" (m).
    edges : sequence of float, optional
        Class edges, lower edge included. Default `WMIN_EDGES` or `HAB_EDGES`.
    dz : float
        m, depth bin.
    n_min : int
        A thermistor's depth bin counts with at least this many segments.
    exclude : int, optional
        Flag bits that drop a segment. Default decelerating and spike for the
        speed columns "Wmin" and "W", where the slow bit would empty the low
        classes, otherwise `EXCLUDE_WAKE`.

    Returns
    -------
    pandas.DataFrame
        One row per class and comparison: `lo`, `hi` (class edges), `kind`
        ("trailing/leading down", "trailing/leading up", "leading
        down/leading up"), `median`, `p25`, `p75`, `nbins`.

    Examples
    --------
    >>> t = wake_table(seg, {"minnow1": 1, "minnow3": -1}, by="hab")  # doctest: +SKIP
    >>> t.pivot(index="lo", columns="kind", values="median")  # doctest: +SKIP
    """
    ud, uu = _leading_units(leading)
    if edges is None:
        defaults = {"Wmin": WMIN_EDGES, "hab": HAB_EDGES}
        if by not in defaults:
            raise ValueError(f"by={by!r} has no default edges: pass edges")
        edges = defaults[by]
    if exclude is None:
        exclude = FLAG_DECEL | FLAG_SPIKE if by in ("Wmin", "W") else EXCLUDE_WAKE
    x = seg[by].to_numpy(dtype=float)
    x = np.abs(x) if by == "W" else x
    rows = []
    for lo, hi in itertools.pairwise(edges):
        r = _unit_ratios(seg[(x >= lo) & (x < hi)], ud, uu, dz, exclude, n_min)
        rows += [{"lo": lo, "hi": hi, "kind": k, **_summary(v)} for k, v in r.items()]
    return pd.DataFrame(rows)


def leading_speed_response(seg, leading, w_fast=0.8, dz=50.0, decel_dw=0.1, speed_bins=SPEED_BINS):
    """Chi of leading segments relative to fast leading segments at the same depth.

    Removes the depth dependence that pools into a plain chi-versus-speed
    plot. Each leading segment's chi is divided by the median chi of the
    leading segments of all units faster than `w_fast` in the same depth bin.
    A ratio near 1 means the segment reads as it would when moving fast.

    Parameters
    ----------
    seg : pandas.DataFrame
        Segment tables of all units (`unit`, `dirn`, `z`, `W`, `Wprev`, `flag`, `chi`).
    leading : dict
        Unit -> direction it leads in (+1 down, -1 up).
    w_fast : float
        m/s, speed above which a leading segment enters the depth reference.
    dz : float
        m, depth bin.
    decel_dw : float
        m/s, a segment counts as decelerating when `Wprev` (max abs(W) 2-6 s
        earlier) exceeds its abs(W) by more than this.
    speed_bins : sequence of float
        m/s, edges of the abs(W) bins in the summary.

    Returns
    -------
    lead : pandas.DataFrame
        Leading segments without the spike bit, with `U` (abs(W)), `zbin`,
        `ref`, `r` (NaN where the depth bin has no fast reference), `decel`
        (bool) and `Ubin`.
    summary : pandas.DataFrame
        Per unit, `Ubin` and `decel`: `n`, `n_ref` (segments with a
        reference), `r_med`, `z_med`, `z10`, `z90` (m).
    """
    keep = ((seg["flag"].to_numpy() & FLAG_SPIKE) == 0) & (seg["dirn"] == seg["unit"].map(leading)).to_numpy()
    lead = seg[keep].copy()
    lead["U"] = np.abs(lead["W"])
    lead["zbin"] = _zbin(lead["z"], dz)
    ref = lead[lead["U"] > w_fast].groupby("zbin")["chi"].median()
    lead["ref"] = lead["zbin"].map(ref)
    lead["r"] = lead["chi"] / lead["ref"]
    lead["decel"] = (lead["Wprev"] - lead["U"]) > decel_dw
    lead["Ubin"] = pd.cut(lead["U"], list(speed_bins))
    logger.info("leading_speed_response: %d leading segments, %d with a fast reference in their %.0f m bin, "
                "%d decelerating", len(lead), int(lead["r"].notna().sum()), dz, int(lead["decel"].sum()))
    g = lead.groupby(["unit", "Ubin", "decel"], observed=True)
    summary = pd.DataFrame({"n": g.size(), "n_ref": g["r"].count(), "r_med": g["r"].median(),
                            "z_med": g["z"].median(), "z10": g["z"].quantile(0.1), "z90": g["z"].quantile(0.9)})
    return lead, summary.reset_index()


def sensor_ratios(seg, by=("unit",), exclude=EXCLUDE_WAKE, apart=10.0):
    """Chi of thermistor 1 over thermistor 2 in simultaneous segments of a unit.

    A fouled or failing thermistor shows as a median that departs from 1 or
    steps between casts (`by=("unit", "cast")`).

    Parameters
    ----------
    seg : pandas.DataFrame
        Segment table (`unit`, `sensor`, `time`, `flag`, `chi`). `sensor` is
        1, 2 or "t1", "t2".
    by : sequence of str
        Columns to group by, e.g. `("unit", "cast")` or `("unit", "dirn")`.
    exclude : int
        Flag bits that drop a pair when either thermistor has them.
    apart : float
        Ratio, either way, beyond which a pair counts as disagreeing.

    Returns
    -------
    pandas.DataFrame
        One row per group with at least one pair: the `by` columns, `n`
        (pairs with both chi positive), `median`, `p10`, `p90` of t1/t2,
        `share_apart` (share of the `n` pairs beyond `apart`) and `n_nonpos`
        (pairs left out because a chi is not positive).
    """
    by = list(by)
    s = seg[(seg["flag"].to_numpy() & exclude) == 0]
    sensor = s["sensor"].map(_SENSORS)
    key = list(dict.fromkeys(["unit", "time", *by]))
    a = s.loc[sensor == 1, [*key, "chi"]]
    b = s.loc[sensor == 2, ["unit", "time", "chi"]]
    m = a.merge(b, on=["unit", "time"], suffixes=("_1", "_2"), validate="one_to_one")
    m = m[np.isfinite(m["chi_1"]) & np.isfinite(m["chi_2"])]
    pos = (m["chi_1"] > 0) & (m["chi_2"] > 0)
    m = m.assign(r=(m["chi_1"] / m["chi_2"]).where(pos), nonpos=~pos)
    m["apart"] = (np.abs(np.log(m["r"])) > np.log(apart)).where(pos).astype(float)
    g = m.groupby(by)
    out = pd.DataFrame({"n": g["r"].count(), "median": g["r"].median(), "p10": g["r"].quantile(0.1),
                        "p90": g["r"].quantile(0.9), "share_apart": g["apart"].mean(), "n_nonpos": g["nonpos"].sum()})
    return out.reset_index()
