"""Chi from the FP07 thermistors of Epsi minnows mounted on a CTD rosette.

Port of Matthew Alford's RR2610 Matlab chain (N3320 tow-yo, Oct 2026). The
`rr2610` preset reproduces it. Departures and problems found in the Matlab code
are logged in `minnow_validation_notes.md` at the repository root.

Modules: `load` (one unit's `.modraw` files on a fitted sample time), `align`
(clock offset, drift and mount height against the 24 Hz CTD), `calibrate`
(FP07 volts to temperature against the CTD), `spectra` (segments and dT/dt
spectra), `noise` (record noise spectrum), `chi` (chi per thermistor and
segment), `product` (QC, thermistor pairs, leading unit, grids on depth and
height above bottom), `diagnostics` (wake, fall speed and t1/t2 comparisons).
"""

from modfish.minnow import align, calibrate, chi, diagnostics, load, noise, product, spectra

__all__ = ["align", "calibrate", "chi", "diagnostics", "load", "noise", "product", "spectra"]
