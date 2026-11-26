"""Chi from the FP07 thermistors of Epsi minnows mounted on a CTD rosette.

Port of Matthew Alford's RR2610 Matlab chain (N3320 tow-yo, Oct 2026). The
`rr2610` preset reproduces it. Departures and problems found in the Matlab code
are logged in `minnow_validation_notes.md` at the repository root.

Modules: `load` (one unit's `.modraw` files on a fitted sample time), `align`
(clock offset, drift and mount height against the 24 Hz CTD), `calibrate`
(FP07 volts to temperature against the CTD).
"""

from modfish.minnow import align, calibrate, load

__all__ = ["align", "calibrate", "load"]
