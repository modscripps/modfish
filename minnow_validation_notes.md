# Minnow chi: discrepancies and deviations from the RR2610 Matlab chain

Running log for `modfish.minnow`. It records where modfish departs from the RR2610 rosette minnow processing, why, and by how much, plus problems found in the Matlab code. Update it with every task that changes or validates the port. Every number names the run that produced it.

## Baseline

Matthew Alford's RR2610 chain, N3320 tow-yo, 24–25 Oct 2026, two Epsi minnows on the CTD rosette (minnow1 bottom, minnow2 top). Source on the MOD archive, `MURI/Cruises/RR2609_RR2610/02_science_share/MOD/MHA/minnow_chi/`:

- `README_minnow_chi_RR2610.md` (2026-10-29)
- `minnow_read_RR2610.m`, `minnow_ctd24_RR2610.m`, `minnow_align_RR2610.m`, `minnow_chi_RR2610.m`, `minnow_chi_product_RR2610.m`, figure and diagnostic scripts
- product `minnow_chi_RR2610.mat` (v7.3), `align_RR2610.mat`, logs `*.log`, `wake_stats.txt`, `updown_noise_stats.txt`
- raw data `MURI/Cruises/RR2609_RR2610/03_raw_mod_data/towyo/minnow_chi/{DOWN,UP}_20261024MURIROSETTECHIMINNOW{1,2}/`
- briefing note `Rosette_Epsi_chi_howto.md` (Matthew Alford, Nov 2026), not on the archive

`Seg`, `U`, `Clean` and Alex Andriatis' `Profiles` are MATLAB tables. `mat-io` (`matio.load_from_mat`) reads them into pandas. scipy and h5py do not.

## Problems in the Matlab chain

Severity: **A** changes chi beyond the quoted uncertainties, **B** bug or inconsistency with small or local effect, **C** documentation.

| # | sev | where | problem | evidence | modfish |
|---|---|---|---|---|---|
| 1 | A | `minnow_chi_RR2610.m:127` | noise spectrum is the 5th percentile of all segment spectra and is subtracted as the mean noise | hour `modsom_00010`, both units: above 60 Hz the spectra are pure noise, median/p5 = 3.27–3.30, χ²(ν = 5.8) predicts 3.36. So p5 ≈ 0.26 × mean noise, ≈ 0.74 of the noise integral stays in each χ_obs, and the `3*noisef` cutoff lies near 0.8 × mean noise. The README noise-equivalent χ (4e-12, 1–30 cpm) is low by ≈ 3.8× | `noise_estimator="mean"` in `default`, `"p5"` in `rr2610` |
| 2 | B | `minnow_chi_RR2610.m:151` | `max(NaN, 1e-12)` returns 1e-12, so a NaN or non-positive N2 sets ε to the floor, kB ≈ 13 cpm, F to its 0.1 floor, χ = 10 χ_obs | `Seg`: 1.1 % of segments have NaN or non-positive `N2_10`, 40 % of those have F = 0.1. 29 of 297,077 QC, non-low-SNR segments affected | `eps_floor_nan=False` in `default`: F = 1, flag 64 |
| 3 | B | `minnow_chi_RR2610.m:60–70`, `minnow_chi_product_RR2610.m:46–65` | the F iteration uses 10 m running-mean gradients, the product's ε_χ and K_T use 40 m fits with that same χ. The README rejects the 10 m gradients for ε | code | `grad_for_F="fit40"` in `default` |
| 4 | B | `minnow_chi_RR2610.m:13, 133` | FP07 double pole, τ = 5 ms U^-0.32. README justifies 5 ms with the mako2 inversion, which gave a single-pole τ. At 50 Hz, τ = 5.7 ms, the double pole corrects 3.5× more | code and README | double pole in both presets, `fp07_model="single"` switch. Open question to Matthew |
| 5 | B | `minnow_align_RR2610.m:122–127` | `pdeep` poly2 fitted below 2000 dbar, applied to every segment | valid for RR2610 (analysed data below ~2700 dbar). Whole-tow poly3 residual 7–17 m°C rms (`align.log`) | per-cruise calibration (JC299 spans ~4–20 °C) |
| 6 | B | `minnow_chi_RR2610.m:146–153` | χ_obs sums bins 2..ic (≈ [k1 − dk/2, kc + dk/2]), F integrates [k1, kc] | code. Up to ~1.5× for segments with 2–3 bins | F over the same bin edges in `default` |
| 7 | C | `minnow_chi_product_RR2610.m:28`, `wake_stats.txt` | comment and stats label say QC drops low-SNR segments. Code drops only spikes (`bad = 32`) | code. README matches the code | none |

Checked and correct: lag sign and trial-offset arithmetic (`align:77`), `dz/W` time shift in the calibration (`align:113`), clock correction (`chi:78`), Kraichnan normalisation and its CDF `kfrac`, Welch PSD normalisation and one-sided doubling, clean-unit selection, ADC correction sinc⁸(f/fs) (same as `modfish.chi.response.antialias("som_sinc4")`).

## Briefing note vs README and scripts

Where they disagree, the scripts are the reference.

| item | `Rosette_Epsi_chi_howto.md` | scripts and README |
|---|---|---|
| FP07 τ | 5 ms | 5 ms × U^-0.32, double pole |
| lag signal | band-passed T ("dT/dt was too weak for one unit") | dT/dt, 2 Hz low pass, ±6 s search, 1 h windows |
| segment length | 1–2 s | 2 s (653 samples), 1 s step |
| ε_χ gradient threshold | 1e-4 K/m | 2e-5 K/m and N2 ≥ 1e-8. 1e-4 K/m is the K_T mask only |
| raw data | `MOD/towyo_minnow_chi/` | `03_raw_mod_data/towyo/minnow_chi/` on the archive |

## Deviations in modfish

Implementation choices that differ from Matlab independent of the presets. Add a row per deviation as the port goes.

| stage | Matlab | modfish | effect on `rr2610` result |
|---|---|---|---|
| read | own `$EFE4` parser, counts | `modfish.modraw.read`, volts (float64), counts recovered exactly with `minnow.load.counts` from the `$SOM3` `adc_conf` and `full_range` | none: counts are integers, `test_counts_are_exact` |
| sample time | one linear fit of time against sample index over the whole record | one fit per gap-free run (`min_gap` 0.1 s) | none on RR2610, which has one run (`read.log`: no gaps > 0.1 s). A gap would otherwise bend the whole fit |
| duplicates | sort, `unique` keeps the first | same | none |
| lag search | ±6 s around a trial lag of 2 s | `AlignParams()` default ±60 s around 0 for unsynced JC299 clocks; `AlignParams.rr2610()` gives ±6 s around 2 s | none in `rr2610` mode |
| cross-correlation | `xcorr(a, b, maxlag)` | FFT, same definition `sum a(n+lag) b(n)`, same normalization and parabolic peak | none, `test_xcorr_peak_recovers_shift` and the window comparison |
| filtering | `filtfilt` (pad 3 (nfilt − 1), odd reflection, Matlab initial conditions) | `scipy.signal.filtfilt` with the same pad length and type | differences confined to a few samples at record ends |

## Validation log

| date | task | data | result |
|---|---|---|---|
| 2026-11-26 | reader | `modsom_00010` both units | fs 325.5203 / 325.5198 Hz (Matlab `align.log`: 325.5203 / 325.5198), 0 bad blocks |
| 2026-11-26 | task 2, `load.read_unit` | `modsom_00010` both units | fs 325.5203 / 325.5198 Hz, equal to the whole-tow Matlab fit to 4 decimals. Timestamp residual 0.29 ms rms for the hour, against 4.2 / 1.3 ms for the 41 h Matlab fit (`align.log`): over the whole tow the SOM millisecond clock wanders against the ADC sample clock. Re-check the residual on a full JC299 record; if it exceeds a few ms, a piecewise fit would be needed for the chi segment times |
| 2026-11-26 | task 3, `align.fit_lags` | Matlab `A(u).lagtab`, `Wd`, `Wu`, `t0` | c0, drift, dz, lag rms and kept-lag count reproduced to 1e-9 for both units |
| 2026-11-26 | task 3, `align.window_lags` | Matthew's `ctd24` + minnow1 `modsom_00009`–`00010` (window 5), minnow2 `00010`–`00011` (window 6) | minnow1 lag down/up +1.6189 / +1.8183 s (Matlab +1.623 / +1.822), minnow2 +1.7176 / −1.6526 s (+1.719 / −1.655). r equal to 3 decimals. All four 2–4 ms below Matlab, within the SOM timestamp wander of the 41 h Matlab time fit. Wd, Wu equal to 1e-3 |
| 2026-11-26 | task 3, sensitivity | minnow2 window 6 downcast, one hour of minnow data only (98 % window coverage) | lag +2.12 s against Matlab +1.72 s. The correlation is flat: abs(cc) 0.185 at 2.12 s, 0.179 at 1.72 s. Minnow2 trails in the wake on downcasts, so its dT/dt correlates worst (median r −0.17). With full coverage the port matches. **At sea:** trailing-direction lags of a unit are uncertain by ~0.4 s per window. On short stations (CTD_B, one cast) few windows constrain c0 and dz; check the leading-direction lags alone and the lag table, not only the fit |
| 2026-11-26 | quick lag check | `modsom_00010` + CTD hex `10_24_2026_08_11` via ctdproc | lag down/up minnow1 +1.54 / +1.79 s, minnow2 +2.00 / −1.75 s. Matlab tow medians +1.66 / +1.86, +2.11 / −1.66 |
