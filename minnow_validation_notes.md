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
| 2 | B | `minnow_chi_RR2610.m:151` | `max(NaN, 1e-12)` returns 1e-12, so a NaN or non-positive N2 sets ε to the floor and kB to ≈ 12 cpm. F is then the Kraichnan fraction of [k1, kc] for that kB: 0.1 (χ = 10 χ_obs) when kc is a few cpm, ≈ 0.9 when the band extends far past 12 cpm. Either way F is unrelated to the turbulence (corrected 2026-11-26 from "F at its 0.1 floor", `test_nan_background_matlab_vs_default`) | `Seg`: 1.1 % of segments have NaN or non-positive `N2_10`, 40 % of those have F = 0.1. 29 of 297,077 QC, non-low-SNR segments affected | `eps_floor_nan=False` in `default`: F = 1, flag 64 |
| 3 | B | `minnow_chi_RR2610.m:60–70`, `minnow_chi_product_RR2610.m:46–65` | the F iteration uses 10 m running-mean gradients, the product's ε_χ and K_T use 40 m fits with that same χ. The README rejects the 10 m gradients for ε | code | `grad_for_F="fit40"` in `default` |
| 4 | B | `minnow_chi_RR2610.m:13, 133` | FP07 double pole, τ = 5 ms U^-0.32. README justifies 5 ms with the mako2 inversion, which gave a single-pole τ. At 50 Hz, τ = 5.7 ms, the double pole corrects 3.5× more | code and README | single pole with τ0 = 4.5 ms in `default` since 2026-12-24 (section FP07 response), double pole in `rr2610` |
| 5 | B | `minnow_align_RR2610.m:122–127` | `pdeep` poly2 fitted below 2000 dbar, applied to every segment | valid for RR2610 (analysed data below ~2700 dbar). Whole-tow poly3 residual 7–17 m°C rms (`align.log`) | per-cruise calibration (JC299 spans ~4–20 °C) |
| 6 | B | `minnow_chi_RR2610.m:146–153` | χ_obs sums bins 2..ic (≈ [k1 − dk/2, kc + dk/2]), F integrates [k1, kc] | code. Up to ~1.5× for segments with 2–3 bins | F over the same bin edges in `default` |
| 7 | C | `minnow_chi_product_RR2610.m:28`, `wake_stats.txt` | comment and stats label say QC drops low-SNR segments. Code drops only spikes (`bad = 32`) | code. README matches the code | none |
| 8 | B | `minnow_align_RR2610.m:122–127` (`pdeep`), `minnow_chi_RR2610.m:127` | the `pdeep` poly2 has its vertex inside the measured voltage range, at 3.30–3.81 °C. dT/dV falls from a median of 36 K/V to near 0 there, so the temperature spectrum and χ of those segments are suppressed by up to (slope/36 K/V)² | full tow, `Calibration.slope` at each segment's voltage: 3.8–3.9 % of segments per thermistor have a slope below half the median, 0.6–0.9 % below a tenth. They lie at HAB 1,540–2,860 m (5th–95th percentile) and T 2.9–3.8 °C, outside the HAB < 400 m analysis, about 1,900–2,040 clean QC segments per thermistor. They enter the depth grids and pull the record's 5th-percentile noise down. Above the vertex the calibration folds back, so T there is also wrong | per-cruise calibration, `noise_domain="volts"` |
| 9 | A | `minnow_chi_RR2610.m:127–146`, product means | the record-wide temperature p5 is too low for most segments (findings 1 and 8), so on single thermistors kc runs to the 130 Hz cap, where the double-pole FP07 correction is ~500×, and amplified residual noise enters χ. These segments dominate every mean | full tow, clean unit, QC, HAB < 400 m, not low-SNR: 713 of 107,115 thermistor segments (0.7 %) have f(kc) ≥ 100 Hz and hold 66 % of the χ sum (median χ 8.2e-8 against 8.7e-12 for the rest). In 577 of them only one thermistor of the pair reaches the cap. Its χ is a median 19× that of its partner (10th–90th percentile 2.4–591×), while pairs with neither at the cap agree within a median factor 1.6. The 62 segments with both at the cap agree (ratio 1.27). With `noise_domain="volts"` and the `mean` estimator no segment reaches 100 Hz, and the 713 drop to a median 4 % of their χ. Medians are not affected. Means of χ, ε_χ and K_T in the RR2610 product are | `noise_domain="volts"`, `noise_estimator="mean"`. Pair agreement of kc and χ as a QC test in task 7 |

Checked and correct: lag sign and trial-offset arithmetic (`align:77`), `dz/W` time shift in the calibration (`align:113`), clock correction (`chi:78`), Kraichnan normalization and its CDF `kfrac`, Welch PSD normalization and one-sided doubling, clean-unit selection, ADC correction sinc⁸(f/fs) (same as `modfish.chi.response.antialias("som_sinc4")`).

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
| lag search | ±6 s around a trial lag of 2 s | `AlignParams()` default ±60 s around 0 for unsynced JC299 clocks. `AlignParams.rr2610()` gives ±6 s around 2 s | none in `rr2610` mode |
| cross-correlation | `xcorr(a, b, maxlag)` | FFT, same definition `sum a(n+lag) b(n)`, same normalization and parabolic peak | none, `test_xcorr_peak_recovers_shift` and the window comparison |
| filtering | `filtfilt` (pad 3 (nfilt − 1), odd reflection, Matlab initial conditions) | `scipy.signal.filtfilt` with the same pad length and type | differences confined to a few samples at record ends |
| channel setup | every RR2610 file has a `$SOM3` frame | `load.read_unit` decodes EFE4 itself with the first `$SOM3` found in the files or a `setup=` argument. DY203 files have `$SOM3` only in `modsom_0` | none on RR2610 |
| clock drift | always fitted | `AlignParams(fit_drift=False)` fixes it at 0 | none in `rr2610` mode. Needed for short records: DY203 6 h gave −1.8 and +0.9 s/day with drift fitted, lag rms 0.34 and 0.09 s. Without it 0.05 and 0.09 s |
| segment grid | starts at the first sample of the record | `spectra.segment_starts(phase=)`, default 0 as in Matlab | none for a full record. A record that starts later (a subset of files) needs the phase to land on Matlab's segments |
| low-SNR test | `kc < 3*k1` in floating point | on bin indices, `ic < 3` (kc/k1 is the bin index exactly) | 3,237 of 500,556 RR2610 segments (0.65 %) sit at kc = 3 k1, where the float test depends on the last bit of U. Matlab flagged 26 % of them. modfish flags none. Flagged segments get χ = max(χ_obs, 1e-13) in the product, unflagged ones χ_obs/F |
| N2 (run10) | `gsw_rho` (Matlab GSW) | `gsw.rho` (Python GSW) | N2 2e-4 above Matlab, moves F and kB by ~5e-5 |
| noise input | always the record's own 5th percentile | `unit_segments(noise=)` accepts a spectrum | none by default. Lets a subset of a record reuse the record's noise (`tests/data/rr2610_noise_p5.npz` is the RR2610 whole-tow noise) |
| calibration | `pdeep`: poly2 in counts below 2000 dbar, applied everywhere | `CalParams()` default poly3 in volts over the full range. `CalParams.rr2610()` is the Matlab fit. `Calibration.from_matlab` applies Matlab coefficients to volts exactly | none in `rr2610` mode. Volts and counts are affine, so the normalized polynomial is identical |
| noise level (`default`) | 5th percentile of the record's segment spectra | `noise.record_noise`, `noise_estimator="mean"`: percentile × ν / χ²₀.₀₅(ν), ν measured from median/p5 over 60–140 Hz. Below 60 Hz the minimum of that and an alternative: the (t1 − t2)/√2 spectrum of the quietest 5 % of segments (2–20 Hz band power) when both thermistors are processed, else the count-noise shape 4 sin²(πf/fs) sinc⁸(f/fs) fitted over 60–140 Hz. Alternatives are rescaled to the thermistor's level in 60–140 Hz | `rr2610` keeps `"p5"`. Effect on χ in task 6 report |
| noise domain (`default`) | one temperature noise spectrum for the record | `noise_domain="volts"`: `record_noise` on the voltage spectra, where count noise is stationary, times `Calibration.slope`² at each segment's mean voltage. The t1 − t2 alternative is the temperature difference spectrum divided by the segment's mean slope² | `rr2610` keeps `"T"` |
| F band (`default`) | Kraichnan fraction over [k1, kc] | `F_band="bins"`: over [k1/2, kc + k1/2], the edges of the bins summed into χ_obs (bin spacing = k1) | `rr2610` keeps `"k1_kc"`. Synthetic Kraichnan spectra, U = 0.6 m/s (`test_F_over_bin_edges_matches_rectangle_sum` setup): kB = 10 cpm with kc at bins 4–7 gives χ 17–35 % high with [k1, kc], 0.2–6 % with bin edges. kB = 30 cpm, kc at bins 11–18: 4–7 % high against under 0.5 % |
| F gradients (`default`) | 10 m running means (`run10`) for F, 40 m fits for ε_χ in the product | `unit_segments(background={"run10": ..., "fit40": ...})`, `grad_for_F="fit40"` picks the gradients for F and ε_χ. Every entry goes into the table as `N2_<name>`, `dTdz_<name>` | `rr2610` keeps `"run10"` |
| no environment (`default`) | NaN or non-positive N2 sets ε to the 1e-12 floor | `matlab_nan_max=False` also treats N2 ≤ 0 as undefined: F = 1, flag 64, ε_χ NaN | `rr2610` unchanged |
| viscosity (`default`) | deep-water fit in T only, × 1.02 | `viscosity_seawater`: 1e-4 (17.91 − 0.5381 t + 0.00694 t² + 0.02305 S)/ρ, the `ctdchipod.seawater.viscosity` formula, ρ from `gsw.rho_t_exact`. At 2 °C, 34.8 g/kg, 3000 dbar 1.70e-6 against 1.72e-6 m²/s. kB changes by ν^(-1/4), about 0.5 % | `rr2610` keeps the fit |
| FP07 response (`default`) | double pole, τ = 5 ms U^-0.32 | single pole, τ = 4.5 ms U^-0.32, the mako2 fit. `chi_tau003` and `chi_tau008` use the single pole too | `rr2610` keeps the double pole. Effect on JC299 in the FP07 response section |
| product low-SNR (`default`) | χ = max(χ_obs, 1e-13) for flag bit 4 | `ProductParams(lowsnr="keep")`: χ = χ_obs, which can be ≤ 0, as in the FCTD noise-floor rules. A pair with a non-positive χ is combined by arithmetic mean. Grids use `grid_stat="geomean"` over positive values and report `n` and `lowsnr_share` per bin | `rr2610` keeps the floor and arithmetic means |
| product pair test (`default`) | none | `cap_test=True`: when only one thermistor of a pair has f(kc) = kc max(abs(W), 0.2 m/s) ≥ 100 Hz and its partner passes QC, it is dropped (unit flag 128). `pair_ratio=10`: unit flag 256 where both pass and χ differs by more than 10×, nothing excluded. RR2610 `Seg` (clean, QC, HAB < 400 m, not low-SNR): pair ratio median / 90th / 99th 1.59 / 4.1 / 29 with neither at the cap (49,074 pairs), 18.7 / 538 / 7,432 with one at the cap (575). 10× flags 3.2 % of the first group and 66 % of the second | `rr2610` has neither |
| product `eps_B` | `Seg.eps_B` per thermistor, `epsB_ok` (kc ≥ 0.5 kB_fit and kB_fit < 590 cpm) as a diagnostic. Not in `U`, `Clean` or the grids | unit `eps_B`: geometric mean of the thermistors that pass QC and have `epsB_ok` and eps_B > 0. Gridded with chi when present. Added for the JC299 1 m profile files, which have had `eps_B` since the cruise | none on the Matlab variables |
| product QC speed | `Wmin >= 0.5` m/s for every unit | `w_min` takes a dict per unit, for the JC299 per-unit `slow_w` | none |
| product input | `Seg` with `N2`, `dTdz` overwritten by the 40 m fits | `segment_qc` reads `N2_<grad>`, `dTdz_<grad>` (`grad="fit40"`) and copies them to `N2`, `dTdz`. Pairs are matched on `seg_start`, or `time` when absent. A unit with one thermistor in the table gets that one | none |

## DY203 station B (Madeira, Jan 2026), the JC299 rehearsal

Same setup as JC299: Discovery rosette, two minnows top and bottom, 63 h yo-yo at station B (1700 m) between 5 m above bottom and 1300 m, a 10 m profile every 2 h, heave compensation on after 05:00 UTC 24 Jan (cruise report `MOD archive Madeira/Cruises/DY203/06_notes_and_cruise_report/CruiseReport_DY203_Madeira.tex`).

- **Data.** Raw minnow files on the MOD archive (`Madeira/Cruises/DY203/03_raw_mod_data/epsi/data/`) are listed but unreadable (SMB permission denied, checked 2026-11-26, all files including `L0/*.mat`). The CTD hex files there read fine. The same minnow data are on the MOD shared drive, `MOD Cruises & Experiments/Madeira/data/DY203/epsidata/` (18.3 GB: `raw/`, `mat/`, `time_series/` per unit), as rclone `mod:`. Working copy: `madeira/data/scratch/dy203_minnow_example/` (MINNOW3 files 0, 16–22; MINNOW5 0, 32–40; CTD 006–008 and their ctdproc 24 Hz netCDF).
- **Firmware.** Each file starts with a `YYYYMMDD_HHMMSS` text stamp (the framer skips it). `$SOM3` only in `modsom_0`. Channels `t1 t2 s1 s2 a1 a2 a3` (RR2610: `t1 t2 f1 c1 a1 a2 a3`). MINNOW5 file mtimes on the drive are 2008, so file times come from the first EFE4 timestamp (MINNOW3 `modsom_16` starts 24 Jan 05:59:30, MINNOW5 `modsom_40` 13:31:23).
- **Mounts.** Alignment on 24 Jan 07:10–12:59 (CTD 007–008), drift fixed: MINNOW3 c0 −0.84 s, dz −0.75 m (bottom), MINNOW5 c0 −0.55 s, dz +1.31 m (top), 2.06 m apart. Agrees with Matthew's `MHAfirstlook_epsi.m` ("Minnow3 should be on the bottom, minnow5 on top"). Bottom-unit upcast lags scatter −0.8 to +0.5 s (wake side), as on RR2610.
- **Thermistors.** Two of four fail. MINNOW5 t1 reads 0.02–0.19 V (others 1.0–1.5 V), residual 1–9 degC: dead. MINNOW3 t2 tracks T but its hourly mean residual steps between +264 and −312 mdegC with 45–75 mdegC rms inside some hours: offset steps, likely an intermittent connection. The cruise report names one inoperative thermistor. Usable: MINNOW3 t1 (bottom), MINNOW5 t2 (top). **At sea:** run `calibrate.diagnostics` per thermistor after the first cast and look at the hourly table.
- **Calibration form.** Good channels, 5.87–18.98 degC. Below 250 dbar every polynomial of order ≥ 3 keeps `chi_factor` (gain error squared) within 0.983–1.013. Poly2 gives 1.005–1.015, except 0.967 at 1500–1800 dbar. 1/T = poly3(ln V) no better than poly3. Residual rms 6–17 mdegC below 250 dbar (RR2610 deep: 1–2 mdegC). In 0–250 dbar the rms is 71–82 mdegC for every form and grows with abs(dT/dt) (MINNOW3 t1: 10–35 mdegC in the middle quartiles, 229 in the top decile), so it is response and lag mismatch in the thermocline, not the polynomial. The `chi_factor` there (1.03–1.05) is uncertain for the same reason.

## JC299 (Madeira, Nov–Dec 2026)

Two minnows on the CTD rosette, processed at sea with `MinnowChiParams.default()`, which then had the double-pole FP07 response with τ0 = 5 ms. χ ratios in this section are from those files. minnow1 is at the bottom pointing down and leads on downcasts, minnow3 is at the top pointing up and leads on upcasts. Deployments: calibration cast CTD001, yo-yo A (CTD002–011 and 013, about 130 m bottom depth), yo-yo B (CTD014–028, about 1940 m). Settings and evidence per unit: `madeira-cruise-proc`, `parameters/minnow/jc299.yml`. The ratios below are from `modfish.minnow.diagnostics` on the at-sea segment files (2026-12-24).

### Thermistors

| unit, thermistor | casts | problem | evidence | used |
|---|---|---|---|---|
| minnow1 t1 | CTD001 | reads warm under pressure, recovers on the ascent | tracks t2 to 500 dbar, onset 582 dbar, then slope 0.69 against t2. Calibration residual 1.0–1.7 degC rms below 250 dbar | no |
| minnow1 t1 | CTD002–011 | none at yo-yo A depths | residual 0.03–0.05 degC rms over 0–250 dbar | yes |
| minnow1 t1 | CTD013 | probe knocked during the LADCP battery swap before CTD012 | residual 1.56 degC rms over 0–250 dbar | no |
| minnow1 t1, replacement probe | CTD014–028 | same failure as on CTD001 | tracks t2 to 1578 dbar on the CTD014 descent, then reads warm. Residual 0.97–8.3 degC rms per 250 dbar band, against 0.002–0.013 for t2 on the same unit | no |
| minnow1 t2 | CTD008–011 | fouled from about 02:45 UTC 2 Dec until the deck recovery before CTD012 | kc 60–68 cpm against 73–79 on t1, chi 0.14–0.25 decades below t1. Recovered on CTD013 | no |

- The t1 failure under pressure came from a very small amount of corrosion on the t1 connector inside the pressure case, found after yo-yo B. Replacing the probe did not fix it. A thermistor that calibrates on a shallow cast can still fail at depth, so check `calibrate.diagnostics` per depth band on the first deep cast.
- Fouling does not show in the calibration. It shows as a step in kc and in the t1/t2 chi ratio between casts (`diagnostics.sensor_ratios(seg, by=("unit", "cast"))`).
- minnow3 t1 reads above t2 on every cast. Median t1/t2 on yo-yo A is 1.66 leading and 1.97 trailing, on yo-yo B 1.95 leading and 4.09 trailing. On yo-yo B 18 % of the trailing pairs differ by more than 10×. The cause is unresolved. minnow1 t1/t2 on CTD002–007 is 0.89–1.12 per cast.

### Slow-segment threshold

`slow_w` per unit replaces the 0.4 m/s slow bit when chi is binned (`ProductParams.w_min`).

| deployment | minnow1 | minnow3 | evidence |
|---|---|---|---|
| yo-yo A | 0.25 m/s | 0.4 m/s | minnow1 downcasts at 0.25–0.4 m/s read 0.03–0.06 decades above 0.4–0.6 m/s, against minnow3 in the neighboring upcasts (95 % intervals up to 0.11). Slow minnow3 upcast segments are in the top 20–38 m near the turn and read 0.2–0.4 decades high |
| yo-yo B | 0.4 m/s | 0.4 m/s | leading segments run at a median 0.89 (minnow1) and 0.93 m/s (minnow3), slow ones are at the turns. A lower threshold adds 0.2 % of the 4 m chi bins. minnow3 at 0.3–0.5 m/s near the surface reads 0.26–0.61 decades high |

`wake_table(by="Wmin")` cannot set the threshold on yo-yo B: below 0.7 m/s only 4–5 depth bins of 50 m have both units on upcasts.

### Wake

Median ratios over 50 m bins, 200–1500 m, abs(W) > 0.8 m/s (`wake_ratios`), quartiles in parentheses:

| | CTD001 | yo-yo B |
|---|---|---|
| trailing/leading, down | 3.7 (2.0–11.7) | 1.9 (1.2–2.9) |
| trailing/leading, up | 8.6 (3.2–14.9) | 2.1 (1.0–3.4) |
| leading down/leading up | 0.86 (0.57–1.72) | 0.90 (0.65–1.09) |

Yo-yo B by height above bottom (`wake_table(by="hab")`), median over the 50 m depth bins in each class:

| HAB [m] | trailing/leading, down | trailing/leading, up | leading down/leading up | depth bins |
|---|---|---|---|---|
| 0–20 | 0.02 | 0.01 | 1.14 | 1 |
| 20–50 | 0.02 | 0.03 | 1.00 | 2 |
| 50–100 | 0.03 | 0.05 | 0.95 | 3 |
| 100–200 | 0.09 | 0.13 | 1.08 | 4–5 |
| 200–400 | 0.11 | 0.14 | 1.17 | 6–7 |

- The trailing unit reads high where the ocean is quiet and low where it is turbulent. Median trailing chi per thermistor below 300 m HAB is 1.4e-10 to 1.2e-9 K²/s and changes little with height. Median leading chi rises from 1.6–2.9e-9 at 200–300 m HAB to 2.7–6.9e-8 at 10–20 m. All three thermistors show this, in both directions. Below 100 m HAB the trailing median is under the leading median on each of the 15 casts.
- One reading is that the trailing thermistors measure the wake of the rosette, whose chi depends weakly on the ambient chi. This mechanism has not been tested.
- A trailing/leading ratio pooled over depth mixes both signs. Values near 1 do not show that the trailing unit is free of the wake.
- The two leading units agree within 17 % in every HAB class although they are different instruments sampling at different times. This agreement supports using the leading unit only (`product.clean`).

## FP07 response

The Matlab code pairs a double pole with τ0 = 5 ms. The README supports 5 ms with an inversion on mako2, an Epsi package of the same build as the minnows. That inversion (`fp07_tau_inversion_mako2_depl01.m`, in `MHA/epsifish/` next to `minnow_chi/` on the archive) fitted a single pole, |H|² = 1/(1 + (2πfτ)²), τ = τ0 U^-0.32, and did not try a double pole. `default` uses the model and value of the inversion since 2026-12-24.

- **Fit.** Single-pole τ0 that matches the t2 gradient spectra to a theoretical shape with ε from the shear probes. 4.5 ms for both the Batchelor and the Kraichnan shape with the fit starting at 0.1 kB, the script's default. This is 5.2 ms at 0.65 m/s.
- **Uncertainty.** Starting the fit at 0.03 or 0.2 kB gives 5.5–6.5 or 2.5–3.5 ms. With ε free as well, all six fits run to the upper edge of the ε range (8 × the measured ε) with τ0 of 12–20 ms, so the fit depends on the shear ε. One thermistor on one deployment, fall speeds 0.56–0.76 m/s (tercile medians). JC299 ran near 1 m/s.
- **Correction 1/|H|²** at 1 m/s and 20, 30, 50, 100 Hz: 1.3, 1.7, 3.0, 9.0 for the single pole at 4.5 ms, 2.0, 3.6, 12, 118 for the double pole at 5 ms.

Effect on JC299 yo-yo B (CTD014–028), same alignment, calibration, noise and kc, `ProductParams.default()` with `w_min` 0.4 m/s, leading unit, 114,938 segments with positive χ. The double-pole run reproduces the at-sea files (flags equal, χ within 3e-4).

| HAB [m] | median χ, double 5 ms | median χ, single 4.5 ms | median segment ratio | ratio of mean χ |
|---|---|---|---|---|
| 10–20 | 5.0e-8 | 2.3e-8 | 0.48 | 0.15 |
| 20–50 | 2.4e-8 | 1.2e-8 | 0.50 | 0.20 |
| 50–100 | 7.5e-9 | 4.5e-9 | 0.61 | 0.24 |
| 100–200 | 2.6e-9 | 1.8e-9 | 0.71 | 0.31 |
| 200–400 | 2.3e-9 | 1.6e-9 | 0.70 | 0.27 |
| 400–700 | 1.1e-9 | 8.5e-10 | 0.77 | 0.23 |
| 700–1000 | 2.9e-10 | 2.4e-10 | 0.84 | 0.50 |
| 1000–1500 | 3.7e-10 | 3.1e-10 | 0.84 | 0.42 |
| all | | | 0.73 | 0.23 |

- ε_χ and K_T of a segment change by the same factor as χ.
- Means change more than medians because the highest cutoffs have the largest corrections.
- A single pole with 5 ms gives an overall median ratio of 0.76.
- This comparison shows the sensitivity to the response. It does not test which response is right.

## Task 6 report: default switches on the RR2610 tow

Full tow, both units (`madeira/data/scratch/rr2610_minnow_full/task6/`, script and per-segment tables there). Product rules of `minnow_chi_product_RR2610.m:37–96` for every variant: low-SNR χ = max(χ_obs, 1e-13), QC no spike and Wmin ≥ 0.5 m/s, ε_χ from the 40 m gradients, geometric mean of passing thermistors, clean unit per direction. Ratios to `rr2610`, clean unit rows with finite χ. `noise_mean` is the `mean` estimator in the volt domain. `noise_mean_T` (temperature domain) is shown only for the ν bias of finding 8. `fp07_single` (τ0 = 5 ms) was not in `default` when this table was made. `default` here has the double pole.

| variant | HAB 0–20 m χ median / mean | 20–100 m | 100–300 m | > 300 m | all: χ median / mean | all: ε_χ median / mean | low-SNR share, all |
|---|---|---|---|---|---|---|---|
| `rr2610` (n) | 1,513 | 14,886 | 41,211 | 25,557 | 83,167 | | 0.156 |
| `noise_mean` | 0.56 / 0.04 | 0.95 / 0.44 | 0.96 / 0.45 | 0.99 / 0.88 | 0.97 / 0.87 | 0.94 / 0.31 | 0.182 |
| `noise_volts_p5` | 0.92 / 0.45 | 0.96 / 0.52 | 0.95 / 0.52 | 1.01 / 0.90 | 0.98 / 0.90 | 0.97 / 0.41 | 0.162 |
| `noise_mean_T` | 0.17 / 0.04 | 0.61 / 0.44 | 0.55 / 0.45 | 0.93 / 0.93 | 0.71 / 0.93 | 0.61 / 0.38 | 0.329 |
| `no_nan_max` | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 0.156 |
| `grad_fit40` | 0.78 / 0.97 | 0.97 / 0.97 | 0.96 / 0.94 | 0.97 / 0.89 | 0.96 / 0.89 | 0.97 / 0.85 | 0.156 |
| `F_bins` | 0.89 / 0.99 | 0.87 / 0.99 | 0.87 / 0.99 | 0.91 / 0.99 | 0.88 / 0.99 | 0.88 / 0.99 | 0.156 |
| `nu_seawater` | 1.01 / 1.01 | 1.01 / 1.01 | 1.01 / 1.01 | 1.00 / 0.99 | 1.01 / 0.99 | 1.01 / 1.00 | 0.156 |
| `fp07_single` | 0.96 / 0.04 | 0.94 / 0.21 | 0.94 / 0.23 | 0.92 / 0.07 | 0.94 / 0.07 | 0.94 / 0.10 | 0.156 |
| `default` | 0.39 / 0.03 | 0.74 / 0.43 | 0.76 / 0.44 | 0.85 / 0.81 | 0.79 / 0.81 | 0.76 / 0.29 | 0.182 |

- Means move with anything that changes the kc-at-cap segments of finding 9 (`noise_*`, `fp07_single`). Medians are the comparison to quote.
- ν on the voltage spectra 5.87–5.91 for all four thermistors.
- `F_bins` lowers median χ by 9–13 %, the single largest median change above 20 m HAB.
- `grad_fit40` lowers median χ by 22 % at HAB 0–20 m, where the 10 m and 40 m gradients differ most.
- HAB 0–20 m has 1,513 rows and a 32–37 % low-SNR share. Median χ there: `rr2610` 3.85e-12, `noise_mean` 2.15e-12, `default` 1.50e-12 K²/s, against 4.0–4.3e-12 for `rr2610` at 20–300 m. With a third of the rows at low SNR the median is close to the noise level, so the mean-noise estimate moves it most there.

## Validation log

| date | task | data | result |
|---|---|---|---|
| 2026-11-26 | reader | `modsom_00010` both units | fs 325.5203 / 325.5198 Hz (Matlab `align.log`: 325.5203 / 325.5198), 0 bad blocks |
| 2026-11-26 | task 2, `load.read_unit` | `modsom_00010` both units | fs 325.5203 / 325.5198 Hz, equal to the whole-tow Matlab fit to 4 decimals. Timestamp residual 0.29 ms rms for the hour, against 4.2 / 1.3 ms for the 41 h Matlab fit (`align.log`): over the whole tow the SOM millisecond clock wanders against the ADC sample clock. Re-check the residual on a full JC299 record. If it exceeds a few ms, a piecewise fit would be needed for the chi segment times |
| 2026-11-26 | task 3, `align.fit_lags` | Matlab `A(u).lagtab`, `Wd`, `Wu`, `t0` | c0, drift, dz, lag rms and kept-lag count reproduced to 1e-9 for both units |
| 2026-11-26 | task 3, `align.window_lags` | Matthew's `ctd24` + minnow1 `modsom_00009`–`00010` (window 5), minnow2 `00010`–`00011` (window 6) | minnow1 lag down/up +1.6189 / +1.8183 s (Matlab +1.623 / +1.822), minnow2 +1.7176 / −1.6526 s (+1.719 / −1.655). r equal to 3 decimals. All four 2–4 ms below Matlab, within the SOM timestamp wander of the 41 h Matlab time fit. Wd, Wu equal to 1e-3 |
| 2026-11-26 | task 3, sensitivity | minnow2 window 6 downcast, one hour of minnow data only (98 % window coverage) | lag +2.12 s against Matlab +1.72 s. The correlation is flat: abs(cc) 0.185 at 2.12 s, 0.179 at 1.72 s. Minnow2 trails in the wake on downcasts, so its dT/dt correlates worst (median r −0.17). With full coverage the port matches. **At sea:** trailing-direction lags of a unit are uncertain by ~0.4 s per window. On short stations (CTD_B, one cast) few windows constrain c0 and dz. Check the leading-direction lags alone and the lag table, not only the fit |
| 2026-11-26 | task 4, `calibrate.matchup` | RR2610 sample hours, Matthew's ctd24 and `A` | Matthew's `pdeep` on this matchup, p > 2500 dbar: rms 2.14 / 1.94 mdegC (minnow1 t1/t2), 1.46 / 1.36 (minnow2), against 1.1–1.3 for his whole-tow fit (`align.log`). Own poly2 below 2000 dbar from the two hours within 2.5 mdegC of his |
| 2026-11-26 | task 4, `calibrate.fit` default | DY203 station B, 24 Jan 07:10–12:59 | see the DY203 section: poly3 over 0–1800 dbar, `chi_factor` 0.983–1.013 below 250 dbar |
| 2026-11-26 | task 5, full tow, `rr2610` mode | all 41/42 files per unit (`madeira/data/scratch/rr2610_minnow_full/`), Matthew's ctd24, `A`, Profiles, Gridded, `test_full_tow` | 500,556 of 500,556 segments matched to 1 ms. z, W, k1, kc, χ_obs, var_Tz, ν, T equal to rtol 1e-3 (W with 1e-6 m/s floor for 6 resting segments), in practice ~1e-6. F, kB, χ_tau003, χ_tau008 within 2e-3 at the 99.9th percentile (through N2). kB_fit equal except 1 segment one grid step off. Flag bits 1, 2, 8, 32 agree ≥ 99.995 %, bit 4 only at kc = 3 k1. Run time 25 s read + 25 s chi per unit on elk |
| 2026-11-26 | task 5, sample hours | `modsom_00009`–`00011`, whole-tow noise from the fixture, `test_sample_hours` | medians of all quantities within 1e-3. Tails differ: the 2 h time fit is ~1 ms off the 41 h fit, which moves W by up to 1 % (99th percentile) in heave and shifts kc by a bin in some segments (χ_obs off by ×2 at the 99th percentile). **Per-segment χ is sensitive to ms timing and to U through kc. Averages are not** |
| 2026-11-26 | task 5, sample hours, own noise | 2 h noise percentile | χ_obs median ratio 0.91 to Matlab, 5th percentile 0.02: the 5th-percentile noise of 2 h is higher than that of 41 h. The noise floor depends on how many quiet segments the record has, one more reason for the `mean` estimator of task 6 |
| 2026-11-26 | quick lag check | `modsom_00010` + CTD hex `10_24_2026_08_11` via ctdproc | lag down/up minnow1 +1.54 / +1.79 s, minnow2 +2.00 / −1.75 s. Matlab tow medians +1.66 / +1.86, +2.11 / −1.66 |
| 2026-11-26 | task 6, `noise.record_noise` | `modsom_00009`–`00011` both units, Matthew's calibration, all 7,188 segments of each unit, no cast selection | ν = 5.92–5.97 for all four thermistors, scale 3.68–3.71. Scaled p5 equals the mean of the 60–140 Hz bins to 0.5 %. Quiet-segment (t1 − t2)/√2 spectra follow 4 sin²(πf/fs) sinc⁸ within 0.76–1.05 from 8 to 140 Hz, lie 1.3–2.5× above it at 5 Hz, 3.7–4.8× at 2 Hz and 12× at 1 Hz (red noise or incompletely cancelled signal, not separable here), and 1.3× above it at 155 Hz (above `fmax`). Integrated over 1–130 Hz the new noise is 3.49–3.60× the p5, and choosing the diff or the shape alternative changes that integral by under 1 %. The two alternatives differ only in the 1–5 Hz bins, so only segments with kc at a few cpm depend on the choice. On a one-thermistor unit (both DY203 units) the shape fallback leaves up to 12× the modeled noise in the 1 Hz bin |
| 2026-11-26 | task 6, full-tow ν | all 125,139 minnow1 t1 segments, `pdeep` | ν from the median/p5 spread over 60–140 Hz is 3.69 on the temperature spectra and 5.91 on the voltage spectra. Temperature spectra divided by each segment's slope² give 5.91. Over the full tow the temperature-domain spread mixes noise levels through the varying calibration slope (finding 8), so a temperature-domain `mean` estimator scales p5 by 6.26 instead of 3.7. Above 40 Hz that "mean noise" exceeds the median segment spectrum. The first full-tow switch run with `noise_domain="T"` cut χ_obs of the top 1 % of segments at HAB < 20 m by a median factor of 500. That run is superseded |
| 2026-12-17 | task 7, `product.product` `rr2610` | Matthew's `Seg` as input (N2, dTdz renamed to the fit40 columns), `test_minnow_product_rr2610` | `U` 250,278 and `Clean` 125,141 rows matched on unit and time. `nsens`, `flag`, `lowsnr` identical on every `Clean` row, 83,320 finite χ in both, χ within 5.5e-8 (the single precision of `Seg`). `chiH` the same 102,255 finite and NaN cells, values within 5.5e-8. A check with `w_min` 0.45 changes 3,190 rows and 1,768 `chiH` cells, so the comparison detects a QC change. `default` product on the same `Seg`: 929 thermistors dropped by the cap test, 7,205 of 68,736 clean rows at HAB < 400 m with the pair flag, 3,763 with χ ≤ 0 |
| 2026-12-17 | task 7, JC299 through the product | yo-yo A and B segment files from sea (`default` chi), `ProductParams.default()` with the deployment `slow_w` as `w_min`, against the at-sea `chi_on_profiles` 4 m bins | Bins with χ: A 0.863 at sea, 0.874 product. B 0.281 at sea, 0.305 product. No bin has χ at sea alone. Median per-bin log10(product/at sea) 0.000 in every depth band and direction, −0.022 on B upcasts at 500–1000 m. 10th percentile −0.36 to −0.85 on B upcasts, where the low-SNR share is 3–13 %: the product keeps the quiet segments `flag == 0` dropped. Downcasts 10th–90th percentile within ±0.2. Cap test drops 451 (A) and 693 (B) thermistors, so `default` chi does reach 100 Hz on JC299, unlike RR2610. Pair flag on 1.0 % of clean rows in both. ε_χ: median change 0.000, bins A 0.863 → 0.868, B 0.281 → 0.304. eps_B: median −0.123 (A) and −0.141 (B) decades, bins A 0.863 → 0.829, B 0.281 → 0.269, from the `epsB_ok` filter: at sea every fit counted, including fits with kB_fit beyond 2 kc |
| 2026-12-24 | task 8, `minnow.diagnostics` | JC299 CTD001 and yo-yo B segment files (CTD014–028) | `chi_profiles`, `wake_ratios` and `leading_speed_response` equal to the at-sea madcruise functions they replace to rtol 1e-10. `wake_table` and `sensor_ratios` are new, results in the JC299 section |
| 2026-12-24 | FP07 response of `default` | JC299 yo-yo B (CTD014–028) from the raw files | single pole, τ0 = 4.5 ms, against the double pole at 5 ms: median χ ratio 0.73, 0.48 at 10–20 m HAB. See the FP07 response section |
