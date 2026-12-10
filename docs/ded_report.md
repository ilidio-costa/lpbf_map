# DED-LB/p module for lpbf_map — development and validation report

Branch `feature/ded-lb`, based on `feature/calibration`. December 2026.

## 1. Summary

lpbf_map now has a module for **laser-beam directed energy deposition with blown powder** (DED-LB/p). It reuses the
package's moving-Gaussian conduction solution and its `DefectSuite` / `PrintabilitySpace` design. It adds the
physics that DED needs and L-PBF does not: beam attenuation by the powder stream, powder catchment, the energy spent
melting the caught powder, and mass added to the track. The outputs are track width, height, depth, dilution,
wetting angle and catchment efficiency. Calibration against measurements is optional, through `DEDCalibrator`.

Validation against the literature:

| Test | Result |
| --- | --- |
| Fully specified track, no calibration (Paulus et al. 2023, 3.5 kW, 24 g/min) | width −19 %, height +4 %, dilution 40 % vs 30 % |
| Ti-6Al-4V 25-track P × v grid, trends with no calibration (rank correlation) | width 0.95, depth 0.96, height 0.85 |
| Same grid: calibrated on 13 tracks, predicting the other 12 | width 19 %, height 15 %, depth 43 % mean absolute error |
| Wetting-angle bead model (opt-in), Case A at the measured 55° contact angle | bead width −4 % (was −19 %), height −4 %, dilution unchanged |

**Bottom line.** Without calibration the model predicts height well and width within about 20 % (underpredicted).
Depth is the weakest output once calibrated (overpredicted by about 30 %). This error pattern is what a
conduction-only model that ignores the energy going into the clad would produce. Section 6 lists what would fix it.

## 2. Development phases

| Phase | Deliverable | Status |
| --- | --- | --- |
| 1. Scope & architecture | DED as a subclass family of the L-PBF objects, so every downstream consumer works unchanged | done |
| 2. Process parameters | `DEDProcessParameters` (`ded_parameters.py`) | done |
| 3. Physics | `DEDMeltPool` + `solve_ded_point` (`ded_meltpool.py`) | done |
| 4. Defect criteria | `defects/ded.py` (5 criteria) + reuse of `LackOfFusionCriterion` | done |
| 5. Optional calibration | `DEDCalibrator` (`ded_calibration.py`), built on `MeltPoolCalibrator` | done |
| 6. Plots | `ded_plots.py`: track-geometry sweep, cross-section schematic | done |
| 7. Tests | `tests/test_ded.py` (15 tests); full suite 72/72 passing | done |
| 8. Literature review | §4 | done |
| 9. Validation | `examples/ded_validation/` (data, script, figures, `metrics.json`) | done |
| 10. Report | this file | done |
| 11. Wetting-angle bead model | `bead_width_model='wetting'` + `contact_angle`; §5.3 | done |

## 3. Model

### 3.1 Objects

```python
from lpbf_map import Material, DEDProcessParameters, DEDMeltPool, PrintabilitySpace
from lpbf_map.defects import (DefectSuite, InsufficientDilutionCriterion, ExcessiveDilutionCriterion,
                              WettingAngleCriterion, LackOfFusionCriterion)

params = DEDProcessParameters(laser_power=P_grid, scan_speed=v_grid,          # W, m/s
                              beam_radius=0.6e-3, powder_spot_radius=1.0e-3,  # m, 1/e² radii
                              powder_feed_rate=5 / 6e4,                       # kg/s (5 g/min)
                              hatch_spacing=1.0e-3)                           # track offset
pool = DEDMeltPool(material, params)            # bead_profile='circular', depth_model='conduction'
pool.width, pool.track_height, pool.depth, pool.dilution, pool.catchment_efficiency

suite = DefectSuite()
suite.add(1, InsufficientDilutionCriterion(0.10))
suite.add(2, ExcessiveDilutionCriterion(0.50))
suite.add(3, WettingAngleCriterion(90))
suite.add(4, LackOfFusionCriterion())           # uses the predicted track height as the layer thickness
PrintabilitySpace(pool, suite).plot_2d()
```

The main design choice: in DED the layer is **not** spread in advance. `layer_thickness` therefore becomes an
optional machine z-increment, and the track height is a model **output**. When no z-increment is given,
`DEDMeltPool.get_property('layer_thickness')` returns the predicted height. That is why the existing L-PBF
lack-of-fusion overlap criterion works for multi-track DED without changes.

### 3.2 Physics per operating point

1. **Beam attenuation by the powder** (Beer–Lambert with the geometric cross-section):
   τ = 3ṁL / (4ρ r_p v_p π r_s²), transmitted fraction T = e^(−τ). This is off unless `interaction_length` is given.
2. **Energy absorbed by the particles in flight:** Q_p = A_p·P·(1 − T).
3. **Catchment** of a Gaussian powder stream inside the melt-pool width: η = 1 − exp(−W²/2r_s²).
4. **Net power that drives the pool:** A·P_eff = A·P·T + η·Q_p − η·ṁ·[c_p(T_m − T_0) + L_f]. P_eff goes into the
   existing Rubenchik / Eagar-Tsai solution.
5. η and W depend on each other, so they are solved together by damped fixed-point iteration (monotone, converges
   in a few steps). Depth is computed once, at the converged state.
6. **Bead:** cross-section A_c = ηṁ/(ρv) with chord W. The profile is a circular arc (default) or a parabola, and
   the height h follows from A_c and W.
7. **Dilution** D = d/(d + h) and **wetting angle** θ = 2·atan(2h/W) (circular profile).

Two choices were made during development, each backed by a test or a measurement:

- **Depth uses the conduction (Eagar-Tsai) solution by default, not the L-PBF hybrid.** At DED scan speeds
  α/v ≫ a, and the Gladush-Smurov log term then predicts deep melting even where the conduction solution has no
  melt at all. For Ti-6Al-4V at 150 W, 5 mm/s and a = 0.5 mm, the hybrid gives a 0.22 mm depth while
  Eagar-Tsai gives no pool. DED intensities are far below the keyhole threshold, so the hybrid is opt-in
  (`depth_model='hybrid'`).
- **Bead width can come from wetting instead of the isotherm** (`DEDMeltPool(bead_width_model='wetting')` with
  `DEDProcessParameters(contact_angle=θ)`). The liquid bead spreads until it meets the substrate at θ:
  W_bead = max(W_iso, W(A_c, θ)), where for a circular arc W = 2 sinθ · sqrt(A_c / (θ − sinθ cosθ)).
  Powder that lands on the spread bead is caught, so catchment uses W_bead. `width` stays the substrate
  fusion width (which is what inter-track bonding depends on), and the bead is reported as `bead_width`.
  This is the mass-balance / wetting-angle route used in analytical clad-geometry models, chosen because it
  adds one physically measurable number instead of a fitted conductivity factor.
- **The material is extended with `latent_heat_fusion`** (optional, J/kg). It is part of the powder-melting energy
  sink. If it is missing, the sink uses sensible heat only.

### 3.3 Calibration (optional)

`DEDCalibrator` fits any subset of `absorptivity`, `beam_radius_scale`, `powder_spot_scale`, `powder_feed_scale`,
`conductivity_scale` (the Marangoni effective-conductivity correction) and `depth_scale`. It fits them against
width, depth, height and/or catchment, using the same MAP + Laplace machinery as `MeltPoolCalibrator`.
`DEDCalibrator.model(theta, values)` returns the calibrated `DEDMeltPool`.

**Fix to the shared calibrator (affects `MeltPoolCalibrator` too).** SciPy's Nelder-Mead perturbs parameters that
start at zero by only 2.5·10⁻⁴. Every log-scaled parameter (all the `*_scale` ones) starts at z = 0, so the
optimiser hardly moved them. In the first Ti-6Al-4V run, three of four parameters came back at 1.00 ± 0.002.
`fit()` now builds an explicit initial simplex (`initial_step=0.3`), and the iteration cap scales with the number
of parameters. The existing calibration tests still pass, but L-PBF calibrations with `beam_radius_scale` or
`depth_scale` should be re-run, because their earlier results may have been stuck at the start value.

## 4. Literature review: validation data

What the validation needs from a source: per-track P, v, ṁ, beam size and powder-stream size, plus measured width,
height and depth. Most DED single-track papers report results **only as figures or regressions**, so few can be
used without digitising plots.

| Source | Material | Data available | Used for |
| --- | --- | --- | --- |
| Paulus et al., *J. Manuf. Mater. Process.* 7 (2023) 86, doi:10.3390/jmmp7030086 | VDM Alloy 780 on 316L | Full setup (4 mm powder focus, beam matched, 16 mm standoff, 53–100 µm powder); one fully reported track: 3500 W, 612 mm/min, 24 g/min → W 5.25 mm, h 1.38 mm, dilution 30 % | **Case A**: calibration-free absolute test |
| *Metals* 11 (2021) 887, doi:10.3390/met11060887 | Ti-6Al-4V on Ti-6Al-4V (InssTek) | 25 tracks, 200–600 W × 0.3–1.5 m/min: FZ width, FZ "length", deposited height. **Beam size and feed rate not reported** | **Case B**: trends + calibrate-then-predict |
| Donadello et al., arXiv:2103.12103 | 316L | Property set for LMD modelling (ρ, c_p, T_m, L_f = 300 kJ/kg, A = 0.35); catchment of 0.05–0.15 at stationary state on a three-jet nozzle | Material inputs for Case A; plausibility of low catchment |
| Maffia et al., *IJAMT* (2023), doi:10.1007/s00170-023-12196-1 | IN718 | 240-track factorial; catchment 75–90 % at optimised settings; tables not in the text | Catchment plausibility range |
| ABA-cladding review, *J. Laser Appl.* 35 (2023) 012025 | various | Compiled catchment efficiencies from about 4 % to 80 % across studies | Catchment plausibility range |
| Huang, Khamesee & Toyserkani, *Addit. Manuf.* 12 (2016) 90 | IN625 | Analytical powder-fed model; 6–8 % error on width/height/catchment | Benchmark for analytical-model accuracy (paywalled; data not used) |
| Mazzucato et al., *Metals* 9 (2019) 1160 | 316L | 1 mm spot, 0.042 g/s; tracks reported graphically | Not used (no tabulated data) |
| High-power IN718 cladding, PMC10856283 | IN718 | 4.2–5.4 kW, 4 mm spot; graphical results only | Not used |

The best next source is the authors' raw data from Maffia et al. (240 tracks with catchment), or digitised
figures from Huang et al. 2016, which is the closest analytical-model peer.

## 5. Validation results

All numbers come from `examples/ded_validation/run_validation.py` → `results/metrics.json`.

### 5.1 Case A — fully specified track, no calibration

Inputs: 316L-like properties (Donadello), k = 25 W/(m·K) (assumed high-temperature mean), A = 0.35.
r_s = beam radius = 2 mm (4 mm powder focus).

| | Measured | Model | Error |
| --- | --- | --- | --- |
| Width | 5.25 mm | 4.23 mm | −19 % |
| Height | 1.38 mm | 1.43 mm | +4 % |
| Dilution | 30 % | 40 % | +10 pts |
| Catchment | n/a | 0.89 | (paper: "nearly complete deposition") |

One-at-a-time sensitivity of the assumed inputs:

| Change | Width (mm) | Height (mm) | Dilution | Catchment |
| --- | --- | --- | --- | --- |
| baseline | 4.23 | 1.43 | 0.40 | 0.89 |
| k = 20 / 30 | 4.50 / 3.96 | 1.40 / 1.45 | 0.44 / 0.37 | 0.92 / 0.86 |
| A = 0.30 / 0.40 | 3.66 / 4.69 | 1.46 / 1.38 | 0.33 / 0.47 | 0.81 / 0.94 |
| r_s = 1.5 / 2.5 mm | 4.11 / 4.37 | 1.57 / 1.24 | 0.37 / 0.46 | 0.98 / 0.78 |
| attenuation on (L = 16 mm) | 4.07 | 1.44 | 0.38 | 0.87 |
| parabolic bead | 4.23 | 1.55 | 0.39 | 0.89 |

No reasonable single input closes the width gap and the dilution gap together. A higher A widens the track but
raises dilution. The usual explanation is Marangoni flow, which spreads the pool sideways more than it deepens it,
and that is outside a conduction model. Caveats: one track only, and the powder (alloy 780) is not the substrate
(316L), while the model uses one material.

![Case A](../examples/ded_validation/results/paulus_point.png)

### 5.1b Case A with the wetting-angle bead model

The measured bead (W 5.25 mm, h 1.38 mm) has a circular-arc contact angle of 2·atan(2h/W) = 55.5°.

| Contact angle | Bead width | Fusion width | Height | Depth | Dilution | Catchment |
| --- | --- | --- | --- | --- | --- | --- |
| isotherm model | 4.23 mm | 4.23 mm | 1.43 mm | 0.97 mm | 0.40 | 0.89 |
| 40° | 6.25 mm | 4.09 mm | 1.14 mm | 0.91 mm | 0.44 | 0.99 |
| 50° | 5.43 mm | 4.12 mm | 1.27 mm | 0.92 mm | 0.42 | 0.98 |
| **55.5° (measured)** | **5.05 mm (−4 %)** | 4.14 mm | **1.33 mm (−4 %)** | 0.93 mm | 0.41 | 0.96 |
| 60° | 4.75 mm | 4.16 mm | 1.37 mm | 0.94 mm | 0.41 | 0.94 |
| ≥ 70° | 4.23 mm | 4.23 mm | 1.43 mm | 0.97 mm | 0.40 | 0.89 |

The width error drops from −19 % to −4 % and dilution does not move (40 → 41 %). That is the signature the
spreading hypothesis predicted: spreading explains the bead width, and the depth/dilution error has a
different cause. Caveat on independence: the angle comes from the same track, so what this tests is the
deposited mass (model 4.70 mm² vs measured 5.09 mm², −8 %) and the circular-arc assumption, not a blind
width prediction. Any angle in 50–60° gives width within ±10 %.

![Case A wetting sweep](../examples/ded_validation/results/paulus_wetting_sweep.png)

### 5.2 Case B — Ti-6Al-4V grid (Metals 2021)

**Trends, no calibration.** Placeholder machine settings were used (beam and powder radius 0.5 mm, 3 g/min,
library Ti-6Al-4V, L_f = 286 kJ/kg assumed). Spearman rank correlations with the measurements: width 0.95, depth 0.96,
height 0.85. These do not depend on the unknown scales, and they show the model orders the 25 tracks correctly.
Three of the 200 W tracks melt in the experiment but not in the uncalibrated model.

**Calibrate on 13 tracks (checkerboard), predict the other 12.** Only the machine settings the paper leaves out
are fitted (beam size, powder-stream size, feed rate), plus absorptivity. No model-form correction is used.

| Fitted | MAP | 95 % CI (Laplace) | Read as |
| --- | --- | --- | --- |
| absorptivity | 0.69 | 0.68–0.70 | plausible for a Ti melt pool |
| beam radius | 0.42 mm | (scale 0.83–0.87) | plausible for a small DED head |
| powder-stream radius | 2.0 mm | (scale 3.9–4.3) | stream much wider than the beam |
| feed rate | 17.7 g/min | (scale 5.4–6.4) | with catchment 2–25 % |

| Held-out error | MAPE | Bias |
| --- | --- | --- |
| Width | 18.5 % | −19 % |
| Height | 15.2 % | +5 % |
| Depth | 43.3 % | +28 % |

The fit's message is that this machine works in a **low-catchment regime** (powder stream about 5× wider than the
beam). That explains why measured height keeps rising with power at fixed speed: catchment ∝ W² is not saturated.
Low catchment values are reported in the literature (Donadello: 0.05–0.15), so this is physically defensible. It is
still an inference, because the paper reports neither the feed rate nor the spot size. The Laplace CIs are
narrower than the real uncertainty, since the parameters trade off against each other.

**Adding the conductivity correction** cuts the held-out error to 7 % / 9 % / 15 % (width / height / depth). It does
so with k_eff = 0.13·k, a feed rate of 61 g/min and a 4.4 mm stream radius. These values are not physical: Marangoni
flow should *raise* effective k. The extra freedom is absorbing model-form error, so **this variant is rejected**.
It is reported only as a warning about over-fitting.

**Wetting model on Case B.** With the contact angle fitted as one more parameter (start 60°), the fit drives it
to 139°. At that angle the bead never spreads past the fusion width, and the held-out errors stay where they
were (width 19 %, height 15 %, depth 42 %). Two readings, both informative:
- The measured Ti-6Al-4V beads are taller than their fusion-zone width at slow speeds (h 1.09 mm on a
  0.97 mm FZ at 200 W, 0.3 m/min). Taken at face value that is a contact angle above 90°, so these small,
  low-catchment beads did not spread. The contact angle is therefore **not a universal constant**: it depends
  on the alloy and on the process, and needs one measured cross-section per alloy and process window.
- The Case B width target is the substrate fusion width, which spreading does not change. Its −20 % bias is
  therefore *not* explained by bead spreading; a remaining candidate is Marangoni widening of the substrate
  pool itself (or the unknown beam size).

![Ti-6Al-4V trends](../examples/ded_validation/results/ti64_trends.png)
![Ti-6Al-4V parity](../examples/ded_validation/results/ti64_parity_calibrated.png)

## 6. Interpretation and limits

- **Height** is the most reliable output (Case A +4 %, Case B 15 %). It is mostly mass balance plus catchment, and
  those are first principles.
- **Width is underpredicted by about 20 % in both cases** with the default isotherm bead. In Case A the cause
  is bead spreading: the wetting-angle model brings the error to −4 % at the measured contact angle. In
  Case B the measured width is the fusion width, which spreading does not touch, and that bias remains.
- **Depth/dilution is overpredicted** (Case A +10 pts, Case B +28 %). The model computes the depth on a bare
  surface. In reality the growing clad sits between the beam and the substrate and absorbs part of the energy.
  Case B also reads the paper's undefined "length of FZ" as depth.
- Not modelled: heat build-up in walls and multi-layer parts (combine with `ThermalHistory` or a raised
  `ambient_temperature`), non-Gaussian or multi-jet streams (approximated by an equivalent r_s), and closed-loop
  power control (InssTek's DMT adjusts power from a height sensor, so the nominal powers in Case B may not be the
  delivered ones).

## 7. Recommended next steps

1. **Clad shielding of the substrate**: split the absorbed power between the clad and the substrate by area. This
   is the most likely fix for the depth/dilution overprediction and is roughly a day of work.
2. **A contact-angle estimate that needs no measurement.** For example, the angle at which the spreading front
   freezes, from the time the pool stays liquid versus a capillary spreading speed. Until then, use one measured
   cross-section per alloy and process window. If the fusion-width bias persists on better data, try an
   anisotropic conductivity scaled from the Marangoni number.
3. **Better data**: ask Maffia et al. (Politecnico di Milano) for the 240-track IN718 data, which include catchment.
   Your friend's own alloy single tracks would be the most useful of all: report spot size, powder-stream size and
   feed rate with every track.
4. A Ni-superalloy and a 316L entry in the material database, with `latent_heat_fusion`, so the DED examples do
   not need custom materials.
5. An example notebook (`examples/09_DED_Printability.ipynb`) once the API settles.

## 8. Files

```
src/lpbf_map/ded_parameters.py     DEDProcessParameters
src/lpbf_map/ded_meltpool.py       DEDMeltPool, solve_ded_point, catchment_from_width, bead_height,
                                   bead_width_from_angle
src/lpbf_map/ded_calibration.py    DEDCalibrator
src/lpbf_map/ded_plots.py          plot_track_geometry, plot_cross_section
src/lpbf_map/defects/ded.py        5 DED criteria
src/lpbf_map/calibration.py        + DED priors, SUPPORTED per calibrator, explicit Nelder-Mead simplex
src/lpbf_map/materials.py          + latent_heat_fusion (optional)
src/lpbf_map/units.py              + DED units
tests/test_ded.py                  15 tests
examples/ded_validation/           data (CSV), run_validation.py, results/ (figures, metrics.json)
```
