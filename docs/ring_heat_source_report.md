# Ring-shaped heat source in lpbf\_map: principles, equations and results

Dec 9, 2026 · Ilídio Costa

lpbf\_map now models a ring-shaped (annular) laser beam with the Eagar-Tsai conduction solution, extended from a Gaussian spot to a Gaussian-blurred ring with an optional centre spot. With the same total power, a ring spreads the energy over a circumference of about 2πR. In Ti64 at 400 W and 1 m/s, a ring of R = 150 µm gives a pool 1.8 times wider and half as deep as the Gaussian, with a vapour zone 9 µm deep instead of 64 µm.

## Scope

The work is on branch [feature/ring-beam](https://github.com/ilidio-costa/lpbf_map/tree/feature/ring-beam), one commit on top of `feature/calibration`. The Gaussian `MeltPool` is unchanged, and all 67 tests pass.

| Module | Contents |
| --- | --- |
| `ring_meltpool.py` | `RingMeltPool`: temperature field, dimensions, depth profile, flanks, defect indicators, solidification |
| `ring_meltpool_plots.py` | Top view, side view, transverse cross section |
| `ring_printability.py` | `RingPrintabilityMap`: power × speed maps in the `PrintabilitySpace` style |
| `tests/test_ring_meltpool.py` | 16 tests, including agreement with the Gaussian code at R = 0 |
| `examples/14_Ring_Heat_Source.ipynb` | Walkthrough of the ring source |
| `examples/15_Gaussian_vs_Ring.ipynb` | Comparison between heat sources |
| `examples/16_Ring_Literature_Validation.ipynb` | Case study against three published experiments (section 9) |

Sections 2 to 6 give the model, section 7 the numerics and checks, section 8 the comparison with a Gaussian beam, and section 9 a case study against published experiments. The derivations are in Annex A.

## Heat source

The beam is modelled as a circle of radius R whose line is blurred by the same Gaussian kernel as the library's spot, with 1/e radius a (`beam_radius`). Its incident surface flux is

```latex
q(r) = \frac{P}{\pi a^{2}} \exp\!\left(-\frac{r^{2}+R^{2}}{a^{2}}\right) I_{0}\!\left(\frac{2rR}{a^{2}}\right)
```

where I₀ is the modified Bessel function of the first kind and A·q is the absorbed flux. The flux integrates to P for every R, and R = 0 gives back the Gaussian spot exactly (Annex A.1). Peak intensity drops fast with R: at a = 40 µm it is 11.5% of the Gaussian peak at R = 100 µm, 7.6% at 150 µm and 4.5% at 250 µm. For R ≫ a the ring peak tends to P / (2π^{3/2} R a), the Gaussian peak times a / (2√π R).

An optional centre spot carries a fraction f of the power, and the ring the rest. The heat equation is linear here, so the two temperature rises add.

| Parameter | Symbol | Argument | Unit |
| --- | --- | --- | --- |
| Ring radius | R | `ring_radius` | m |
| Blur of the ring line (1/e radius) | a | `parameters.beam_radius` | m |
| Centre spot power fraction | f | `center_power_fraction` | – (0 ≤ f < 1) |
| Centre spot radius | a\_c | `center_radius` (default a) | m |

The blur a follows the convention of the existing Eagar-Tsai integrand, flux ∝ exp(−r²/a²), so a is the **1/e** radius. The repo's `naming_conventions.md` calls `beam_radius` the 1/e² radius. A measured 1/e² radius w should therefore be entered as a = w/√2, for the Gaussian and the ring alike.

## Temperature field

The ring keeps the Eagar-Tsai form: only the lateral factor of the integrand changes. Following Eagar and Tsai, the part is a semi-infinite body with constant properties and an insulated top surface, and the source moves at speed v in +x. In the frame of the beam (x < 0 behind it, z < 0 into the part), the temperature rise is

```latex
T - T_{0} = \frac{A P}{\pi k} \sqrt{\frac{\alpha}{\pi}} \int_{0}^{\infty} \frac{2}{d(u)} \exp\!\left(-\frac{(\rho-R)^{2}}{d(u)} - \frac{z^{2}}{4\alpha u^{2}}\right) \tilde{I}_{0}\!\left(\frac{2\rho R}{d(u)}\right) \mathrm{d}u
```

```latex
d(u) = a^{2} + 4\alpha u^{2}, \qquad \rho = \sqrt{(x + v u^{2})^{2} + y^{2}}, \qquad \tilde{I}_{0}(\xi) = e^{-\xi} I_{0}(\xi)
```

Here u = √s, where s is the time since the source passed, A the absorptivity, k the thermal conductivity and α the diffusivity. The substitution u = √s removes the s^(−1/2) singularity of the kernel, as in the library's Gaussian solver.

The physical reading is simple. Heat released s seconds ago by a blurred ring of width a has diffused into a blurred ring of width √d, centred where the beam was, a distance vs behind the current position. Depth enters only through the one-dimensional factor exp(−z²/4αs). The scaled Bessel function Ĩ₀ (`scipy.special.i0e`) keeps the product finite when 2ρR/d is large.

- **R = 0:** Ĩ₀(0) = 1 and ρ − R = ρ, which is exactly the library's Eagar-Tsai integrand (Annex A.3).
- **Centre spot:** the centre spot is the same integral with R = 0, radius a\_c and power fP, and the ring term uses power (1 − f)P.

The derivation is in Annex A.2.

## Melt pool geometry

The ring pool is measured from envelopes of the temperature field, so nothing assumes where the hottest or deepest point is. The Gaussian solver searches the centreline, and that fails for a ring: at 1100 W, 1.5 m/s and R = 250 µm the surface peak sits on the ring, about 160 µm off-centre. Near the threshold the centreline may not melt at all while two side tracks do.

| Quantity | Definition |
| --- | --- |
| Length L | Extent in x where max over y of T(x, y, 0) ≥ T\_m |
| Width W | 2 × the outermost y where max over x of T(x, y, 0) ≥ T\_m |
| Depth profile d(y) | Deepest z where max over x of T(x, y, z) ≥ T\_m, at each y |
| Depth D | max d(y) |
| Centre depth | d(0), the valley between the flanks |
| Gap width | Unmelted strip on the surface centreline after the pass (0 if continuous) |
| Vapour depth | Deepest z where max over x of T ≥ T\_b |

The envelope max over x of T(x, y, z) is the peak temperature each point reaches while the beam passes. Its T\_m contour is the fusion line a polished transverse section would show, which is why d(y) is the central object for the ring.

The extents are found on a coarse grid, which grows until the melted region no longer touches its edges. They are then refined on a zoomed grid with linear interpolation of the T\_m crossings. Each dimension solve takes about 0.6 s.

**Flanks.** A ring heats along a line about 2a wide, so each side of the pool behaves like a narrow track, whatever the total width. The profile d(y) is split into lobes in three steps:

1. Lobe cores are the connected regions where d(y) > ½ max d.
2. Neighbouring cores are separated at the shallowest point between them, a one-dimensional watershed.
3. Each lobe extends over the melted part (d > 0) of its partition.

A U-shaped pool gives one lobe across the full width. A strongly W-shaped or split pool gives two, and a strong centre spot can give three. Each flank carries its centre, extent, depth and aspect ratio D/W.

## Defect indicators

The ring indicators keep the library's criteria but apply them to the parts of the pool that behave like a track. A ring inflates the overall width, so overall W/D or W/L would almost never flag a defect. `defect_indicators()` returns the values below, and `RingPrintabilityMap` classifies each grid point with them. On overlap the lowest id wins, as in `DefectSuite`: balling, then lack of fusion, then keyhole.

| Defect | Indicator | Flagged when | Basis |
| --- | --- | --- | --- |
| Lack of fusion | Overlap depth D\_ov(h) = min over y of max over k of d(y − kh) | D\_ov / t < 1 | Seede et al. overlap idea, with the real profile instead of an ellipse |
| Balling | πw/L, with w the width of one surface track | πw/L ≤ √(2/3) | Yadroitsev et al. stability criterion |
| Keyhole (proxy) | Deepest flank D/W | D/W > 1/2.3 | W/D < 2.3, the article's calibrated threshold, applied per flank |
| Keyhole (proxy) | Vapour depth / a | > 1 | Proposed here, not calibrated |

**Lack of fusion.** Identical tracks are placed every hatch spacing h and the deepest melt at each y is kept. Fusion holds if the shallowest point of that combined profile still reaches the layer thickness t. This catches the centre valley of a ring, which a single depth value misses. For an elliptical profile the test reads (h/W)² + (t/D)² ≤ 1, which differs from Seede's (h/W)² + t/(t + D) < 1 (Annex A.6). The two can disagree even for a Gaussian: in section 8 they give 22% and 8% safe area for the same beam.

**Balling.** A split pool has two thin surface tracks of width w = (W − gap)/2. A continuous one has a single track, w = W.

**Keyhole.** The article's validation found W/D < 2.3 closest to experiments for Ti64, within the reported range of 1.5 (Johnson et al.) to 2.75 (Sheikh et al.). Here it is applied to the deepest flank. The vapour-depth test flags when the zone above the boiling temperature reaches deeper than the blur radius. It mirrors the library's depth-to-beam-radius criterion, D > 2a, but uses the boiling isotherm. Neither keyhole threshold has been checked against ring-beam data, so the flag means vapour-recoil risk, not a validated keyhole boundary. A conduction model also cannot deepen the pool once a keyhole forms, so depths in that region are lower bounds.

## Solidification

Solidification conditions are taken where each point of the section freezes for the last time. Under the ring centre a point can melt under the front of the ring, freeze in the cooler centre and melt again under the rear. Only the final freezing sets the grains, so the solver keeps the trailing-most T = T\_m crossing at each (y, z):

```latex
x_{f}(y, z) = \min\{\, x : T(x, y, z) \ge T_{m} \,\}
```

The crossing is bracketed on a grid of 160 points in x and refined by 40 bisection steps. The gradient there is computed by central differences with step 10⁻³ a. The quantities are those of the library's `solidification.py`, after Kurz and Fisher:

```latex
G = |\nabla T|, \qquad R = v \, \frac{\partial T / \partial x}{|\nabla T|}, \qquad \dot{T} = G R = v \, \frac{\partial T}{\partial x}, \qquad \mathbf{n} = \frac{\nabla T}{|\nabla T|}
```

R is the speed of the solidification front along its normal, and G/R is the morphology factor. Where a material carries the constants, the library also evaluates Hunt's columnar-to-equiaxed transition in the form of Gaumann et al., and a cell spacing a\_s (G·R)^(−n\_s). The ring reuses the same container (`SolidificationField`) and the same plots: fields, G–R map and schematic microstructure.

The derivation of R and the cooling rate is in Annex A.5. None of the library materials carries CET constants, so for Ti64 the G–R map has no CET boundaries and the microstructure is columnar only. Statements about equiaxed tendency below rely on G/R alone and are qualitative.

## Numerics and verification

The ring solver reproduces the library's Gaussian results to within 0.02% at R = 0, and matches an independent adaptive quadrature to better than 10⁻⁷.

**Quadrature.** Each point uses 160-node Gauss-Legendre quadrature in u over a window \[u\_lo, u\_hi\]. The window covers the times when the blurred ring can still overlap the point: |x + vs| ≤ R + 5√d(s). The upper bound is found by three fixed-point iterations, since d grows with s:

```latex
s_{hi} = s_{0} + \frac{R + 5\sqrt{d(s_{hi})}}{v}, \qquad s_{lo} = \max\!\left(0, \frac{-x - R - 5\sqrt{d(s_{hi})}}{v}\right), \qquad s_{0} = \max\!\left(0, -\frac{x}{v}\right)
```

Outside the window the lateral factor is below exp(−25) ≈ 10⁻¹¹ of its peak. The field is evaluated on whole arrays, in blocks of 4000 points, using the symmetry in y. A 144-point printability map takes about 40 s on two cores, and about 100 s with solidification.

| Check | Result |
| --- | --- |
| Field vs adaptive quadrature (`scipy.integrate.quad`, rtol 10⁻¹⁰), 3 parameter sets × 4 points | relative error < 10⁻⁷ |
| Field at R = 0 vs library Eagar-Tsai | relative error < 10⁻⁵ |
| L, W, D at R = 0 vs `MeltPool` (250 W, 1 m/s) | within 0.02% |
| G, R, cooling rate at R = 0 vs `MeltPool` solidification | median difference 10⁻⁴ |
| Flux normalisation, R = 0 to 250 µm | integrates to P (1100.0 W) |
| Unit tests | 16 ring tests, 67 in total, all passing |

## Gaussian vs ring: results for Ti64

At equal power a ring gives a wider, shallower pool with a much smaller vapour zone, and it moves the processing window to higher power. All results are for Ti64 from the library, with a = 40 µm, t = 40 µm and pure conduction, taken from notebook 15. Two Gaussian references are used: the library's `MeltPool` (Rubenchik length and width, depth from the larger of Eagar-Tsai and Gladush-Smurov) and the ring solver at R = 0 (pure Eagar-Tsai).

**Same process point, 400 W and 1 m/s.** Peak intensity falls to 7.6% of the Gaussian at R = 150 µm. The pool becomes 1.8 times wider and half as deep, and the zone above boiling shrinks from 64 to 9 µm deep.

| Source | Peak intensity / Gaussian | L (µm) | W (µm) | D (µm) | Centre depth (µm) | Vapour depth (µm) |
| --- | --- | --- | --- | --- | --- | --- |
| `MeltPool` (Gaussian, library) | 1 | 687 | 215 | 100 | 100 | – |
| Ring solver, R = 0 | 1 | 687 | 215 | 99 | 99 | 64 |
| Ring, R = 100 µm | 0.115 | 648 | 302 | 76 | 76 | 30 |
| Ring, R = 150 µm | 0.076 | 565 | 384 | 49 | 48 | 9 |
| Ring, R = 250 µm | 0.045 | 485 | 554 | 23 | 9 | 0 |

![Transverse cross sections of the peak temperature for the Gaussian and rings of 100, 150 and 250 µm at 400 W and 1 m/s; orange melted, dark red above boiling, dotted line the 40 µm layer](../examples/plots/gauss_vs_ring_sections.png)

*Figure 1. Peak temperature reached in the transverse section, 400 W and 1 m/s. Orange: melted; dark red: above boiling; dotted: 40 µm layer.*

**Ring radius.** Width grows almost linearly once R exceeds about 2a, while depth falls. Above about 175 µm the centre falls behind the flanks and the pool turns W-shaped. At 400 W, the pool then stops reaching the 40 µm layer.

![Width and depth against ring radius at 400 W and 1 m/s](../examples/plots/gauss_vs_ring_radius_sweep.png)

*Figure 2. Width (left) and maximum depth, centre depth and vapour depth (right) against ring radius, 400 W and 1 m/s.*

**Melting threshold.** At 1 m/s the ring needs about 200 W to melt at all, against under 100 W for the Gaussian. Its width then jumps straight to about 320 µm, because the whole ring melts at once.

**Printability.** The maps cover 50–700 W and 0.3–2.5 m/s on a 12 × 12 grid, with an 80 µm hatch. That hatch gives the Gaussian a processing window; a ring pool is wider and would tolerate a larger one.

| Map | Safe | Balling | Lack of fusion | Keyhole |
| --- | --- | --- | --- | --- |
| Gaussian, library criteria | 22% | 32% | 14% | 33% |
| Gaussian (R = 0), ring indicators | 8% | 32% | 23% | 37% |
| Ring R = 150 µm, ring indicators | 30% | 0% | 59% | 11% |

![Printability maps: Gaussian with library criteria, Gaussian with ring indicators, ring of 150 µm with ring indicators](../examples/plots/gauss_vs_ring_printability.png)

*Figure 3. Printability maps on the same grid: Gaussian with library criteria (left), Gaussian with ring indicators (centre), ring R = 150 µm (right).*

With the same method (rows 2 and 3), the ring nearly quadruples the safe area. It removes balling entirely and limits keyhole risk to slow speeds above about 350 W. Its window sits at higher power, bounded below by lack of fusion. Rows 1 and 2 use the same beam, so their gap comes from the method alone: near the lack-of-fusion boundary the profile-overlap test is stricter than Seede's, and the vapour-depth proxy adds keyhole area. Beam shapes should therefore be compared with the same method.

**Solidification, 400 W and 1 m/s.** The ring freezes faster and at lower G/R, which suggests more equiaxed growth. That is qualitative only, without CET constants for Ti64.

| Source | Mean G (K/m) | Mean R (m/s) | Mean cooling rate (K/s) | Mean G/R (K·s/m²) |
| --- | --- | --- | --- | --- |
| `MeltPool` (Gaussian, library) | 1.10 × 10⁷ | 0.29 | 2.2 × 10⁶ | 9.7 × 10⁷ |
| Ring solver, R = 0 | 1.10 × 10⁷ | 0.29 | 2.2 × 10⁶ | 9.4 × 10⁷ |
| Ring, R = 100 µm | 1.16 × 10⁷ | 0.30 | 2.5 × 10⁶ | 8.5 × 10⁷ |
| Ring, R = 150 µm | 1.14 × 10⁷ | 0.39 | 3.3 × 10⁶ | 6.3 × 10⁷ |
| Ring, R = 250 µm | 1.74 × 10⁷ | 0.46 | 6.8 × 10⁶ | 8.2 × 10⁷ |

**Centre spot.** At R = 150 µm, putting 20 to 60% of the power in a centre spot narrows the pool from 384 to 295 µm and deepens it from 49 to 84 µm. It also brings back a vapour zone in the middle, the usual trade-off of ring-plus-core lasers.

## Case study: comparison with published experiments

The ring model reproduces published ring-beam LPBF results where the data allow a real test. Fitted only on four Gaussian tracks, it predicts ring track widths within 2% at high energy, and classifies 16 of 20 reported Ti-6Al-4V cubes correctly. On 104 digitised 316L tracks it predicts ring widths within about 10% up to 750 W, but over-predicts ring depth unless the ring is given a lower absorptivity than the Gaussian. Its keyhole and balling thresholds are the weak part: they work for Ti-6Al-4V, are too strict for IN718, and depend on absorptivity for 316L. The calculations are in `examples/16_Ring_Literature_Validation.ipynb`.

| Case | Study | Alloy and machine | Data used | What is tested |
| --- | --- | --- | --- | --- |
| A | Ullah et al. 2025 (tracks), 2026 (cubes) | Ti-6Al-4V, Aconity MIDI+ with nLIGHT AFX | Track width and depth; cube density over 3 × 3 power–speed points, three beams | Blind track sizes; defect class per cube |
| B | Cozzolino et al. 2024 | IN718, Open Additive Panda with nLIGHT AFX-1000 | Two builds with density; qualitative pool shape | Lack of fusion, keyhole and balling at production settings |
| C | Grünewald et al. 2021 | 316L bare plate, nLIGHT AFX-1000 | Stable process window; width and depth of 104 tracks digitised from Fig. 7 | Keyhole proxy against the window; blind ring track sizes |

### From beam data to model inputs

Papers give beam size as a D4σ (second-moment) diameter. For the blurred ring with a centre spot carrying a fraction f of the power, the second moment gives

```latex
\frac{D_{4\sigma}^{2}}{16} = (1-f)\,\frac{R^{2}+a^{2}}{2} + f\,\frac{a^{2}}{2}
```

The Gaussian D4σ fixes the blur, D4σ = 2√2 a, the same as the 1/e² diameter. The ring-mode D4σ then fixes R. In an AFX laser the ring geometry is set by the fibre, so R is taken from the most ring-dominated mode and kept for the others.

| Case | Gaussian D4σ | Ring mode | a (µm) | R (µm) |
| --- | --- | --- | --- | --- |
| A, Ti-6Al-4V | 135 µm | Mode 6, 89% ring, 383 µm | 47.7 | 134 |
| B, IN718 | 80 µm | Mode 6, 90% ring, about 240 µm (“up to 3×”) | 28.3 | 84 |
| C, 316L | 107 µm | Index 6, 90% ring, 271 µm | 37.8 | 93 |

With R = 134 µm, the Ti-6Al-4V core-ring beam (mode 3, 46% core) would have a D4σ of about 310 µm, not the nominal 210 µm. That nominal value is probably not a D4σ, and it makes mode 3 the least certain input.

### Case A: Ti-6Al-4V single tracks and cubes

The single tracks and the cubes both used 150, 200 and 250 W at 250, 450 and 650 mm/s with a 30 µm layer, and the cubes a 98 µm hatch. The library's Ti-6Al-4V properties were used.

**Calibration.** Only absorptivity was fitted, on the four Gaussian tracks with both width and depth reported (below 0.4 J/mm). The fit gives A = 0.48 with 6% RMS error.

**Blind track predictions.**

| Beam | P (W) | v (mm/s) | Width meas. / model (µm) | Depth meas. / model (µm) |
| --- | --- | --- | --- | --- |
| Gaussian (fit) | 150–250 | 450–650 | 159–196 / 153–190 | 49–86 / 55–79 |
| Core-ring | 200 | 450 | 228 / 234 | 37 / 56 |
| Ring | 200 | 450 | 227 / 290 | – |
| Ring | 150 | 250 | 313 / 272 | – |
| Ring | 200 | 250 | 328 / 328 | – |
| Ring | 250 | 250 | 364 / 358 | – |
| Gaussian (keyhole) | 200 | 250 | – | 248 / 106 |
| Gaussian (keyhole) | 250 | 250 | 315 / 269 | 325 / 123 |

Ring widths are within 2% at 0.8 and 1.0 J/mm. They are 13% low at 0.6 J/mm and 28% high at 0.44 J/mm, where the paper reports fragmented tracks. The core-ring width is within 3%, but its depth is about 50% too large. Gaussian keyhole tracks are two to three times deeper than a conduction model can give.

![Model against measured width and depth of Ti-6Al-4V single tracks for Gaussian, core-ring and ring beams, with a ±20% band](../examples/plots/validation_ti64_tracks.png)

*Figure 4. Ti-6Al-4V single tracks, model against measurement. Gaussian points (blue, filled) were used for the fit; core-ring and ring points are blind. Hollow: Gaussian keyhole tracks. Grey band: ±20%. The paper's text gives ring-track widths but no ring-track depths, so the depth panel has no ring points.*

**Cube porosity.** The paper reports for the Gaussian dense cubes at ≤ 130 J/mm³ and keyhole porosity at ≥ 150 J/mm³ (96.8% at 340 J/mm³). For the core-ring beam it reports more porosity at low energy density and nearly pore-free cubes at ≥ 151 J/mm³. For the ring it reports lack of fusion at 78.5 J/mm³ and 99.96% at 340 J/mm³. Each cube was classified with the ring indicators at the fitted absorptivity.

| Beam | Reported cubes | Agreement | Misses |
| --- | --- | --- | --- |
| Gaussian | 9 | 7 | 151 and 204 J/mm³ predicted dense; vapour depth 0.93 and 0.89 × a, just under the limit |
| Core-ring | 9 | 7 | 105 and 131 J/mm³ predicted dense; paper reports more porosity |
| Ring | 2 | 2 | – |
| Total | 20 | 16 | All misses on transitions |

![Predicted defect class of the 27 Ti-6Al-4V cubes for Gaussian, core-ring and ring beams, with agreement marks against the reported porosity](../examples/plots/validation_ti64_cubes.png)

*Figure 5. Predicted class of each Ti-6Al-4V cube (colour) and agreement with the reported porosity (✓ / ✗). Unmarked cells were not reported individually.*

### Case B: IN718 production builds

Cozzolino et al. built at the same volumetric energy density (67 J/mm³), 960 mm/s and 40 µm layers. The Gaussian used 285 W and a 110 µm hatch, the ring 412 W and a 160 µm hatch. Densities were 99.7% (Gaussian) and 99.8% (ring). The paper describes the melt pools only qualitatively and gives no dimensions. IN718 properties come from published simulation tables, and absorptivity is unknown, so three values were compared.

| A | Beam | W (µm) | D (µm) | D\_ov / t | Keyhole flag | Balling flag |
| --- | --- | --- | --- | --- | --- | --- |
| 0.35 | Gaussian | 131 | 59 | 0.80 (LoF) | Yes | Yes |
| 0.35 | Ring | 240 | 53 | 0.96 (LoF) | No | No |
| 0.45 | Gaussian | 147 | 68 | 1.12 | Yes | Yes |
| 0.45 | Ring | 249 | 66 | 1.21 | Yes | Yes |
| 0.55 | Gaussian | 162 | 76 | 1.38 | Yes | Yes |
| 0.55 | Ring | 256 | 76 | 1.44 | Yes | Yes |

Lack of fusion matches the dense builds for A ≥ 0.45. The ring pool is wider, as reported, but the model gives similar depths and a longer ring pool, since the ring build used 45% more power. Keyhole and balling are flagged for both dense builds, so the borrowed thresholds are too strict here.

### Case C: 316L process window

On bare 316L plate, Grünewald et al. found no stable Gaussian melting at ≥ 500 W or above 1100 mm/s. Ring profiles stayed stable up to 1050 W and 1700 mm/s, with tracks about 1.5× wider on average and up to 2×. The model used 316L properties from a published Eagar-Tsai study with A = 0.3. Without powder, lack of fusion and balling do not apply, so only the keyhole proxy was evaluated.

- **Width:** inside the Gaussian window the ring track is predicted 1.5–1.8× wider, matching the reported ratio.
- **Reported limits:** the Gaussian is flagged at every point from 500 W up to 1.4 m/s, and the ring is not flagged at 1050 W and 1.7 m/s, the reported stable corner.
- **Not checkable:** the ring is flagged at slow speed and high power (500 W at 0.5 m/s to 1050 W at 1.4 m/s). The paper gives only the window limits, so these points cannot be confirmed or refuted.
- **Sensitivity:** at A = 0.4, the value Holla et al. used for bare 316L, the Gaussian is flagged almost everywhere.

![Vapour depth over beam radius for 316L Gaussian and ring beams, with the reported stable limits](../examples/plots/validation_316L_window.png)

*Figure 6. 316L bare plate, vapour depth / a for the Gaussian (left) and the ring (right), with keyhole flags. Dashed line: reported Gaussian limit. Star: reported stable ring corner.*

**Track dimensions.** Grünewald et al. plot width and depth for the Gaussian and three ring settings (VBPP 4, 5 and 6: 40/60, 20/80 and 10/90 core/ring, D4σ 253, 262 and 271 µm) at 300–1050 W and 500–1700 mm/s. The markers were digitised from the figure by colour, giving 104 conditions, with an uncertainty of about ±12 µm in width and ±2 µm in depth. The data are in `examples/data/grunewald2021_316L_fig7_digitized.csv`. As in case A, absorptivity was fitted on Gaussian tracks only (300 W, 1100–1700 mm/s), giving A = 0.44 with 7% RMS error, and the rings were predicted blind.

| Ring setting (≤ 750 W) | Width: median error | Width within 20% | Depth: median error |
| --- | --- | --- | --- |
| VBPP 4 | +5% | 15 / 19 | +77% |
| VBPP 5 | −9% | 10 / 16 | +70% |
| VBPP 6 | +8% | 15 / 19 | +74% |

Ring widths are predicted well, except at 600–750 W and slow speed, where the measured tracks widen faster than conduction predicts. Above 750 W the measured tracks widen sharply, up to about 900 µm, which the paper links to protrusions; the model does not follow that.

Ring depths are 70–90% too large at the Gaussian absorptivity. For VBPP 6, an absorptivity of 0.25 brings the median width error to −2% and the depth error to +5%. Ring width hardly depends on absorptivity, so depth carries this information. The Gaussian fit tracks are in transition mode (depth/width 0.5–0.7), where multiple reflections raise absorption; the flat, conduction-mode ring pool absorbs less. This is the likely cause of the core-ring depth over-prediction in case A too.

![Model against digitised width and depth of 316L tracks for the Gaussian and three ring settings](../examples/plots/validation_316L_tracks.png)

*Figure 7. 316L bare-plate tracks (digitised), model against measurement at the Gaussian-fitted absorptivity (0.44). Filled: ≤ 450 W (Gaussian) and ≤ 750 W (rings); hollow: higher power. Grey band: ±20%.*

### What the case study shows

- **Conduction field:** reliable for ring and core-ring widths once absorptivity is fitted on Gaussian tracks. Ring depths need a lower, conduction-mode absorptivity (about 0.25 for 316L against 0.44 from the Gaussian), so absorptivity should be calibrated per beam mode.
- **Lack of fusion:** the overlap-depth test captures the ring's lack of fusion at low energy and the core-ring transition in Ti-6Al-4V.
- **Keyhole and balling:** these thresholds need calibrating. The Materials & Design hatch-spacing study (Ullah et al. 2026) has a dataset of tracks and densities on Zenodo, but its files are restricted. Access would make it the next test case.
- **Inputs:** results depend on absorptivity and on how beam sizes are reported. The 316L boiling point (3090 K) is approximate and affects only the vapour-depth proxy.

## Limitations and open questions

The ring model shares the assumptions of Eagar-Tsai, and its defect thresholds are borrowed from Gaussian-beam studies.

- **Physics:** pure conduction, constant properties, a semi-infinite steady-state body. There is no Marangoni flow, powder layer, evaporation loss or keyhole deepening. Where the vapour zone is large, the predicted depth is a lower bound.
- **No Gladush-Smurov term:** the library's Gaussian `MeltPool` switches to Gladush-Smurov depth at high power, and the ring has no equivalent. At 700 W and 1 m/s that makes the Gaussian depth 175 µm against 135 µm from pure Eagar-Tsai.
- **Uncalibrated thresholds:** the keyhole thresholds (flank D/W > 1/2.3, vapour depth > a) and the Yadroitsev balling limit have not been checked against ring-beam experiments. Ring-mode cross-sections from the literature or an in-house test would allow calibration.
- **Lack-of-fusion test:** the profile-overlap test and Seede's test differ. For an elliptical pool the profile test is stricter for shallow pools (t/D > 0.62) and more lenient for deep ones (Annex A.6). The article's validation used Seede's form, so ring and Gaussian maps should be compared with the same method.
- **Beam radius convention:** `beam_radius` is used as the 1/e radius in the Eagar-Tsai integrand, but documented as the 1/e² radius. This affects the Gaussian results in the article too.
- **CET constants:** no library material carries CET constants, so equiaxed tendency is judged from G/R only.
- **Scalar parameters only:** `RingMeltPool` takes one process point at a time, and maps are built point by point. That is fine for 2D maps, but slow for the 3D maps the Gaussian code supports.

## Annex A. Derivations

### A.1 Flux of a Gaussian-blurred ring

The ring is a line of power P spread evenly on a circle of radius R, convolved with a unit Gaussian kernel of 1/e radius a:

```latex
\lambda(\mathbf{r}') = \frac{P}{2\pi R}\,\delta(|\mathbf{r}'| - R), \qquad K_{a}(\boldsymbol{\rho}) = \frac{1}{\pi a^{2}} e^{-|\boldsymbol{\rho}|^{2}/a^{2}}, \qquad q = \lambda * K_{a}
```

In polar coordinates, with φ the angle between r and r′ and |r − r′|² = r² + R² − 2rR cos φ:

```latex
q(r) = \frac{P}{2\pi R}\, R \int_{0}^{2\pi} \frac{1}{\pi a^{2}} e^{-(r^{2} + R^{2} - 2rR\cos\varphi)/a^{2}}\, \mathrm{d}\varphi = \frac{P}{2\pi^{2} a^{2}}\, e^{-(r^{2}+R^{2})/a^{2}} \int_{0}^{2\pi} e^{(2rR/a^{2})\cos\varphi}\, \mathrm{d}\varphi
```

The integral representation of the modified Bessel function, the integral over 0 to 2π of exp(b cos φ) dφ = 2π I₀(b) (DLMF 10.32.1), gives

```latex
q(r) = \frac{P}{\pi a^{2}}\, e^{-(r^{2}+R^{2})/a^{2}}\, I_{0}\!\left(\frac{2rR}{a^{2}}\right)
```

Both λ and K\_a integrate to P and 1, so q integrates to P for every R. At R = 0, I₀(0) = 1 and q is the Gaussian P/(πa²) exp(−r²/a²). For R ≫ a, the asymptote I₀(ξ) ≈ e^ξ / √(2πξ) gives

```latex
q(r) \approx \frac{P}{\pi a^{2}}\, \frac{a}{2\sqrt{\pi r R}}\, e^{-(r-R)^{2}/a^{2}}, \qquad q_{\max} \approx \frac{P}{2\pi^{3/2} a R} = \frac{P}{\pi a^{2}} \cdot \frac{a}{2\sqrt{\pi} R}
```

### A.2 Temperature field of the moving ring

An instantaneous point source releasing heat Q on the insulated surface of a half-space (image source included) raises the temperature by

```latex
\Delta T = \frac{2Q}{\rho c\, (4\pi\alpha s)^{3/2}} \exp\!\left(-\frac{|\mathbf{x} - \mathbf{x}'|^{2}}{4\alpha s}\right)
```

after a time s (Carslaw and Jaeger). The beam releases A q dA′ ds per area and time. In the beam frame, the source that acted a time s ago was centred at (−vs, 0). Superposing over all past times and the source area:

```latex
\Delta T(x,y,z) = \int_{0}^{\infty} \frac{2A}{\rho c \sqrt{4\pi\alpha s}}\, e^{-z^{2}/4\alpha s} \left[\, q * G_{s} \right]\!(x + vs,\, y)\; \mathrm{d}s, \qquad G_{s}(\boldsymbol{\rho}) = \frac{1}{4\pi\alpha s} e^{-|\boldsymbol{\rho}|^{2}/4\alpha s}
```

The in-plane factor is a convolution of the flux with the 2D heat kernel. Gaussian kernels compose, K\_a \* G\_s = K\_√d with d = a² + 4αs, and convolution is associative:

```latex
q * G_{s} = \lambda * (K_{a} * G_{s}) = \lambda * K_{\sqrt{d}} = \frac{P}{\pi d}\, e^{-(\rho^{2}+R^{2})/d}\, I_{0}\!\left(\frac{2\rho R}{d}\right), \qquad \rho^{2} = (x+vs)^{2} + y^{2}
```

The last step repeats A.1 with a² replaced by d. With ρc = k/α and s = u², ds = 2u du:

```latex
\Delta T = \frac{2AP\alpha}{\pi k} \int_{0}^{\infty} \frac{e^{-z^{2}/4\alpha u^{2}}\, e^{-(\rho^{2}+R^{2})/d}\, I_{0}(2\rho R/d)}{d\; 2\sqrt{\pi\alpha}\, u}\, 2u\, \mathrm{d}u = \frac{AP}{\pi k}\sqrt{\frac{\alpha}{\pi}} \int_{0}^{\infty} \frac{2}{d}\, e^{-z^{2}/4\alpha u^{2}}\, e^{-(\rho^{2}+R^{2})/d}\, I_{0}\!\left(\frac{2\rho R}{d}\right) \mathrm{d}u
```

Finally e^{−(ρ²+R²)/d} I₀(ξ) = e^{−(ρ−R)²/d} e^{−ξ} I₀(ξ) with ξ = 2ρR/d. That gives the form in section 3, where the scaled Bessel function Ĩ₀ = e^{−ξ} I₀ stays of order one.

### A.3 Gaussian limit and beam radius convention

At R = 0 the integrand becomes (2/d) exp(−ρ²/d − z²/4αu²), the library's Eagar-Tsai integrand. Eagar and Tsai write the source as Q/(2πσ²) exp(−r²/2σ²), so a² = 2σ². That makes a = √2 σ the 1/e radius, and the 1/e² radius w = 2σ = √2 a.

### A.4 Centre spot

The heat equation with constant properties is linear in the source, so a ring carrying (1 − f)P plus a spot carrying fP gives

```latex
\Delta T = \Delta T_{\mathrm{ring}}\big((1-f)P,\, R,\, a\big) + \Delta T_{\mathrm{ring}}\big(fP,\, 0,\, a_{c}\big)
```

### A.5 Solidification rate and cooling rate

In the beam frame the field is steady and the material moves at −v along x, so a material point has x(t) = x₀ − vt and

```latex
\frac{\mathrm{d}T}{\mathrm{d}t} = \frac{\partial T}{\partial x}\frac{\mathrm{d}x}{\mathrm{d}t} = -v\,\frac{\partial T}{\partial x}
```

On the trailing edge ∂T/∂x > 0, so the cooling rate is v ∂T/∂x. The T\_m isotherm travels with the beam at velocity v along x relative to the material. Its speed along its own normal n = ∇T/|∇T|, which points into the liquid, is therefore

```latex
R = v\, \mathbf{e}_{x}\cdot\mathbf{n} = v\, \frac{\partial T/\partial x}{|\nabla T|}, \qquad G R = |\nabla T|\, v\, \frac{\partial T/\partial x}{|\nabla T|} = v\, \frac{\partial T}{\partial x} = \left|\frac{\mathrm{d}T}{\mathrm{d}t}\right|
```

A point at (y, z) traverses decreasing x, so the last time it is liquid is at the smallest x where T ≥ T\_m. That point is x\_f in section 6.

### A.6 Profile overlap versus Seede's criterion

For an elliptical cross-section d(y) = D√(1 − (2y/W)²), tracks at 0 and h (h ≤ W) overlap least at y = h/2. The profile test then reads

```latex
D\sqrt{1 - (h/W)^{2}} \ge t \quad\Longleftrightarrow\quad \left(\frac{h}{W}\right)^{2} + \left(\frac{t}{D}\right)^{2} \le 1
```

Seede et al. require (h/W)² + t/(t + D) < 1. With x = t/D the two limits on (h/W)² are 1 − x² and 1/(1 + x). They are equal where x(1 − x − x²) = 0, at x = (√5 − 1)/2 ≈ 0.62. For deep pools (t/D < 0.62) the profile test is more lenient, and for shallow pools (t/D > 0.62) it is stricter. Near the lack-of-fusion boundary pools are shallow, which is why the profile test flags more lack of fusion there.

## References

The papers below are the sources of the model and criteria used here. Most are already in the article's bibliography.

1. Eagar, T. W., Tsai, N.-S. (1983). Temperature fields produced by traveling distributed heat sources. *Welding Journal* 62(12), 346s–355s. Basis of the conduction solution (sections 3, A.2, A.3).
2. Carslaw, H. S., Jaeger, J. C. (1959). *Conduction of Heat in Solids*, 2nd ed. Oxford University Press. Instantaneous point source and the image method for an insulated surface (A.2).
3. NIST Digital Library of Mathematical Functions, [eq. 10.32.1](https://dlmf.nist.gov/10.32.E1), integral representation of I₀, and [§10.40](https://dlmf.nist.gov/10.40) for its large-argument asymptote (A.1).
4. Rubenchik, A. M., King, W. E., Wu, S. S. (2018). Scaling laws for the additive manufacturing. *J. Mater. Process. Technol.* 257, 234–243. [doi:10.1016/j.jmatprotec.2018.02.034](https://doi.org/10.1016/j.jmatprotec.2018.02.034). Length and width of the library's Gaussian `MeltPool` (section 8).
5. Gladush, G. G., Smurov, I. (2011). *Physics of Laser Materials Processing*. Springer. [doi:10.1007/978-3-642-19831-1](https://doi.org/10.1007/978-3-642-19831-1). Keyhole depth of the library's Gaussian `MeltPool` (limitations).
6. King, W. E. et al. (2014). Observation of keyhole-mode laser melting in laser powder-bed fusion additive manufacturing. *J. Mater. Process. Technol.* 214(12), 2915–2925. [doi:10.1016/j.jmatprotec.2014.06.005](https://doi.org/10.1016/j.jmatprotec.2014.06.005). Form of the Gladush-Smurov depth used by the library.
7. Seede, R. et al. (2020). An ultra-high strength martensitic steel fabricated using selective laser melting additive manufacturing. *Acta Mater.* 186, 199–214. [doi:10.1016/j.actamat.2019.12.037](https://doi.org/10.1016/j.actamat.2019.12.037). Geometric overlap criterion for lack of fusion (section 5, A.6).
8. Yadroitsev, I., Gusarov, A., Yadroitsava, I., Smurov, I. (2010). Single track formation in selective laser melting of metal powders. *J. Mater. Process. Technol.* 210(12), 1624–1631. [doi:10.1016/j.jmatprotec.2010.05.010](https://doi.org/10.1016/j.jmatprotec.2010.05.010). Balling stability criterion (section 5).
9. Zhu, J.-N. et al. (2021). Predictive analytical modelling and experimental validation of processing maps in additive manufacturing of Nitinol alloys. *Addit. Manuf.* 38, 101802. [doi:10.1016/j.addma.2020.101802](https://doi.org/10.1016/j.addma.2020.101802). Use of the Seede and Yadroitsev criteria in printability maps.
10. Johnson, L. et al. (2019). Assessing printability maps in additive manufacturing of metal alloys. *Acta Mater.* 176, 199–210. [doi:10.1016/j.actamat.2019.07.005](https://doi.org/10.1016/j.actamat.2019.07.005). Keyhole threshold W/D < 1.5 (section 5).
11. Sheikh, S. et al. (2024). An automated computational framework to construct printability maps for additively manufactured metal alloys. *npj Comput. Mater.* 10. [doi:10.1038/s41524-024-01436-x](https://doi.org/10.1038/s41524-024-01436-x). Keyhole threshold W/D < 2.75 and use of the Seede and Yadroitsev criteria (section 5).
12. Costa, I. (in preparation). lpbf\_map printability framework, article draft (`Springer_Article/main.tex`). Calibrated keyhole threshold W/D < 2.3 for Ti64 (key06).
13. Kurz, W., Fisher, D. J. (1998). *Fundamentals of Solidification*, 4th ed. Trans Tech Publications. Definitions of G, R and G/R (section 6, A.5).
14. Hunt, J. D. (1984). Steady state columnar and equiaxed growth of dendrites and eutectic. *Mater. Sci. Eng.* 65(1), 75–83. [doi:10.1016/0025-5416(84)90201-5](<https://doi.org/10.1016/0025-5416(84)90201-5>). Columnar-to-equiaxed transition model in the library.
15. Gäumann, M., Bezençon, C., Canalis, P., Kurz, W. (2001). Single-crystal laser deposition of superalloys: processing–microstructure maps. *Acta Mater.* 49(6), 1051–1062. [doi:10.1016/S1359-6454(00)00367-0](<https://doi.org/10.1016/S1359-6454(00)00367-0>). Modified Hunt CET used by the library.
16. lpbf\_map source code, branch [feature/ring-beam](https://github.com/ilidio-costa/lpbf_map/tree/feature/ring-beam): `meltpool.py`, `solidification.py`, `defects/`, `ring_meltpool.py`.

**Case study sources (section 9)**

17. Ullah, A., Bakhtari, A. R., Medvedev, A. E., Molotnikov, A., Herzog, D., Kelbassa, I., Emmelmann, C., Brandt, M. (2025). Effects of laser beam shaping on Ti-6Al-4V single tracks in PBF-LB/M: a study with Aconity MIDI+. *Opt. Laser Technol.* 192, 113762. [doi:10.1016/j.optlastec.2025.113762](https://doi.org/10.1016/j.optlastec.2025.113762). Track widths and depths (case A).
18. Ullah, A., Medvedev, A. E., Herzog, D., Molotnikov, A., Liu, T., Kelbassa, I., Brandt, M. (2026). Role of laser beam shape and energy density in modulating surface quality, porosity, microstructure, and mechanical properties of PBF-LB/M Ti-6Al-4V. *J. Mater. Process. Technol.* 348, 119197. Cube densities (case A).
19. Cozzolino, E., Tiley, A. J., Ramirez, A. J., Astarita, A., Herderick, E. D. (2024). Energy efficiency of Gaussian and ring profiles for LPBF of nickel alloy 718. *Int. J. Adv. Manuf. Technol.* 132, 3093–3104. [doi:10.1007/s00170-024-13511-0](https://doi.org/10.1007/s00170-024-13511-0). Case B.
20. Grünewald, J., Gehringer, F., Schmöller, M., Wudy, K. (2021). Influence of ring-shaped beam profiles on process stability and productivity in laser-based powder bed fusion of AISI 316L. *Metals* 11, 1989. [doi:10.3390/met11121989](https://doi.org/10.3390/met11121989). Case C. Widths and depths digitised from Fig. 7 (case C).
21. Holla, V., Grünewald, J., Kopp, P. et al. (2024). Validity of thermal simulation models for different laser beam shapes in bead-on-plate melting. *Integr. Mater. Manuf. Innov.* 13, 969–985. [doi:10.1007/s40192-024-00382-2](https://doi.org/10.1007/s40192-024-00382-2). Absorptivity 0.4 for bare 316L (case C sensitivity).
22. IN718 density, specific heat and conductivity: *Materials* 12, 3121, [Table 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC6804042/table/materials-12-03121-t002). Liquidus and boiling temperature: [arXiv:2110.07108](https://arxiv.org/pdf/2110.07108), Supplementary Table 2 (case B).
23. 316L properties for Eagar-Tsai melt pools: [arXiv:2404.17699](https://arxiv.org/pdf/2404.17699), Table C.4 (case C).
24. Ullah, A. et al. (2026). Processed dataset for the hatch-spacing study, Zenodo record 20549954 (files restricted). [Record](https://zenodo.org/records/20549954)
