# Ring-shaped laser beams in LPBF: literature review

Dec 10, 2026 · Ilídio Costa

Ring and core-ring beams widen the LPBF process window and raise productivity by about 1.2 to 2 times. The literature agrees on this across 316L, Ti-6Al-4V, IN718, Al alloys, Fe-Si and copper. Almost all of it comes from one laser family (nLIGHT AFX) and from single tracks or small cube builds.

## Summary

- **Melt pool:** at equal power, ring beams give wider, shallower pools in conduction mode, and keyholing starts only at higher power and lower speed. Track width reaches up to twice the Gaussian width in 316L.
- **Stability:** high-speed X-ray imaging shows the ring stabilises the keyhole and cuts keyhole pores and spatter. Spatter falls by more than 50% in some 316L conditions. At low power a liquid bulge forms in the ring centre, and at high power it can break up into hot spatter.
- **Productivity:** wider tracks allow roughly double the hatch spacing. Build-rate gains are about 2× in 316L single-track studies and 23% in a full IN718 build, which also used 10% less energy.
- **Process window:** ring beams need more energy before they fuse fully. In Ti-6Al-4V they show more porosity than a Gaussian at low energy density, and reach about 99.97% density at high energy density, where the Gaussian keyholes.
- **Microstructure:** results depend on the alloy. Ring beams tend to give stronger texture (⟨001⟩ in IN718 and Ti-6Al-4V prior-β), and core-ring splits are used to tune grain size.
- **Modelling:** a plain heat-conduction model predicts ring melt pool width and depth within 20% while the peak temperature stays below about 6000 °C (316L). That supports an Eagar-Tsai-type approach such as lpbf\_map's within that limit.
- **Main gap:** no published, calibrated keyhole or lack-of-fusion criterion exists for ring beams. Ring-dominated beams lose density through shallow cusps between tracks even when the tracks overlap at the surface.

## Beam shaping technology

Most ring-beam LPBF studies use one source: the nLIGHT AFX fibre laser, which shapes the beam inside the fibre. Its feeding fibre has a single-mode core (14 µm mode-field diameter) surrounded by an annular core (40 µm diameter). Power can be switched between them quickly, giving a Gaussian and six ring or saddle profiles ([nLIGHT / Laser Focus World](https://www.nlight.net/s/Ring-beams-change-the-game-for-powder-bed-fusion-_-Laser-Focus-World.pdf)). The original AFX-1000 delivers 1.2 kW, and a 2 kW AFX-2000 was introduced at Formnext 2024 ([3DPrint.com](https://3dprint.com/314368/nlights-new-2kw-laser-brings-double-the-power-and-triple-the-speed-to-metal-3d-printing/)).

| Setting | Core / ring power split | Typical role |
| --- | --- | --- |
| Index 0 | 100 / 0 | Gaussian, fine features |
| Index 1 to 3 | 70 / 30 at index 1, shifting toward the ring | Core-ring (saddle) |
| Index 4 to 6 | 40 / 60 down to 10 / 90 | Ring-dominated, bulk infill |

The splits follow Galbusera et al. (BS0 is 100/0, BS1 to BS6 run from 70/30 to 10/90) and Grünewald et al. (Index 4 is 40/60, 5 is 20/80, 6 is 10/90).

After the scan optics, ring spots are much larger than the Gaussian.

- **Grünewald et al., 316L:** at 500 W, the D4σ diameter grows from 107 µm for the Gaussian to 253–271 µm for indices 4–6.
- **Galbusera et al.:** in focus, the 1/e² diameter grows from 77 µm to 209 µm.
- **Depth of field:** ring beams also keep their shape over a longer distance. At 5× magnification the Rayleigh range rises from 3.4 mm (index 0) to 8.1 mm (index 6) ([nLIGHT](https://www.nlight.net/articles-content/ring-beams-change-the-game-for-powder-bed-fusion-nedmx)).

Other routes exist but appear far less in LPBF: free-space optics (diffractive elements, axicons, deformable mirrors) and diffraction-based beam splitting. These are reviewed by Bakhtari et al. (2024) and Bi et al. (2023). Lawrence Livermore's early work on microstructure control used elliptical and Bessel beams, not rings.

In modelling papers, a ring is written either as a Gaussian ring, a Gaussian-blurred circle, or a superposition of a central Gaussian and an annulus. Galbusera et al. compare three annulus forms (torus, multi-Gaussian, doughnut TEM01\*), each combined with a central Gaussian through a power split. They note that the doughnut's peak position is tied to its radius, which limits it.

## Melt pool and process window

At equal power, a ring spreads the energy over a larger area. The pool becomes wider and shallower, and the process window moves to higher power and speed.

**Geometry.** In 316L, Grünewald et al. (2021) found ring tracks up to twice as wide as Gaussian ones, about 1.5× on average. Depth was not reliably larger. Galbusera et al. (2024) report consistently shallower pools for the ring at every speed in AISI 304 bead-on-plate tests. At 1000 mm/s the ring track stayed 160–180 µm wide. Several groups report the same wide, shallow shape for AlSi7Mg0.6, AlMg4.5Mn0.7, AlSi10Mg, CoCrMo and IN738LC ([Grünewald et al., Procedia CIRP 2024](https://mediatum.ub.tum.de/download/1753829/1753829.pdf)).

**Keyhole.** With an aspect-ratio threshold of 0.8 for keyhole onset, the Gaussian stayed in keyhole mode over a wide speed range in AISI 304. The ring reached it only at 400 W and 100 mm/s (Galbusera et al.). In 316L the Gaussian could not melt stably at 500 W or above, nor faster than 1100 mm/s. Ring profiles gave stable single tracks up to 1050 W and 1700 mm/s. Their limits were surface protrusions at 1050 W and insufficient penetration at low power and high speed. In Ti-6Al-4V, Ullah et al. (2025) found that the ring modes promote conduction-mode melting and give smoother, more stable tracks at 0.6–1.0 J/mm. That held with thick layers (≥ 60 µm), where the Gaussian roughened.

**Mechanisms.** Yuan et al. (2025) imaged ring-beam LPBF with high-speed synchrotron X-rays. Spreading the incident rays changes the keyhole shape and where reflected rays go. This removes an unstable cavity at the keyhole tip, reducing keyhole pores, melt pool fluctuation and spatter from liquid breakup and droplet collisions. The high-energy front of the ring also melts the powder ahead of the pool, which cuts agglomeration spatter. Bayat et al. (2024) simulated Ti-6Al-4V from pure Gaussian to pure ring, with melt pool dimensions within 9% of experiments. At low power, a liquid bulge forms at the ring centre, where there is no recoil pressure. At higher power the bulge becomes a jet that collapses and breaks up into hot spatter.

**Spatter.** In 316L, TUM's video analysis found reductions of more than 50% in both spatter amount and velocity for some parameter combinations ([nLIGHT summary of the Formnext 2022 forum](https://www.nlight.net/articles-content/donut-worry-how-laser-powder-bed-fusion-matures-dramatically-due-to-ring-shaped-beams-k3fht)).

**Temperatures.** In-situ multispectral imaging of 316L found stronger thermal gradients with the Gaussian than with ring profiles. Gradients drive Marangoni flow ([TUM, multispectral imaging study](https://portal.fis.tum.de/en/publications/impact-of-beam-shaping-on-melt-pool-behavior-in-laser-processing-/)).

**Where the window ends.** Ring-dominated beams lose fusion first. In Ti-6Al-4V cubes they had more porosity than the Gaussian at low energy density (Ullah et al., 2026, JMPT). A hatch-spacing study showed density dropping when h/d ≳ 1 (hatch over beam diameter), while a track-width-to-hatch ratio W/h ≳ 1.2 kept density high (Ullah et al., 2026, Mater. Des.). Its simulations traced the loss to insufficient remelting depth between tracks (cusps), even with lateral overlap at the surface.

## Productivity and build rate

Ring beams raise build rate mainly by allowing a wider hatch at higher power. The reported gains range from 23% in a full production-style build to about 2× in single-track studies.

| Study | Alloy | Gaussian | Ring | Gain |
| --- | --- | --- | --- | --- |
| Grünewald et al. 2021 | 316L | Hatch 85–155 µm, molten volume < 12 mm³/s | Hatch 170–310 µm, up to 20 mm³/s | About 2× process speed (single and multi-track segments) |
| Cozzolino et al. 2024 | IN718 | 285 W, 960 mm/s, hatch 110 µm, 5.7 h build | 412 W, 960 mm/s, hatch 160 µm, 4.6 h build | 23% higher productivity, 19% shorter build, 10% less energy (9.8 → 8.8 kWh) |
| Fraunhofer IAPT (industrial demonstrators) | AlSi10Mg and others | d = 85 µm Gaussian | d = 140 µm ring | Cost reductions up to 46% reported ([flyer](https://www.iapt.fraunhofer.de/content/dam/iapt/flyer/Fraunhofer_IAPT_Flyer_Beamshaping_v5.pdf)) |

In 316L the optimum area energy for multi-track segments was 2–4 J/mm³ regardless of beam profile (Grünewald et al. 2021). Scan speed rose about 1.3× at more than double the power, and the rest of the gain came from the wider hatch. Cozzolino et al. kept the volumetric energy density at 67 J/mm³ and the layer at 40 µm, and reached 99.8% density with the ring against 99.7% with the Gaussian. Each condition was a single build without replicates.

The Fraunhofer cost figures come from an institute flyer, not a peer-reviewed paper, and should be treated as indicative.

## Microstructure and properties

The microstructure effect of a ring beam depends on the alloy. A consistent thread is stronger texture from the flatter, wider pool, with the core-ring split as a lever on grain size.

| Alloy | Study | Microstructure | Density and mechanical results |
| --- | --- | --- | --- |
| Ti-6Al-4V | Ullah et al. 2026, JMPT | Ring: stable conduction melting, continuous prior-β grain growth, refined α′ martensite, strong texture | About 99.97% density at high VED (78–341 J/mm³ range studied); UTS 1192 MPa, about 21% elongation; Gaussian better at low VED, keyhole porosity at ≥ 150 J/mm³ |
| IN718 | Cozzolino et al. 2024 | Ring: strong ⟨001⟩ texture in XY, thinner grains in XZ; Gaussian more random | 99.8% vs 99.7%; UTS 928 vs 951 MPa; elongation reported higher for ring (table 30.4% vs 25.5%, text inconsistent) |
| Fe-2.9 wt% Si | Galbusera et al. 2024, Opt. Laser Technol. | Combined Gaussian-ring profiles used to manipulate grain size | Aimed at magnetic performance |
| AlSi7Mg0.6 | Politecnico di Milano group (2023) | Beam indices of 47–144 µm tested at fixed energy density | Mechanical properties correlated with melt pool geometry |
| Pure Cu | Hamburg group (TUHH / Fraunhofer IAPT), 2024–2025 | Welding regime depends on profile | > 99.5% density and > 99% IACS with both Gaussian and ring |

Lawrence Livermore studies used elliptical and Bessel beams, not rings. They showed that wider beams favour equiaxed grains through nucleation (Shi et al. 2020; Roehling et al. 2020). A coupled thermal and Monte Carlo study predicted lower temperatures for ring beams than for Gaussians, and the smallest, most equiaxed grains for Bessel beams ([OSTI 2329574](https://www.osti.gov/biblio/2329574)).

The Ti-6Al-4V results show the usual trade-off of beam shaping: the ring needs more energy to fuse, but stays in conduction mode where the Gaussian keyholes. The best energy density therefore depends on the beam, and nominal energy metrics alone do not transfer between beam shapes (Ullah et al. 2026).

## Modelling ring sources

Ring sources have been modelled at three levels of fidelity. The key result for analytical tools is that conduction models stay accurate for rings as long as the peak temperature is moderate.

| Level | Study | What it shows |
| --- | --- | --- |
| Beam profile | Galbusera et al. 2024, J. Manuf. Process. | Three analytical ring functions (torus, multi-Gaussian, doughnut), each plus a central Gaussian with a power split; validated on an AFX-equipped LPBF system, including defocus |
| Conduction (FE) | Holla et al. 2024, IMMI | Nonlinear conduction model with measured intensity profiles; width and depth within about 20% for Gaussian and 20/80 and 10/90 rings in 316L over 200+ single tracks, while the peak simulated temperature stays below about 6000 °C; above that, depth is underpredicted |
| Conduction (semi-analytical) | Grünewald et al. 2024, Procedia CIRP | Profile designed backwards from a target temperature distribution, then checked with bead-on-plate tracks |
| Dimensionless scaling | Grünewald and Wudy 2025, Addit. Manuf. Lett. | Dimensionless process windows (enthalpy, Péclet number) to compare beam profiles of different size |
| Commercial | Thermo-Calc AM module | Core-ring heat source with a keyhole model, validated against 316L single tracks ([AM\_13 example](https://help.thermocalc.com/2025b/content/examples/am/am_13_coreringheatsource.htm)) |
| High fidelity (CFD + CA) | Bayat et al. 2024, Addit. Manuf. | Gaussian to pure ring in Ti-6Al-4V; dimensions within 9% of experiments; central bulge at low power, jet and spatter at high power |
| High fidelity (FEM) | Ullah et al. 2025, 2026 | Ring-dominated density loss from shallow inter-track remelting (cusps) |
| Thermal + Monte Carlo | [OSTI 2329574](https://www.osti.gov/biblio/2329574) | Lower temperatures for ring than Gaussian; grain size by beam shape |

Two results matter most for an analytical model:

1. **Holla et al.:** the 20% accuracy band of a plain conduction model holds for ring beams below about 6000 °C peak temperature. Above it, the model underpredicts depth, with the error growing roughly linearly.
2. **Bayat et al.:** the central liquid bulge at low power and the jet at high power are flow effects that no conduction model captures.

## Studies at a glance

Key ring-beam LPBF studies, newest first. Most experimental studies listed use an nLIGHT AFX source or its mode numbering.

| Study | Alloy | Type | Key finding |
| --- | --- | --- | --- |
| Ullah et al. 2026, Mater. Des. | Ti-6Al-4V | Tracks, cubes, 3D multiphysics | Density loss in ring-dominated beams comes from shallow inter-track cusps; W/h ≳ 1.2 keeps density |
| Ullah et al. 2026, JMPT 348:119197 | Ti-6Al-4V | Cubes, VED 78–341 J/mm³ | Ring reaches about 99.97% density and UTS 1192 MPa at high VED; Gaussian keyholes at ≥ 150 J/mm³ |
| Ullah et al. 2026 (review) | Several | Critical review, 2020–early 2026 | Links beam generation to melt pool, defects, microstructure and productivity |
| Grünewald 2025–26 (TUM dissertation) | 316L | Five-paper synthesis | Ring profiles enlarge the window; semi-analytical model; spatter and dimensionless analysis |
| Ullah et al. 2025, Opt. Laser Technol. 192:113762 | Ti-6Al-4V | Single tracks, 30–90 µm layers | Ring modes promote conduction mode and stable tracks at 0.6–1.0 J/mm with thick layers |
| Grünewald and Wudy 2025, Addit. Manuf. Lett. | 316L | Dimensionless windows | Compares beams of different size through dimensionless parameters |
| Yuan et al. 2025, IJMTM 204:104232 | Not stated in abstract | Synchrotron X-ray imaging | Ring stabilises keyhole; fewer pores and spatter; ring front pre-melts powder |
| Bayat et al. 2024, Addit. Manuf. 93:104420 | Ti-6Al-4V | CFD + CA, X-ray monitoring | Central bulge at low power, jet and spatter at high power; within 9% of experiments |
| Holla et al. 2024, IMMI 13:969–985 | 316L | Conduction FE, 200+ tracks | Within 20% for rings below about 6000 °C peak |
| Cozzolino et al. 2024, IJAMT 132:3093–3104 | IN718 | Full build | +23% productivity, −10% energy, ⟨001⟩ texture |
| Galbusera et al. 2024, J. Manuf. Process. 117:387–404 | AISI 304 | Beam modelling, bead-on-plate | Analytical ring models; ring shallower, keyhole only at 400 W and 100 mm/s |
| Galbusera et al. 2024, Opt. Laser Technol. 174:110649 | Fe-2.9Si | Builds | Gaussian-ring mix tunes grain size |
| Bakhtari et al. 2024 (review) | Several | Review | Beam shaping techniques and limits in L-PBF |
| Grünewald et al. 2021, Metals 11:1989 | 316L | Tracks, multi-track | Window to 1050 W and 1700 mm/s; tracks up to 2× wider; about 2× faster |
| Wischeropp et al. 2020, J. Laser Appl. 32:022059 | AlSi10Mg | Builds | Early donut-profile LPBF study (cited by later work) |

## Gaps and implications for lpbf\_map

The literature supports lpbf\_map's ring model within its conduction range, and partly confirms its lack-of-fusion logic. No published threshold exists yet to calibrate its keyhole proxy.

**Gaps in the literature**

- **One laser family:** almost all experiments use AFX in-fibre shaping, with a 40 µm ring core at the fibre and about 200–270 µm spots on the part. Ring radius and power split are rarely varied independently.
- **Mostly 316L and Ti-6Al-4V:** IN718, aluminium, Fe-Si and copper have one or two studies each.
- **Few full builds:** most results are single tracks, bead-on-plate or small cubes, often without replicates.
- **No ring-specific defect criteria:** keyhole onset is judged from aspect ratio or porosity, with thresholds taken from Gaussian work (aspect ratio 0.8 in Galbusera et al.).
- **Reporting:** beam sizes appear as D4σ, 1/e² or nominal spot sizes, which makes comparison hard. Grünewald and Wudy's dimensionless windows address this.

**What this means for the lpbf\_map ring model**

| lpbf\_map assumption | Literature evidence | Status |
| --- | --- | --- |
| Conduction (Eagar-Tsai) field for a blurred ring | Conduction FE within 20% for rings below about 6000 °C peak (Holla et al.) | Supported in that range; flag points above it |
| Wider, shallower pool than Gaussian at equal power | Up to 2× width, shallower pools (Grünewald et al. 2021; Galbusera et al. 2024) | Consistent |
| Window moves to higher power, lack of fusion on its low side | Ring porosity at low VED in Ti-6Al-4V; window to 1050 W in 316L | Consistent |
| Lack of fusion from profile overlap depth, not surface overlap | Density loss from shallow inter-track cusps despite lateral overlap; W/h ≳ 1.2 (Ullah et al. 2026) | Directly supported; W/h ≳ 1.2 is a candidate calibration point |
| Keyhole proxy: flank D/W > 1/2.3 or vapour depth > a | Keyhole stabilised by rings (Yuan et al.); onset only at high power and low speed | Not calibrated; no threshold published |
| No centre bulge or jet | Bulge at low power, jet and spatter at high power (Bayat et al.) | Not captured; affects surface and spatter |

**Suggested next steps**

1. Fit the ring model's absorptivity and blur radius to the AISI 304 and 316L single-track data (Galbusera et al. 2024; Grünewald et al. 2021; Holla et al. 2024), using the existing `MeltPoolCalibrator` approach.
2. Add a warning in `RingMeltPool` when the peak temperature exceeds about 6000 °C, the validity limit found by Holla et al.
3. Test the overlap-depth lack-of-fusion criterion against the Ti-6Al-4V hatch study (Ullah et al. 2026), which reports densities against hatch and beam shape.
4. Calibrate the keyhole proxy on the Ti-6Al-4V cube data, where the Gaussian keyholes at ≥ 150 J/mm³ and the ring does not.
5. Express ring size as the AFX index and measured D4σ diameter as well as ring radius and blur, so users can map machine settings to model inputs.

## Sources

Papers and pages consulted for this review. Where only the abstract or a repository record was reachable, findings are limited to what it states.

**Reviews and theses**

1. Ullah, A., Azher, K., Liu, T., Kohlwes, P., Herzog, D. et al. (2026). Advancing laser powder bed fusion of metals via tailored laser beam shaping: a critical review. [doi:10.15480/882.17608](https://doi.org/10.15480/882.17608)
2. Bakhtari, A. R., Sezer, H. K., Canyurt, O. E. et al. (2024). A review on laser beam shaping application in laser-powder bed fusion. [Record](https://aperta.ulakbim.gov.tr/records/283573)
3. Bi, J., Wu, L., Li, S., Yang, Z., Jia, X. et al. (2023). Beam shaping technology and its application in metal laser additive manufacturing: a review. *J. Mater. Res. Technol.* [DOAJ](https://doaj.org/article/0d9dbdaee96a42a89017a4b747f439e9)
4. Grünewald, S. J. (2025–26). *Beam Shaping in Laser-Based Powder Bed Fusion of Metals*. Dissertation, TU Munich. [PDF](https://mediatum.ub.tum.de/doc/1839321/1839321.pdf)

**Experimental studies**

5. Grünewald, J., Gehringer, F., Schmöller, M., Wudy, K. (2021). Influence of ring-shaped beam profiles on process stability and productivity in laser-based powder bed fusion of AISI 316L. *Metals* 11, 1989. [PDF](https://mdpi-res.com/d_attachment/metals/metals-11-01989/article_deploy/metals-11-01989.pdf)
6. Grünewald, J., Wudy, K. (2025). Dimensionless process windows in laser-based powder bed fusion of AISI 316L using ring-shaped beam profiles. *Addit. Manuf. Lett.* [Record](https://library.kab.ac.ug/Record/doaj-art-51b24bdf5e0948b0b2a213c564393dbf)
7. Cozzolino, E., Tiley, A. J., Ramirez, A. J., Astarita, A., Herderick, E. D. (2024). Energy efficiency of Gaussian and ring profiles for LPBF of nickel alloy 718. *Int. J. Adv. Manuf. Technol.* 132, 3093–3104. [doi:10.1007/s00170-024-13511-0](https://doi.org/10.1007/s00170-024-13511-0)
8. Galbusera, F., Caprio, L., Previtali, B., Demir, A. G. (2024). Analytical modeling and characterization of ring beam profiles for high-power lasers used in industrial manufacturing. *J. Manuf. Process.* 117, 387–404. [doi:10.1016/j.jmapro.2024.02.069](https://doi.org/10.1016/j.jmapro.2024.02.069)
9. Galbusera, F., Caprio, L., Previtali, B., Demir, A. G. (2024). Tailoring the microstructure of Fe-2.9wt.%Si alloy in laser powder bed fusion using in-source beam shaping. *Opt. Laser Technol.* 174, 110649. [PDF](https://re.public.polimi.it/retrieve/ef974105-ab75-4ac9-90b1-e6227468d8d5/Tailoring%20the%20microstructure%20of%20Fe-2.9wt.Si%20alloy%20in%20laser%20powder%20bed%20fusion%20using%20in-source%20beam%20shaping.pdf)
10. Ullah, A., Bakhtari, A. R., Medvedev, A. E., Molotnikov, A., Herzog, D., Kelbassa, I., Emmelmann, C., Brandt, M. (2025). Effects of laser beam shaping on Ti-6Al-4V single tracks in PBF-LB/M: a study with Aconity MIDI+. *Opt. Laser Technol.* 192, 113762. [doi:10.1016/j.optlastec.2025.113762](https://doi.org/10.1016/j.optlastec.2025.113762)
11. Ullah, A., Medvedev, A. E., Herzog, D., Molotnikov, A., Liu, T., Kelbassa, I., Brandt, M. (2026). Role of laser beam shape and energy density in modulating surface quality, porosity, microstructure, and mechanical properties of PBF-LB/M Ti-6Al-4V. *J. Mater. Process. Technol.* 348, 119197. [Record](https://tore.tuhh.de/signposting/describedby/49b80373-c761-43d5-92c6-c50d5012df1c)
12. Ullah, A., Bakhtari, R., Johannsen, J., Kohlwes, P., Zhang, K. et al. (2026). Systematic study of the interplay between laser beam shape, energy input, and hatch spacing in PBF-LB/M of Ti-6Al-4V. *Mater. Des.* [doi:10.1016/j.matdes.2026.116617](https://doi.org/10.1016/j.matdes.2026.116617)
13. Yuan, J., Guo, Q., Clark, S. J., Escano, L. I., Nabaa, A., Qu, M., Huang, J., Li, Q., Román, A. J., Osswald, T. A., Fezzaa, K., Chen, L. (2025). Revealing mechanisms of processing defect mitigation in laser powder bed fusion via shaped beams using high-speed X-ray imaging. *Int. J. Mach. Tools Manuf.* 204, 104232. [doi:10.1016/j.ijmachtools.2024.104232](https://doi.org/10.1016/j.ijmachtools.2024.104232)
14. Laser powder bed fusion of pure copper using ring-shaped beam profiles (2024). *J. Laser Appl.* 36, 042021. [doi:10.2351/7.0001562](https://doi.org/10.2351/7.0001562)
15. Surface roughness formation in powder bed fusion of copper using Gaussian and ring-shaped laser beam profiles (2025). *Lasers Manuf. Mater. Process.* [doi:10.1007/s40516-025-00313-9](https://doi.org/10.1007/s40516-025-00313-9)
16. Impact of beam shaping on melt pool behavior in laser processing of stainless steel 316L: thermal analysis using multispectral imaging. TU Munich. [Record](https://portal.fis.tum.de/en/publications/impact-of-beam-shaping-on-melt-pool-behavior-in-laser-processing-/)
17. The influence of novel beam shapes on melt pool shape and mechanical properties of LPBF produced Al-alloy (2023). Politecnico di Milano. [PDF](https://re.public.polimi.it/bitstream/11311/1227377/2/0The%20influence%20of%20novel%20beam%20shapes%20on%20melt%20pool%20shape%20and%20mechanical%20properties%20of%20LPBF%20produced%20Al-alloy.pdf)
18. Wischeropp, T. M. et al. (2020). *J. Laser Appl.* 32, 022059. [doi:10.2351/7.0000100](https://doi.org/10.2351/7.0000100) (cited via reviews 2 and 10; not opened)

**Modelling studies**

19. Holla, V., Grünewald, J., Kopp, P. et al. (2024). Validity of thermal simulation models for different laser beam shapes in bead-on-plate melting. *Integr. Mater. Manuf. Innov.* 13, 969–985. [doi:10.1007/s40192-024-00382-2](https://doi.org/10.1007/s40192-024-00382-2)
20. Grünewald, J., Prudlik, R., Holla, V., Kopp, P., Off, R., Stoll, T., Kollmannsberger, S., Wudy, K. (2024). Flexible beam shaping: a proof of concept on bead-on-plate single tracks. *Procedia CIRP* 124, 746–750. [PDF](https://mediatum.ub.tum.de/download/1753829/1753829.pdf)
21. Bayat, M., Rothfelder, R., Schwarzkopf, K., Zinoviev, A., Zinovieva, O., Spurk, C., Hummel, M., Olowinsky, A., Beckmann, F., Moosmann, J., Schmidt, M., Hattel, J. H. (2024). Exploring spatial beam shaping in laser powder bed fusion: high-fidelity simulation and in-situ monitoring. *Addit. Manuf.* 93, 104420. [doi:10.1016/j.addma.2024.104420](https://doi.org/10.1016/j.addma.2024.104420)
22. Thermal transport and Monte Carlo grain model for Gaussian, ring and Bessel beams. [OSTI 2329574](https://www.osti.gov/biblio/2329574)
23. Thermo-Calc Software. AM\_13: Using the core-ring beam shape. [Help page](https://help.thermocalc.com/2025b/content/examples/am/am_13_coreringheatsource.htm)

**Microstructure control with other beam shapes**

24. Shi, R., Khairallah, S. A., Roehling, T. T., Heo, T. W., McKeown, J. T., Matthews, M. J. (2020). Microstructural control in metal laser powder bed fusion additive manufacturing using laser beam shaping strategy. *Acta Mater.* 184, 284–305. [OSTI](https://www.osti.gov/pages/biblio/1771374-microstructural-control-metal-laser-powder-bed-fusion-additive-manufacturing-using-laser-beam-shaping-strategy)
25. Roehling, T. T., Shi, R., Khairallah, S. A., Roehling, J. D., Guss, G. M., McKeown, J. T., Matthews, M. J. (2020). Controlling grain nucleation and morphology by laser beam shaping in metal additive manufacturing. *Mater. Des.* 195, 109071. [DOAJ](https://doaj.org/article/13d9316954214e5dba14aa20eb1fe376)

**Industry sources**

26. nLIGHT. Ring beams change the game for powder-bed fusion (Laser Focus World). [Article](https://www.nlight.net/articles-content/ring-beams-change-the-game-for-powder-bed-fusion-nedmx)
27. nLIGHT. Donut worry: how laser powder bed fusion matures dramatically due to ring-shaped beams. [Article](https://www.nlight.net/articles-content/donut-worry-how-laser-powder-bed-fusion-matures-dramatically-due-to-ring-shaped-beams-k3fht)
28. 3DPrint.com (2024). nLIGHT's new 2 kW laser. [Article](https://3dprint.com/314368/nlights-new-2kw-laser-brings-double-the-power-and-triple-the-speed-to-metal-3d-printing/)
29. Fraunhofer IAPT. Beam shaping: enhancing cost-to-value in L-PBF (flyer). [PDF](https://www.iapt.fraunhofer.de/content/dam/iapt/flyer/Fraunhofer_IAPT_Flyer_Beamshaping_v5.pdf)
