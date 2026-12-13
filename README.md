[![PyPI version](https://badge.fury.io/py/lpbf-map.svg)](https://badge.fury.io/py/lpbf-map)
[![GPLv3 License](https://img.shields.io/badge/License-GPL%20v3-yellow.svg)](https://opensource.org/licenses/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![v2.0.1](https://img.shields.io/badge/version-2.0.1-yellow.svg)](https://github.com/ilidio-costa/lpbf_map/releases)

# lpbf_map
### Predictive Modeling Of L-PBF Printability Maps

<div align="center">
  <img src="images/Logo_lpbf_map.png" alt="L-PBF Processing Maps Logo" width="200">
</div>

## Scientific Overview

The optimization of Laser Powder Bed Fusion (L-PBF) processing parameters is frequently constrained by the extensive experimental overhead required to identify stable melting regimes. This framework provides a predictive analytical solution to estimate melt pool morphology and evaluate manufacturing stability. By coupling classical thermal models with established defect criteria, the tool delineates "Safe Zones" from regions prone to balling, lack of fusion (LoF), and keyhole-induced porosity.

## Quick Start

### 1. Installation
The easiest way to install the library is via PyPI:
```bash
pip install lpbf-map
```

*For developers:* Clone the repository and install in editable mode:
```bash
git clone https://github.com/ilidio-costa/lpbf_map.git
cd lpbf_map
pip install -e .
```

### 2. Minimal Example
```python
from lpbf_map import Material, ProcessParameters, MeltPool

# Load a material from the built-in database
material = Material.from_library("Ti64")

# Define processing conditions
params = ProcessParameters(laser_power=250, scan_speed=1.0, beam_radius=50e-6)

# Compute melt pool geometry
pool = MeltPool(material=material, parameters=params)
print(f"Width: {pool.width * 1e6:.1f} µm | Depth: {pool.depth * 1e6:.1f} µm")
```

For complete worked examples, see the [examples/](examples/) directory (13 Jupyter notebooks covering materials, melt pool plots, printability maps, 3D safe zone evolution, solidification/microstructure, heat accumulation, hot cracking, design of experiments and Bayesian calibration).

---

## Architecture

The library follows a strict **Composition-over-Inheritance** model. Independent objects for materials and machine configurations are passed into a melt pool object, `MeltPool` for Gaussian beams or `RingMeltPool` for ring beams, which computes geometry. Gaussian pools are evaluated by `DefectCriterion` plugins under the direction of an orchestrator (`PrintabilitySpace`). Ring pools carry their own ring-adapted defect indicators, which `RingPrintabilityMap` sweeps over power and speed.

Solidification is not a separate object. The equations live in one module, `solidification.py`, and both pool objects call it from their own methods and properties (`pool.cooling_rate`, `pool.solidification_front(...)`), each passing its own temperature field. Both printability maps draw through the same plotting module.

```mermaid
flowchart TD
    Mat[Material] --> Melt[MeltPool]
    Proc[ProcessParameters] --> Melt
    Mat --> Ring[RingMeltPool]
    Proc --> Ring
    Melt --> PrintSpace[PrintabilitySpace]
    Defect[DefectSuite] --> PrintSpace
    Ring --> RingMap[RingPrintabilityMap]
    Sol[["solidification.py<br>(shared equations)"]] -. used by methods of .-> Melt
    Sol -. used by methods of .-> Ring
    Plots[["printability_plots.py<br>(smooth / voxel)"]] -. draws .-> PrintSpace
    Plots -. draws .-> RingMap
```

Solid boxes are objects; double-edged boxes are modules of shared functions.

> For the full architecture diagram and object reference, see [`docs/object_reference.md`](docs/object_reference.md).

---

## Core Objects

### `Material` — The Constants Domain
Represents the alloy's intrinsic thermophysical properties. Uses the **Factory Pattern** to load validated JSON files from the packaged database.

```python
# From the built-in library (Al6061, MoNbTaW, NiTi_Sheikh, Ti64)
material = Material.from_library("NiTi_Sheikh")

# Or from a custom dictionary
material = Material.from_dict({"density": 6100, "specific_heat": 510, ...}, name="NiTi")
```

**Key properties:** `density`, `specific_heat`, `thermal_conductivity`, `melting_temperature`, `boiling_temperature`, `absorptivity`, `thermal_diffusivity` (auto-computed).

#### Temperature-dependent properties
Any of `density`, `specific_heat`, `thermal_conductivity`, `thermal_diffusivity`, `absorptivity` and `electrical_resistivity` can be a table of points instead of a constant (two points, e.g. room and high temperature, are enough). Values are interpolated linearly and, by default, averaged over $[T_0, T_m]$, so the effective properties follow the ambient / preheat temperature of each grid point. Constants work exactly as before.

```python
material = Material.from_dict({
    "thermal_conductivity": {"temperature": [298, 1000, 1877], "value": [6.7, 17.5, 28.0]},
    "specific_heat": {"temperature": [298, 1877], "value": [546, 800]},
    "density": 4420, "melting_temperature": 1877, "boiling_temperature": 3560, "absorptivity": 0.6,
}, name="Ti-6Al-4V")                      # property_evaluation: 'mean' (default), 'ambient', 'melting' or a T [K]
material.plot_properties(ambient_temperature=[298, 473])
```

### `ProcessParameters` — The Operational Domain
Captures variable machine configurations. Supports both **scalar** (single point) and **vectorized** (`numpy.ndarray`) inputs for rapid grid evaluation.

```python
import numpy as np

# Single point
params = ProcessParameters(laser_power=200, scan_speed=1.0, beam_radius=50e-6)

# Vectorized grid for processing maps
P_grid, v_grid = np.meshgrid(np.linspace(50, 400, 100), np.linspace(0.1, 2.0, 100))
params = ProcessParameters(laser_power=P_grid, scan_speed=v_grid, beam_radius=50e-6)
```

**Key properties:** `laser_power`, `scan_speed`, `beam_radius`, `hatch_spacing`, `layer_thickness`, `ambient_temperature`, `wavelength`.

### `MeltPool` — The Physics Hub
The physical manifestation of the laser-material interaction. Internally executes complex numerical solvers (Eagar-Tsai, Gladush-Smurov, Rubenchik) and exposes clean, physical dimensions.

```python
pool = MeltPool(material=material, parameters=params)
length, width, depth = pool.dimensions  # All in meters (SI)
pool.plot_side_view()                   # Thermal cross-section visualization
```

### Solidification & Microstructure (on `MeltPool` and `RingMeltPool`)
Evaluates the temperature field where each point of the melt pool last re-solidifies, and returns the temperature gradient $G = |\nabla T|$, the solidification rate $R = v\,\partial_x T/|\nabla T|$, the cooling rate $G \cdot R$, the morphology factor $G/R$ and the local grain growth direction.

```python
pool.temperature_gradient, pool.solidification_rate, pool.cooling_rate   # grid-shaped, like pool.depth
front = pool.solidification_front('transverse')    # dict: front['temperature_gradient'], front['cooling_rate'], ...
pool.plot_solidification_fields()                   # contour maps of G, R, G·R, G/R
pool.plot_gr_map()                                  # G–R solidification map
pool.plot_microstructure('transverse')              # schematic grain structure (also 'longitudinal')
grid_pool.plot_solidification_map('cooling_rate_mean', 'laser_power', 'scan_speed')
```

Both pool objects call the same functions in `solidification.py`, each passing its own temperature field, and expose the same properties and plots. Everything is computed on first use and cached, so `RingPrintabilityMap` only works out G, R and cooling rate when one of them is plotted or read.

Optional material constants switch on the Hunt/Gäumann columnar-to-equiaxed transition (`cet_coefficient`, `cet_exponent`, `nucleation_density`) and a cell-spacing law $\lambda = a_s (G R)^{-n_s}$ (`spacing_coefficient`, `spacing_exponent`). See [`examples/08_Solidification_Microstructure.ipynb`](examples/08_Solidification_Microstructure.ipynb).

### `RingMeltPool` — Ring-Shaped Beams
Models a ring-mode (annular) laser: a circle of radius $R$ blurred by the same Gaussian as `MeltPool` (`beam_radius` = $a$), with an optional centre spot. The surface flux is $q(r) = \frac{P}{\pi a^2} e^{-(r^2+R^2)/a^2} I_0\!\left(\frac{2rR}{a^2}\right)$, and `ring_radius=0` gives back the Gaussian Eagar-Tsai solution exactly. A ring pool can be W-shaped or split in two, so the dimensions come from envelopes of the field and a transverse depth profile $d(y)$, not from the centreline.

```python
from lpbf_map import RingMeltPool, RingPrintabilityMap
ring = RingMeltPool(material, params, ring_radius=150e-6, center_power_fraction=0.0)  # scalar parameters
ring.dimensions            # length, width, depth, center_depth, gap_width, vapour_depth, depth profile d(y)
ring.flanks                # lobes of d(y): the parts of the pool that behave like a track
ring.defect_indicators()   # ring-adapted lack of fusion, balling and keyhole proxy
ring.plot_top_view(); ring.plot_side_view(); ring.plot_cross_section()
ring.plot_solidification_fields(); ring.plot_microstructure('transverse')

rpm = RingPrintabilityMap(material, ring_radius=150e-6, laser_power=np.linspace(150, 700, 12),
                          scan_speed=np.linspace(0.3, 2.0, 12), beam_radius=40e-6,
                          hatch_spacing=150e-6, layer_thickness=40e-6).evaluate()
rpm.plot_map(); rpm.plot_indicator('depth')
```

Temperature-dependent materials work as in `MeltPool`: tables are resolved to effective constants for `ambient_temperature` when the pool is created (the original is kept as `source_material`). The keyhole thresholds are borrowed from Gaussian-beam studies and are not calibrated for ring beams, so the keyhole region reads as vapour-recoil risk. See [`examples/14_Ring_Heat_Source.ipynb`](examples/14_Ring_Heat_Source.ipynb) and the comparison with a Gaussian beam in [`examples/15_Gaussian_vs_Ring.ipynb`](examples/15_Gaussian_vs_Ring.ipynb), and a comparison with three published ring-beam studies (Ti-6Al-4V, IN718, 316L) in [`examples/16_Ring_Literature_Validation.ipynb`](examples/16_Ring_Literature_Validation.ipynb). The model, equations, derivations and case study are written up in [`docs/ring_heat_source_report.md`](docs/ring_heat_source_report.md), and the published work on ring beams in [`docs/ring_beam_literature_review.md`](docs/ring_beam_literature_review.md).

### `ThermalHistory` — Heat Accumulation
Superposes closed-form sources for earlier tracks, earlier layers (with a cooled baseplate) and rescans to give the effective preheat of the current track. `apply()` returns `ProcessParameters` with that preheat as `ambient_temperature`, so every other object uses it unchanged.

```python
from lpbf_map import ScanStrategy, ThermalHistory
strategy = ScanStrategy(track_length=5e-3, interlayer_time=2.0, layers_before=300, rescan_count=0)
history = ThermalHistory(material, params, strategy)   # params needs hatch_spacing (+ layer_thickness)
pool = MeltPool(material, history.apply())
history.plot_map('hatch_spacing', 'interlayer_time')   # strategy fields can be sweep axes too
```

### `DesignSpace` — Design of Experiments
Samples any number of process variables (including `ScanStrategy` fields such as `interlayer_time`), evaluates every candidate with the physics and the `DefectSuite`, and picks runs inside the predicted safe window (maximin or D-optimal, unit or dimensionless coordinates).

```python
space = DesignSpace(material, suite, variables={'laser_power': (80, 250), 'scan_speed': (0.4, 2.0),
                                                'hatch_spacing': (50e-6, 140e-6)},
                    fixed={'beam_radius': 40e-6, 'layer_thickness': 30e-6})
plan = space.select(16, space.candidates(1024), method='maximin', margin=0.05)
plan.to_csv('doe.csv')
```

### `MeltPoolCalibrator` — Bayesian Calibration
Fits absorptivity, an effective beam-radius scale and optionally a depth scale to measured single tracks (MAP + Laplace posterior), learns the remaining error with a Gaussian process and proposes the next runs.

```python
result = MeltPoolCalibrator(material, MeasurementSet.from_csv('tracks.csv'), fixed={'beam_radius': 40e-6}).fit()
print(result.summary())
```

### `PrintabilitySpace` — The Orchestrator
Evaluates a full parameter grid through the `DefectSuite` rules engine to classify every coordinate as Safe or Defective.

```python
from lpbf_map import PrintabilitySpace
from lpbf_map.defects import DefectSuite, BallingPlateauRayleighCriterion, LackOfFusionCriterion

suite = DefectSuite()
suite.add(1, BallingPlateauRayleighCriterion())
suite.add(2, LackOfFusionCriterion())

space = PrintabilitySpace(melt_pool=pool, defect_suite=suite)
space.evaluate()
space.plot_2d()
```

Every map (`PrintabilitySpace`, `RingPrintabilityMap`) takes a `plot_style`: `'smooth'` (default) draws Gaussian-smoothed, curved boundaries that compare well with experimental points, and `'voxel'` draws one cell per grid point, showing exactly what was computed. Set it once on the object or per call, e.g. `space.plot_2d(..., style='voxel')`. Values are stored in SI units and converted only for display.

---

## Theoretical Framework

### Thermal Modeling Strategy
- **Conduction Mode (Eagar-Tsai Model):** Utilizes a traveling Gaussian-distributed heat source on a semi-infinite substrate to predict surface dimensions ($W$ and $L$).
- **Deep Penetration Mode (Gladush-Smurov Model):** Accounts for keyhole physics by treating the laser as a cylindrical heat source, providing accurate depth ($D$) predictions in high-intensity regimes.
- **Dimensionless Scaling (Rubenchik Model):** Normalizes spatial coordinates and thermal variables to determine melt pool dimensions via universal functions ($g$) and normalized enthalpy ($B$).
- **Ring Source (Eagar-Tsai, blurred ring):** Convolving a ring of radius $R$ with the Gaussian kernel keeps the Eagar-Tsai time integral; only its lateral factor changes, to $\frac{2}{d}\exp\left(-\frac{(\rho-R)^2}{d}\right)\tilde I_0\left(\frac{2\rho R}{d}\right)$ with $d = a^2 + 4\alpha s$ and $\tilde I_0 = e^{-\xi} I_0(\xi)$.

### Defect Evaluation Criteria

Each defect criterion is encapsulated within an isolated Python module in `src/lpbf_map/defects/` and adheres to a standardized API. This modularity allows the framework to evaluate each physical instability independently.

| Defect Type | Analytical Model | Module | Defect Condition (Returns `True`) |
| :--- | :--- | :--- | :--- |
| **Balling** | Plateau-Rayleigh | `balling.py` | $length/width \ge 2.3$ |
| **Balling** | Yadroitsev Stability | `balling_yadroitsev.py` | $(\pi \cdot width/length) \le \sqrt{2/3}$ |
| **Lack of Fusion** | Geometric Overlap | `lof.py` | $(hatch\_spacing/width)^2 + layer\_thickness/depth \ge 1.0$ |
| **Lack of Fusion** | Depth-to-Layer Ratio | `lof_depth_ratio.py` | $depth \le layer\_thickness \cdot threshold$ |
| **Keyholing** | Geometric Ratio | `keyhole_geometric.py` | $width/depth < threshold$ |
| **Keyholing** | King Normalized Enthalpy | `keyhole_king.py` | $\frac{A \cdot P}{\pi \rho C_p T_m \sqrt{\alpha v a^3}} > \frac{\pi T_b}{T_m}$ |
| **Keyholing** | Gan Universal | `keyhole_gan.py` | $\frac{A \cdot P}{(T_m - T_{amb}) \pi \rho C_p \sqrt{\alpha v a^3}} > 6.0$ |
| **Hot cracking** | Freezing range, terminal range, Kou index, Clyne–Davies CSC, RDG (experimental) | `hot_cracking.py` | value $>$ user-set threshold (see `docs/defect_suite.md`) |

> For details on the priority routing and how to write custom defect plugins, see [`docs/defect_suite.md`](docs/defect_suite.md).

#### Ring-Adapted Criteria (`RingMeltPool.defect_indicators`)

A ring inflates the overall width, so the criteria are applied to the parts of the pool that behave like a track: the flanks of the depth profile $d(y)$ and the separate surface tracks.

| Defect Type | Indicator | Defect Condition (Returns `True`) |
| :--- | :--- | :--- |
| **Lack of Fusion** | Profile overlap $D_{ov}(h) = \min_y \max_k d(y - k\,h)$ | $D_{ov} / layer\_thickness < 1$ |
| **Balling** | Yadroitsev on one surface track of width $w$ | $(\pi \cdot w/length) \le \sqrt{2/3}$ |
| **Keyholing (proxy)** | Deepest flank, and depth of the boiling zone | $depth/width > 1/2.3$ per flank, or $vapour\_depth > beam\_radius$ |

---

## Visualization

### 2D Printability Map
<div align="center">
  <img src="examples/plots/ti64_printability_map.png" alt="printability_map" width="450">
</div>

### All Defects Overlay
<div align="center">
  <img src="examples/plots/ti64_all_defects_map.png" alt="all_defects_map" width="450">
</div>

### Defect Criterion Sweep
<div align="center">
  <img src="examples/plots/ti64_keyhole_geometric_sweep.png" alt="keyhole_geometric_sweep" width="450">
</div>

### 3D Safe Zone Evolution
<div align="center">
  <img src="examples/plots/ti64_3d_beam_radius.png" alt="3d_safe_zone" width="450">
</div>

### Melt Pool Thermal Cross-Section
<div align="center">
  <img src="examples/plots/grid_meltpool_side_view.png" alt="melt_pool_grid" width="450">
</div>

### Schematic Microstructure
<div align="center">
  <img src="examples/plots/ti64_microstructure_transverse.png" alt="microstructure" width="450">
</div>

### Melt Pool Dimensions Sweep
<div align="center">
  <img src="examples/plots/2d_dimensions.png" alt="melt_pool_dimensions" width="450">
</div>

### Ring Melt Pool Thermal Views
Top view with the ring outline, longitudinal side view, and transverse cross-section with the melting (cyan) and boiling (white) isotherms, the flanks and the neighbouring tracks.
<div align="center">
  <img src="examples/plots/ring_top_view.png" alt="ring_top_view" width="450">
</div>
<div align="center">
  <img src="examples/plots/ring_side_view.png" alt="ring_side_view" width="450">
</div>
<div align="center">
  <img src="examples/plots/ring_cross_section.png" alt="ring_cross_section" width="450">
</div>

### Gaussian vs Ring Heat Source
<div align="center">
  <img src="examples/plots/gauss_vs_ring_sections.png" alt="gaussian_vs_ring_sections" width="450">
</div>
<div align="center">
  <img src="examples/plots/gauss_vs_ring_printability.png" alt="gaussian_vs_ring_printability" width="700">
</div>

---

## Material Database

Materials are stored as JSON files in `src/lpbf_map/database/` and shipped with the package. To add a new material, create a JSON file following this structure:

```json
{
    "name": "NiTi",
    "density": 6100,
    "specific_heat": 510,
    "thermal_conductivity": 4.4,
    "boiling_temperature": 3033,
    "melting_temperature": 1583,
    "absorptivity": 0.32,
    "electrical_resistivity": 8.2e-7
}
```

| JSON Key | Description | Symbol | Units |
| :--- | :--- | :---: | :--- |
| `density` | Density | $\rho$ | $kg/m^{3}$ |
| `specific_heat` | Specific Heat Capacity | $C_{p}$ | $J/(kg \cdot K)$  |
| `thermal_conductivity` | Thermal Conductivity | $k$ | $W/(m \cdot K)$  |
| `boiling_temperature` | Boiling Temperature | $T_{b}$ | $K$  |
| `melting_temperature` | Melting Temperature | $T_{m}$ | $K$  |
| `absorptivity` | Laser Absorptivity | $A$ | Dimensionless  |
| `electrical_resistivity` | Electrical Resistivity | $\rho_{e}$ | $\Omega \cdot m$  |

> All properties should be extracted at or near the material's melting point.

---

## Naming Conventions

The codebase enforces descriptive, self-documenting variable names in all public APIs:

| Descriptive Name | Legacy Symbol | SI Unit |
| :--- | :---: | :--- |
| `laser_power` | `P` | $W$ |
| `scan_speed` | `v` | $m/s$ |
| `beam_radius` | `a` | $m$ |
| `hatch_spacing` | `h` | $m$ |
| `layer_thickness` | `t` | $m$ |
| `density` | $\rho$ | $kg/m^3$ |
| `thermal_diffusivity` | $\alpha$ | $m^2/s$ |

Mathematical shorthand is permitted only as local variables inside solver scopes, with explicit mapping comments. See [`docs/naming_conventions.md`](docs/naming_conventions.md) for the full reference.

---

## Project Structure

```
├── src/lpbf_map/               # Main package
│   ├── __init__.py             # Public API exports
│   ├── materials.py            # Material class + factory pattern
│   ├── parameters.py           # ProcessParameters class
│   ├── meltpool.py             # MeltPool physics hub
│   ├── ring_meltpool.py        # RingMeltPool: ring-shaped beam, depth profile, flanks, ring defect indicators
│   ├── ring_meltpool_plots.py  # Ring top view, side view, transverse cross-section
│   ├── ring_printability.py    # RingPrintabilityMap: power x speed maps for ring beams
│   ├── printability.py         # PrintabilitySpace orchestrator
│   ├── meltpool_plots.py       # Thermal cross-section visualizations
│   ├── printability_plots.py   # Processing map visualizations
│   ├── solidification.py       # G, R, cooling rate, CET, grain growth direction
│   ├── solidification_plots.py # Solidification fields, G–R maps, microstructure
│   ├── heat_accumulation.py    # ScanStrategy + ThermalHistory (preheat from tracks/layers/rescans)
│   ├── heat_accumulation_plots.py
│   ├── solidification_path.py  # Scheil paths + hot-cracking indices
│   ├── design.py               # DesignSpace / DOE
│   ├── calibration.py          # Bayesian calibration, GP, next experiments
│   ├── database/               # Packaged JSON material library
│   └── defects/                # Modular defect plugin system
│       ├── base.py             # DefectCriterion ABC + DefectSuite
│       ├── balling.py          # Plateau-Rayleigh criterion
│       ├── lof.py              # Geometric overlap criterion
│       ├── keyhole_king.py     # King normalized enthalpy
│       └── ...
├── tests/                      # pytest test suite
├── examples/                   # Jupyter notebook tutorials
├── docs/                       # Extended documentation
├── pyproject.toml              # Build configuration (PEP 621)
└── LICENSE                     # GPLv3
```

---

## Dependencies

| Library | Usage |
| :--- | :--- |
| **NumPy** ≥ 1.22 | Vectorized grid evaluation, array broadcasting |
| **SciPy** ≥ 1.8 | Numerical boundary solvers (`brentq`, `minimize_scalar`), integration (`fixed_quad`), grain tracing (`cKDTree`, interpolation) |
| **Matplotlib** ≥ 3.6 | 2D/3D printability maps, thermal contour plots |

---

## References

- B. Zhang et al., "An efficient framework for printability assessment in laser powder bed fusion metal additive manufacturing," *Additive Manufacturing*, vol. 46, p. 102018, 2021.
- S. Sheikh et al., "High-throughput alloy and process design for metal additive manufacturing," *npj Computational Materials*, vol. 11, no. 1, 2025.
- T. W. Eagar and N.-s. Tsai, "Temperature fields produced by traveling distributed heat sources," *Welding Journal*, vol. 62, no. 12, pp. 346s-355s, 1983.
- J.-N. Zhu et al., "Predictive analytical modelling and experimental validation of processing maps in additive manufacturing of nitinol alloys," *Additive Manufacturing*, vol. 38, p. 101802, 2021.
- S. Sheikh et al., "An automated computational framework to construct printability maps for additively manufactured metal alloys," *npj Computational Materials*, vol. 10, no. 1, 2024.
- Thermo-Calc Software AB, "Thermo-Calc Software Additive Manufacturing Module," Solna, Sweden, 2026.
- L. Johnson et al., "Assessing printability maps in additive manufacturing of metal alloys," *SSRN Electronic Journal*, 2019.
- N. Wu, B. Whalen, J. Ma, and P. V. Balachandran, "Probabilistic printability maps for laser powder bed fusion via functional calibration and uncertainty propagation," *JCISE*, vol. 24, no. 11, 2024.
- X. Huang et al., "Hybrid microstructure-defect printability map in laser powder bed fusion additive manufacturing," *Computational Materials Science*, vol. 209, p. 111401, 2022.
- I. Yadroitsev et al., "Single track formation in selective laser melting of metal powders," *JMPT*, vol. 210, no. 12, pp. 1624-1631, 2010.
- R. Seede et al., "An ultra-high strength martensitic steel fabricated using selective laser melting," *Acta Materialia*, vol. 186, pp. 199-214, 2020.
- W. E. King et al., "Observation of keyhole-mode laser melting in laser powder-bed fusion additive manufacturing," *JMPT*, vol. 214, no. 12, pp. 2915-2925, 2014.
- Z. Gan et al., "Universal scaling laws of keyhole stability and porosity in 3D printing of metals," *Nature Communications*, vol. 12, no. 1, 2021.
- S. Sinha and T. Mukherjee, "Mitigation of gas porosity in additive manufacturing using experimental data analysis and mechanistic modeling," *Materials*, vol. 17, no. 7, p. 1569, 2024.
- A. M. Rubenchik, W. E. King, and S. S. Wu, "Scaling laws for the additive manufacturing," *JMPT*, vol. 257, pp. 234-243, 2018.
- D. Schuöcker, *Handbook of the Eurolaser Academy*, Springer International Publishing.
- J. D. Hunt, "Steady state columnar and equiaxed growth of dendrites and eutectic," *Materials Science and Engineering*, vol. 65, no. 1, pp. 75-83, 1984.
- M. Gäumann, C. Bezençon, P. Canalis, and W. Kurz, "Single-crystal laser deposition of superalloys: processing–microstructure maps," *Acta Materialia*, vol. 49, no. 6, pp. 1051-1062, 2001.
- W. Kurz and D. J. Fisher, *Fundamentals of Solidification*, Trans Tech Publications.
- H. S. Carslaw and J. C. Jaeger, *Conduction of Heat in Solids*, 2nd ed., Oxford University Press, 1959.
- F. W. J. Olver et al. (eds.), *NIST Digital Library of Mathematical Functions*, §10.32 and §10.40 (modified Bessel functions), https://dlmf.nist.gov/10.

## Citation
If you use this simulator in your research, please cite it as:
> [Ilídio Costa] ([2026]). Predictive Modeling Of L-PBF Printability Maps (v1.0.0). Zenodo. https://doi.org/10.5281/zenodo.19118312

## License
Distributed under the **GPLv3 License**. See `LICENSE` for details.

## Author
**Ilídio Costa**
*Personal Project Report: PP-LPBF-PMOLPM-001*

## Contributing
Contributions are what make the research community thrive! Whether you are a materials scientist or a software engineer, your input is welcome.

Please read [CONTRIBUTING.md](CONTRIBUTING.md) for details on our code of conduct and the process for submitting pull requests.
