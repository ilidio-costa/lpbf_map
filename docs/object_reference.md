# Architecture and Object Reference

This document provides a detailed breakdown of the `lpbf_map` library's core architecture and object-oriented design.

## System Flowchart

The library follows a strict **Composition over Inheritance** model to represent physical and operational domains. The objects form a chain of custody where fundamental properties feed into complex solver engines. Shared equations (solidification) and shared plotting live in plain modules that the objects call from their own methods; they are not objects themselves.

```mermaid
flowchart TD
    %% --- Nodes Definition ---

    %% Material Section
    Mat[Material]:::headerNode --> MatAttr("• name<br>• density<br>• specific_heat<br>• thermal_conductivity<br>• melting_temperature<br>• boiling_temperature<br>• absorptivity<br>• thermal_diffusivity<br>• resolve(T) for temperature tables"):::attrNode

    %% Process Parameters Section
    Proc[Process Parameters]:::headerNode --> ProcAttr("• laser_power<br>• scan_speed<br>• beam_radius<br>• hatch_spacing<br>• layer_thickness<br>• ambient_temperature<br>• wavelength"):::attrNode

    %% Melt Pool Section (Gaussian beam)
    Melt[Melt Pool]:::headerNode --> MeltAttr("• length / width / depth<br>• dimensions<br>• temperature_gradient, cooling_rate, ...<br>• solidification_front(view)<br>• plot_side_view() / plot_top_view()"):::attrNode

    %% Ring Melt Pool Section
    Ring[Ring Melt Pool]:::headerNode --> RingAttr("• dimensions (length, width, depth,<br>  center_depth, gap_width, vapour_depth)<br>• flanks / overlap_depth(h)<br>• defect_indicators()<br>• temperature_gradient, cooling_rate, ...<br>• solidification_front(view)<br>• plot_top_view() / plot_side_view() / plot_cross_section()"):::attrNode

    %% Defect State Section
    Defect[Defect Suite & Criteria]:::headerNode --> DefectAttr("• check(melt_pool, idx)<br>• LackOfFusionCriterion<br>• LackOfFusionDepthRatioCriterion<br>• BallingYadroitsevCriterion<br>• BallingPlateauRayleighCriterion<br>• KeyholeCriterion<br>• KeyholeGeometricCriterion<br>• KeyholeGanCriterion<br>• KeyholeKingCriterion"):::attrNode

    %% Shared modules
    Sol[["solidification.py<br>G, R, G·R, G/R, CET, spacing"]]:::moduleNode
    Plots[["printability_plots.py<br>style = smooth | voxel"]]:::moduleNode

    %% Final Outputs
    PrintSpace[Printability Space]:::finalNode
    RingMap[Ring Printability Map]:::finalNode

    %% --- Connections / Flow ---
    MatAttr --> Melt
    ProcAttr --> Melt
    MatAttr --> Ring
    ProcAttr --> Ring

    MeltAttr --> PrintSpace
    DefectAttr --> PrintSpace
    RingAttr --> RingMap

    Sol -. called by methods .-> Melt
    Sol -. called by methods .-> Ring
    Plots -. draws .-> PrintSpace
    Plots -. draws .-> RingMap

    %% --- Styling & Theme ---
    classDef headerNode fill:#f9f9f9,stroke:#333,stroke-width:2px,font-weight:bold;
    classDef attrNode fill:#fff,stroke:#555,stroke-width:1px,text-align:left;
    classDef finalNode fill:#f0f7ff,stroke:#0066cc,stroke-width:2px,font-weight:bold;
    classDef moduleNode fill:#fffaf0,stroke:#b8860b,stroke-width:1px,stroke-dasharray:4 2;
```

---

## 1. `Material`
**Purpose**: Represents the intrinsic physical and thermal properties of the alloy. It is the static component of the simulation. Uses the Factory Pattern to load properties from a local JSON database.

### Initialization
```python
material = Material.from_library("Ti64")
```

### Properties
All numeric fields support `float` or vectorized `np.ndarray` inputs.

* `name` (str): Material name/identifier.
* `density` (float | np.ndarray): Density in $kg/m^3$.
* `specific_heat` (float | np.ndarray): Specific heat capacity in $J/(kg \cdot K)$.
* `thermal_conductivity` (float | np.ndarray): Thermal conductivity in $W/(m \cdot K)$.
* `melting_temperature` (float | np.ndarray): Melting point in $K$.
* `boiling_temperature` (float | np.ndarray): Boiling point in $K$.
* `absorptivity` (float | np.ndarray): Baseline optical absorptivity coefficient (0-1).
* `thermal_diffusivity` (float | np.ndarray | None): Automatically computed based on $k / (\rho \cdot c_p)$ in $m^2/s$ if not provided.
* `electrical_resistivity` (float | np.ndarray | None): Electrical resistivity in $\Omega \cdot m$. Used by the Hagen-Rubens model to compute absorptivity.

### Methods
* `calculate_absorptivity(method: str = 'hagen-rubens', **kwargs)`: Updates `self.absorptivity` based on wavelength and electrical resistivity.
* `from_library(material_name: str) -> "Material"`: Class method that loads from the packaged JSON database (e.g. `Al6061`, `MoNbTaW`, `NiTi_Sheikh`, `Ti64`).
* `from_dict(data: dict, name: str = "Custom") -> "Material"`: Class method to create a material from a dictionary.

---

## 2. `ProcessParameters`
**Purpose**: Represents the operational machine configuration for L-PBF. Fields support single floats or vectorized NumPy arrays for rapid evaluation grids.

### Initialization
```python
params = ProcessParameters(
    laser_power=200, 
    scan_speed=1.0, 
    beam_radius=50e-6
)
```

### Properties
* `laser_power` (float | np.ndarray): Power of the laser in Watts ($W$).
* `scan_speed` (float | np.ndarray): Velocity of the laser in $m/s$.
* `beam_radius` (float | np.ndarray): Laser beam radius in $m$.
* `hatch_spacing` (float | np.ndarray | None): Distance between adjacent scan tracks in $m$. Required by Lack of Fusion defects. Defaults to `None`.
* `layer_thickness` (float | np.ndarray | None): Powder layer thickness in $m$. Required by Lack of Fusion defects. Defaults to `None`.
* `ambient_temperature` (float | np.ndarray): Baseplate preheating temperature in $K$. Defaults to 298.0K.
* `wavelength` (float | np.ndarray | None): Laser wavelength in $m$. Used to compute absorptivity via the Hagen-Rubens model. Defaults to `None`.
* `shape` (tuple): The N-dimensional grid shape resulting from broadcasting arrays (instance attribute).
* `is_vectorized` (bool): True if parameters evaluate a multidimensional space (computed property).
* `linear_energy_density` (np.ndarray): Linear Energy Density ($LED$) in $J/m$.
* `areal_energy_density` (np.ndarray | None): Areal Energy Density ($AED$) in $J/m^2$. `None` if `hatch_spacing` is missing.
* `volumetric_energy_density` (np.ndarray | None): Volumetric Energy Density ($VED$) in $J/m^3$. `None` if `hatch_spacing` or `layer_thickness` is missing.

### Methods
* `get_point(index_tuple: tuple) -> ProcessParameters`: Extracts a single scalar `ProcessParameters` object from a specific point in the N-dimensional space.

---

## 3. `MeltPool`
**Purpose**: The central physics hub. It is the physical manifestation of the laser-material interaction. It acts as a lazy data proxy, only executing complex Eagar-Tsai and Rubenchik solver integration when specific dimensions are requested.

### Initialization
```python
pool = MeltPool(material=material, parameters=params)
```

### Properties
* `length` (np.ndarray): The physical length of the melt pool trailing the laser in $m$.
* `width` (np.ndarray): The full lateral width of the melt pool in $m$.
* `depth` (np.ndarray): The maximum penetration depth into the substrate in $m$.
* `dimensions` (tuple): Returns a 3-tuple `(length, width, depth)` arrays. Evaluates the physics engines the first time it is called.
* `normalized_enthalpy` (np.ndarray): The King's Normalized Enthalpy matrix.
* `dwell_time_ratio` (np.ndarray): The dwell time ratio parameter (p).
* `custom_dimensions` (tuple | None): Optional pre-computed dimensions to bypass solvers.

### Methods
* `get_property(name: str, idx: tuple = None)`: Safely extracts a scalar value or array from the underlying Material or ProcessParameters based on the provided index.

### Solidification properties and methods
All are computed on first use and cached. They call the shared functions in `solidification.py` (see section 6), so `RingMeltPool` has the same names.

* `solidification_summary` (dict): grid-shaped centreline statistics, keys `G_mean`, `G_max`, `R_mean`, `cooling_rate_mean`, `cooling_rate_max`, `morphology_factor_mean`, `equiaxed_fraction_mean`, `spacing_mean`.
* `temperature_gradient`, `max_temperature_gradient` (np.ndarray): mean and maximum G on the solidification front in $K/m$.
* `solidification_rate` (np.ndarray): mean R in $m/s$.
* `cooling_rate`, `max_cooling_rate` (np.ndarray): mean and maximum G·R in $K/s$.
* `morphology_factor` (np.ndarray): mean G/R in $K \cdot s/m^2$.
* `equiaxed_fraction`, `cell_spacing` (np.ndarray): Hunt/Gäumann equiaxed fraction and cell spacing (NaN without the Material's constants).
* `solidification_front(view='transverse', idx=None, resolution=60) -> dict`: G, R, G·R, G/R and growth direction over a cross-section (`'transverse'`) or along depth on the centreline (`'longitudinal'`). The keys are listed in section 6.
* `plot_solidification_fields(idx=None)`, `plot_gr_map(idx=None)`, `plot_microstructure(view='transverse', idx=None)`, `plot_solidification_map(quantity, x_axis, y_axis)`.

### Methods (Bridge Pattern Visualizers)
* `plot_side_view(save_path=None, resolution=100, remove_background=False)`: Plots a high-fidelity thermal contour map of the XZ plane. Automatically plots a grid of maps if `params` are vectorized.
* `plot_top_view(save_path=None, resolution=100, remove_background=False)`: Plots a high-fidelity thermal contour map of the XY plane.
* `plot_dimensions(sweep_axis: str, save_path=None)`: Plots the melt pool dimensions against a 1D parameter sweep.
* `plot_dimensions_2d(x_axis: str, y_axis: str, fixed_indices=None, save_path=None)`: Plots a 2D contour map of Length, Width, and Depth.

---

## 4. `DefectSuite` & `DefectCriterion`
**Purpose**: Decoupled rules engine defining physical limitations. Each `DefectCriterion` enforces a specific boundary condition. `DefectSuite` chains them together by priority.

**Note**: Defect classes are **not** exported from the top-level package and must be imported directly from `lpbf_map.defects`.

### Available Criteria
* `LackOfFusionCriterion()`: Seede et al. (2020) inter-track overlap: lack of fusion when (h/W)² + t/(t+D) ≥ 1.
* `LackOfFusionDepthRatioCriterion(threshold=1.0)`: Ensures depth exceeds `layer_thickness * threshold`.
* `BallingYadroitsevCriterion()`: Ensures `(π * width / length) <= sqrt(2/3)` to prevent capillary instability.
* `BallingPlateauRayleighCriterion(threshold=2.3)`: Ensures the length-to-width ratio does not exceed the threshold.
* `KeyholeCriterion(threshold=2.3)`: Ensures the width-to-depth ratio does not fall below the threshold.
* `KeyholeGeometricCriterion(threshold=2.0)`: Flags keyholing when the depth exceeds `threshold` beam radii (D > threshold·a). For the width-to-depth ratio (W/D < threshold) use `KeyholeCriterion`.
* `KeyholeGanCriterion()`: Energy density threshold based on Gan's keyhole model.
* `KeyholeKingCriterion(threshold=None)`: King et al. (2014) normalised enthalpy ΔH/h_s = A·P/(h_s·√(π·α·v·σ³)), h_s = ρ·c_p·T_m, σ = a/√2; keyhole when above π·T_b/T_m (default) or a given threshold.

### Initialization
```python
from lpbf_map.defects import DefectSuite, BallingYadroitsevCriterion, LackOfFusionCriterion

suite = DefectSuite()
suite.add(1, BallingYadroitsevCriterion())
suite.add(2, LackOfFusionCriterion())
```

### Methods
* `evaluate(melt_pool: MeltPool, idx: tuple) -> int`: Given a `MeltPool` context and a grid index, routes the context through the active rules and returns the resulting defect state ID (0 for Safe, >0 for defective).

---

## 5. `PrintabilitySpace`
**Purpose**: The master orchestrator. Takes the evaluated N-dimensional `MeltPool` grid and runs it through the `DefectSuite` rules engine to classify every point.

### Initialization
```python
space = PrintabilitySpace(melt_pool=pool, defect_suite=suite, plot_style='smooth')
space.evaluate()
```

`plot_style` sets how regions are drawn in every plot: `'smooth'` (default; Gaussian-smoothed, curved boundaries) or `'voxel'` (one flat cell per grid point). Each plot method also takes `style=` to override it for one figure.

### Properties
* `defect_map` (np.ndarray): An N-dimensional integer array mapping exactly to the `params.shape`, where each value corresponds to the defect state ID.
* `defect_labels` (dict): Dictionary mapping defect IDs to their descriptive names (e.g., `{0: "Safe", 1: "BallingYadroitsevCriterion"}`).

### Methods (Bridge Pattern Visualizers & Helpers)
* `query_material(property_name: str) -> float`: Queries a material property.
* `get_parameter_value(name: str, index: tuple) -> float`: Returns the process parameter value at a given grid index.
* `slice_2d(x_axis: str, y_axis: str, fixed_indices: Optional[dict] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]`: Returns the X, Y grids and 2D defect map for a given slice.
* `plot_2d(x_axis="scan_speed", y_axis="laser_power", fixed_indices=None, save_path=None)`: Extracts a 2D plane and plots the full color-coded processing map with safe zones and defect boundaries.
* `plot_3d_safe_zone(x_axis="scan_speed", y_axis="laser_power", z_axis="beam_radius", save_path=None)`: Renders a 3D volume showing how the safe printability window shifts across a third variable (like beam radius or hatch spacing).
* `plot_individual_defects(...)`, `plot_value_map(criterion, ...)`, `plot_criterion_sweep(...)`: one panel per defect, a continuous criterion value, and a threshold sweep. All plot methods accept `style='smooth' | 'voxel'`.


### Article criterion labels

| Article label | Class |
| :--- | :--- |
| ball01 | `BallingPlateauRayleighCriterion()` (L/W ≥ 2.3) |
| ball02 | `BallingYadroitsevCriterion()` (πW/L ≤ √(2/3)) |
| lof01 | `LackOfFusionDepthRatioCriterion(threshold=1.0)` (D ≤ t; default 1.5 is the 50 % overlap variant) |
| lof04 | `LackOfFusionCriterion()` (Seede overlap) |
| key06 | `KeyholeCriterion(threshold=2.3)` (W/D < 2.3) |

---

## 6. `solidification.py` (shared module, not an object)
**Purpose**: One place for the solidification equations. `MeltPool` and `RingMeltPool` call these functions from their own properties and methods, each passing its temperature field as a callable `field(x, y, z, with_gradient=False)`.

* `final_freezing_front(field, y, z, x_grid, melting_temperature)`: for each point, the position where it last re-solidifies, x_f = min{x : T ≥ T_m}, and the temperature gradient there. Under a ring a point can melt, freeze and remelt; only the last freezing is kept. For a Gaussian beam this is the trailing isotherm.
* `solidification_front(field, scan_speed, melting_temperature, consts, x_tail=, x_head=, width=, depth=, centreline_depth=None, view='transverse', resolution=60) -> dict`
* `front_statistics(front) -> dict`: means and maxima (the keys of `solidification_summary`).
* `gaussian_field(...)`: the Eagar-Tsai field of a Gaussian beam as such a callable.

A solidification front is a plain `dict`:

| Key | Meaning |
| :--- | :--- |
| `view` | `'transverse'` (y–z section) or `'longitudinal'` (depth at y = 0) |
| `y`, `z`, `melted`, `x_front` | point coordinates [m], melted mask, x of the last freezing [m] |
| `temperature_gradient` | G [K/m] |
| `solidification_rate` | R = v·∂T/∂x / G [m/s] |
| `cooling_rate` | G·R [K/s] |
| `morphology_factor` | G/R [K·s/m²] |
| `growth_direction` | unit vector (x, y, z) along ∇T |
| `equiaxed_fraction`, `morphology` | Hunt/Gäumann φ and 0 columnar / 1 mixed / 2 equiaxed (None without constants) |
| `characteristic_spacing` | cell / dendrite spacing [m] (None without constants) |
| `peak_temperature` | peak T reached at each point [K] |
| `melting_temperature`, `meltpool_width`, `meltpool_depth` | scalars used by the plots |

---

## 7. `RingMeltPool`
**Purpose**: Melt pool of a ring-shaped beam (a ring of radius `ring_radius` blurred by a Gaussian of 1/e radius `beam_radius`, optionally with a centre spot carrying `center_power_fraction` of the power). Takes scalar `ProcessParameters`. With `ring_radius=0` it reproduces `MeltPool`.

### Initialization
```python
from lpbf_map import RingMeltPool
ring = RingMeltPool(material, params, ring_radius=150e-6, center_power_fraction=0.0, center_radius=None)
```

### Properties
* `dimensions` (`RingDimensions`): `length`, `width`, `depth`, `center_depth` (depth at y = 0, the valley between the flanks), `gap_width` (unmelted surface strip on the centreline), `vapour_depth`, `x_tail`, `x_front`, and the depth profile `y_profile`, `depth_profile`. The same names are also properties of the pool.
* `flanks` (list of `Flank`): the separate lobes of the depth profile, each with its own `width`, `depth` and `aspect_ratio`.
* `surface_tracks` (tuple): number of separate melted strips on the surface and the width of one.
* Solidification: the same properties as `MeltPool` (`solidification_summary`, `temperature_gradient`, `cooling_rate`, ...), as scalars, computed over the transverse section because the ring centreline can stay solid. `solidification_resolution` (default 40) sets the section grid.

### Methods
* `temperature_field(x, y, z=0)`: steady temperature in the moving frame [K].
* `overlap_depth(hatch_spacing)`: depth remelted everywhere between neighbouring tracks, min over y of max over tracks of d(y − k·h).
* `defect_indicators(hatch_spacing=None, layer_thickness=None, ...) -> dict`: lack of fusion (`lof_ratio` = overlap depth / layer thickness < 1), balling (Yadroitsev πw/L on one surface track), keyhole proxy (`flank_aspect_ratio` > 1/2.3 or `vapour_depth_ratio` > 1).
* `solidification_front(view='transverse', resolution=60) -> dict`, `plot_solidification_fields()`, `plot_gr_map()`, `plot_microstructure(view)`.
* `plot_top_view()`, `plot_side_view(y_slice=0.0)`, `plot_cross_section()`: thermal views with melting and boiling isotherms.

---

## 8. `RingPrintabilityMap`
**Purpose**: Power × speed processing map for a ring beam, built from `RingMeltPool.defect_indicators`. Values are stored in SI units and converted for display only.

### Initialization
```python
from lpbf_map import RingPrintabilityMap
rpm = RingPrintabilityMap(material, ring_radius=150e-6, laser_power=np.linspace(150, 700, 12),
                          scan_speed=np.linspace(0.2, 2.0, 12), beam_radius=40e-6,
                          hatch_spacing=150e-6, layer_thickness=40e-6, plot_style='smooth')
rpm.evaluate(n_jobs=-1)     # dimensions and defect indicators, in parallel (joblib if installed)
```

### Properties
* `results` (dict): grids (rows powers, columns speeds) of dimensions, indicators and defect flags.
* `defect_map` (np.ndarray): 0 safe, 1 balling, 2 lack of fusion, 3 keyhole; on overlap the lowest id wins, as in `DefectSuite`.

### Methods
* `results_for(key)`: one grid; solidification keys (`G_mean`, `cooling_rate_mean`, ...) are computed on first request and cached, so `evaluate()` has no solidification switch.
* `plot_map(style=None)`, `plot_individual_defects(style=None)`, `plot_indicator(key, threshold=None, style=None)`: `style` overrides `plot_style` (`'smooth'` or `'voxel'`).
