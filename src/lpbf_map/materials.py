import json
from dataclasses import dataclass, replace
from typing import Optional, Union
import numpy as np
import importlib.resources

@dataclass
class TemperatureTable:
    """
    Temperature-dependent property given as points, with linear interpolation between them.

        TemperatureTable(temperature=[298, 1000, 1877], value=[6.7, 15.0, 28.0])
        JSON: {"temperature": [298, 1000, 1877], "value": [6.7, 15.0, 28.0]}

    Outside the table the end values are held (no extrapolation). Two points (e.g. a room-
    and a high-temperature value) give a straight line between them.
    """
    temperature: np.ndarray     # [K], strictly increasing
    value: np.ndarray           # property in its SI unit

    def __post_init__(self):
        T = np.asarray(self.temperature, dtype=float).ravel()
        v = np.asarray(self.value, dtype=float).ravel()
        if T.size != v.size or T.size < 1:
            raise ValueError("TemperatureTable needs equally long, non-empty temperature and value lists.")
        if np.any(np.diff(T) <= 0):
            raise ValueError("TemperatureTable temperatures must be strictly increasing.")
        self.temperature, self.value = T, v
        # cumulative integral of the piecewise-linear curve at the breakpoints
        self._cum = np.r_[0.0, np.cumsum(0.5 * (v[1:] + v[:-1]) * np.diff(T))]

    @classmethod
    def from_json(cls, data) -> "TemperatureTable":
        return cls(data["temperature"], data["value"])

    def __call__(self, T):
        """ Linearly interpolated value at temperature(s) T [K]. """
        return np.interp(np.asarray(T, dtype=float), self.temperature, self.value)

    def _integral(self, x):
        T, v, cum = self.temperature, self.value, self._cum
        x = np.asarray(x, dtype=float)
        k = np.clip(np.searchsorted(T, x, side='right') - 1, 0, max(T.size - 2, 0))
        inside = cum[k] + (np.clip(x, T[0], T[-1]) - T[k]) * 0.5 * (v[k] + self(np.clip(x, T[0], T[-1])))
        below = (np.minimum(x, T[0]) - T[0]) * v[0]                 # held end value below the table
        above = (np.maximum(x, T[-1]) - T[-1]) * v[-1]              # held end value above the table
        return inside + below + above

    def mean(self, T_low, T_high):
        """ Exact average of the (piecewise-linear, end-held) curve over [T_low, T_high]; works on arrays. """
        a = np.asarray(T_low, dtype=float)
        b = np.asarray(T_high, dtype=float)
        a, b = np.minimum(a, b), np.maximum(a, b)
        with np.errstate(invalid='ignore', divide='ignore'):
            m = (self._integral(b) - self._integral(a)) / (b - a)
        return np.where(b > a, m, self(a))

    @property
    def bounds(self):
        return float(self.temperature[0]), float(self.temperature[-1])


def _as_property(value):
    """ Number / array → float ndarray; dict or TemperatureTable → TemperatureTable; None stays None. """
    if value is None or isinstance(value, TemperatureTable):
        return value
    if isinstance(value, dict):
        return TemperatureTable.from_json(value)
    return np.asarray(value, dtype=float)


# Properties that may be given as a TemperatureTable
TEMPERATURE_DEPENDENT_KEYS = ('density', 'specific_heat', 'thermal_conductivity', 'thermal_diffusivity',
                              'absorptivity', 'electrical_resistivity')


@dataclass
class Material:
    """
    Represents the thermophysical blueprint of an alloy for L-PBF modeling.
    Uses strict SI units (kg, m, s, W, K).

    All numeric properties are internally cast to NumPy arrays on initialisation,
    so that single-value materials and multi-value 'material sweeps' (e.g. a
    thermal_conductivity sweep) share a unified API and always expose `.shape`.

    Temperature-dependent properties: density, specific_heat, thermal_conductivity,
    thermal_diffusivity, absorptivity and electrical_resistivity may also be a TemperatureTable
    (JSON: {"temperature": [...], "value": [...]}). The analytical models need constants, so
    `resolve(ambient_temperature)` turns each table into one effective value according to
    `property_evaluation`:
        'mean'    (default) average over [T_0, T_m], T_0 = ambient / preheat temperature
        'ambient' value at T_0
        'melting' value at T_m
        a number  value at that temperature [K]
    MeltPool and ThermalHistory call resolve() automatically, so a swept or heat-accumulated
    T_0 gives each grid point its own effective properties. Constant inputs are unchanged.
    """
    name: str
    density: Union[float, np.ndarray]                # rho [kg/m^3]
    specific_heat: Union[float, np.ndarray]          # C_p [J/(kg*K)]
    thermal_conductivity: Union[float, np.ndarray]   # k [W/(m*K)]
    melting_temperature: Union[float, np.ndarray]    # T_m [K]
    boiling_temperature: Union[float, np.ndarray]    # T_b [K]
    absorptivity: Union[float, np.ndarray]           # A [dimensionless]
    thermal_diffusivity: Optional[Union[float, np.ndarray]] = None  # alpha [m^2/s]
    electrical_resistivity: Optional[Union[float, np.ndarray]] = None  # rho_e [Ohm*m]
    # --- Optional solidification / microstructure constants (see solidification.py) ---
    cet_coefficient: Optional[Union[float, np.ndarray]] = None      # a  [K^n·s/m], Hunt/Gäumann ΔT^n = a·R
    cet_exponent: Optional[Union[float, np.ndarray]] = None         # n  [-]
    nucleation_density: Optional[Union[float, np.ndarray]] = None   # N0 [1/m^3]
    spacing_coefficient: Optional[Union[float, np.ndarray]] = None  # a_s [m·(K/s)^n_s], λ = a_s·(G·R)^-n_s
    spacing_exponent: Optional[Union[float, np.ndarray]] = None     # n_s [-]
    # --- Optional hot-cracking data (see solidification_path.py and defects/hot_cracking.py) ---
    liquidus_temperature: Optional[Union[float, np.ndarray]] = None          # T_L [K]
    solidus_temperature: Optional[Union[float, np.ndarray]] = None           # T_S [K]
    solvent_melting_temperature: Optional[Union[float, np.ndarray]] = None   # T_f [K], analytic Scheil
    partition_coefficient: Optional[Union[float, np.ndarray]] = None         # k [-], analytic Scheil
    eutectic_temperature: Optional[Union[float, np.ndarray]] = None          # T_E [K], analytic Scheil
    scheil_temperature: Optional[np.ndarray] = None                          # T(f_s) table [K] (1D, one alloy)
    scheil_solid_fraction: Optional[np.ndarray] = None                       # f_s table [-]
    liquid_viscosity: Optional[Union[float, np.ndarray]] = None              # mu [Pa·s], RDG
    solidification_shrinkage: Optional[Union[float, np.ndarray]] = None      # beta = rho_s/rho_l - 1 [-], RDG
    thermal_expansion: Optional[Union[float, np.ndarray]] = None             # alpha_th [1/K], RDG
    cavitation_pressure: Optional[Union[float, np.ndarray]] = None           # cavitation depression dp_c [Pa], RDG
    dendrite_arm_spacing: Optional[Union[float, np.ndarray]] = None          # lambda_2 [m], RDG (else spacing law)
    latent_heat_fusion: Optional[Union[float, np.ndarray]] = None            # L_f [J/kg], DED powder-melting sink
    # --- How temperature tables become constants (see resolve) ---
    property_evaluation: Union[str, float] = 'mean'

    _OPTIONAL_KEYS = ('electrical_resistivity', 'cet_coefficient', 'cet_exponent',
                      'nucleation_density', 'spacing_coefficient', 'spacing_exponent',
                      'liquidus_temperature', 'solidus_temperature', 'solvent_melting_temperature',
                      'partition_coefficient', 'eutectic_temperature', 'scheil_temperature',
                      'scheil_solid_fraction', 'liquid_viscosity', 'solidification_shrinkage',
                      'thermal_expansion', 'cavitation_pressure', 'dendrite_arm_spacing',
                      'latent_heat_fusion')

    def __post_init__(self):
        """
        Casts all numeric properties to NumPy arrays and validates physical limits.
        Auto-calculates thermal diffusivity if it was not explicitly provided.
        """
        # --- NumPy casting: ensures every property exposes .shape uniformly ---
        for key in TEMPERATURE_DEPENDENT_KEYS:
            setattr(self, key, _as_property(getattr(self, key)))
        self.melting_temperature = np.asarray(self.melting_temperature, dtype=float)
        self.boiling_temperature = np.asarray(self.boiling_temperature, dtype=float)
        for key in self._OPTIONAL_KEYS:
            if key in TEMPERATURE_DEPENDENT_KEYS:
                continue
            if getattr(self, key) is not None:
                setattr(self, key, np.asarray(getattr(self, key), dtype=float))
        if isinstance(self.property_evaluation, str):
            if self.property_evaluation not in ('mean', 'ambient', 'melting'):
                raise ValueError("property_evaluation must be 'mean', 'ambient', 'melting' or a temperature [K].")
        else:
            self.property_evaluation = float(self.property_evaluation)

        # --- Physical validation (tables: every point) ---
        for key, label in (('density', 'Density'), ('specific_heat', 'Specific heat'),
                           ('thermal_conductivity', 'Thermal conductivity')):
            val = getattr(self, key)
            vals = val.value if isinstance(val, TemperatureTable) else val
            if np.any(vals <= 0):
                raise ValueError(f"{label} must be > 0. Got {vals}")

        # --- Derived property: alpha = k / (rho * C_p); with tables it is derived in resolve() ---
        if self.thermal_diffusivity is None and not self.is_temperature_dependent:
            self.thermal_diffusivity = self.thermal_conductivity / (self.density * self.specific_heat)

    # ------------------------------------------------------------ temperature dependence
    @property
    def temperature_dependent_properties(self) -> list:
        """ Names of the properties given as TemperatureTable. """
        return [k for k in TEMPERATURE_DEPENDENT_KEYS if isinstance(getattr(self, k), TemperatureTable)]

    @property
    def is_temperature_dependent(self) -> bool:
        return bool(self.temperature_dependent_properties)

    def effective_value(self, name: str, ambient_temperature=298.15):
        """ Effective constant of one property for the given ambient / preheat temperature(s). """
        val = getattr(self, name)
        if not isinstance(val, TemperatureTable):
            return val
        T0 = np.asarray(ambient_temperature, dtype=float)
        Tm = self.melting_temperature
        rule = self.property_evaluation
        if rule == 'mean':
            return val.mean(T0, Tm)
        if rule == 'ambient':
            return val(T0)
        if rule == 'melting':
            return val(np.broadcast_to(Tm, np.broadcast(T0, Tm).shape))
        return val(np.broadcast_to(rule, np.broadcast(T0, Tm).shape))

    def resolve(self, ambient_temperature=298.15) -> "Material":
        """
        Constant-property copy for the given ambient / preheat temperature(s) (scalar or grid).
        Returns self unchanged when no property is temperature dependent.
        """
        if not self.is_temperature_dependent:
            return self
        values = {k: self.effective_value(k, ambient_temperature) for k in TEMPERATURE_DEPENDENT_KEYS}
        diffusivity_given = isinstance(self.thermal_diffusivity, TemperatureTable) or (
            self.thermal_diffusivity is not None)
        if not diffusivity_given:
            values['thermal_diffusivity'] = None          # derived from the resolved k, rho, C_p
        return replace(self, **values)

    def plot_properties(self, ambient_temperature=298.15, temperature_range=None, save_path: Optional[str] = None):
        """ Plots each temperature table and marks the effective value used for the given T_0. """
        from .materials_plots import plot_temperature_tables
        return plot_temperature_tables(self, ambient_temperature, temperature_range, save_path=save_path)

    def calculate_absorptivity(self, wavelength: Union[float, np.ndarray], method: str = 'hagen_rubens') -> None:
        """
        Computes and updates `self.absorptivity` from a theoretical model.

        By default uses the Hagen-Rubens approximation, which requires
        `self.electrical_resistivity` to be set on this Material object.

        Args:
            wavelength: Laser wavelength in metres (m). Can be a scalar or array
                        matching the parameter sweep.
            method:     The analytical model to apply. Currently supported:
                        - 'hagen-rubens': Simplified Drude model,
                          A ≈ 0.365 * sqrt(electrical_resistivity / wavelength).

        Raises:
            ValueError: If `electrical_resistivity` is None when using 'hagen-rubens'.
            ValueError: If an unsupported method name is given.
        """
        method = method.lower().replace('-', '_')
        valid_methods = ['hagen_rubens', 'gusarov_smurov', 'boley_hex', 'boley_gaussian', 'boley_bimodal']
        
        if method not in valid_methods:
            raise ValueError(f"Unknown absorptivity method: '{method}'. Supported: {valid_methods}.")
            
        if self.electrical_resistivity is None:
            raise ValueError(
                f"Method '{method}' requires 'electrical_resistivity' to be set on the Material."
            )
            
        wavelength = np.asarray(wavelength, dtype=float)
        rho_e = self.electrical_resistivity
        table = isinstance(rho_e, TemperatureTable)
        if table and wavelength.ndim > 0:
            raise ValueError("With a temperature table for electrical_resistivity, pass a single wavelength.")

        # Base solid absorptivity via Hagen-Rubens (point by point for a resistivity table)
        As = 0.365 * np.sqrt((rho_e.value if table else rho_e) / wavelength)
        
        if method == 'hagen_rubens':
            absorptivity_raw = As
        elif method == 'gusarov_smurov':
            absorptivity_raw = (2 * np.sqrt(As)) / (1 + np.sqrt(As))
        elif method == 'boley_hex':
            absorptivity_raw = 0.0889 + 2.73 * As - 5.06 * (As**2) + 4.29 * (As**3)
        elif method == 'boley_gaussian':
            absorptivity_raw = 0.0413 + 2.89 * As - 5.36 * (As**2) + 4.50 * (As**3)
        elif method == 'boley_bimodal':
            absorptivity_raw = 0.104 + 2.39 * As - 3.31 * (As**2) + 2.20 * (As**3)

        # Physical constraint: absorptivity cannot exceed 1.0 (100%)
        absorptivity = np.minimum(absorptivity_raw, 1.0)
        self.absorptivity = TemperatureTable(rho_e.temperature, absorptivity) if table else absorptivity

    @classmethod
    def from_library(cls, material_name: str) -> "Material":
        """
        Factory method that loads a material from the native PyPI packaged JSON library.
        
        Args:
            material_name: Name of the material file (e.g. 'Ti64' for Ti64.json)
        """
        if not material_name.endswith('.json'):
            filename = f"{material_name}.json"
        else:
            filename = material_name
            
        try:
            # Using importlib.resources to guarantee resolution even when pip-installed
            with importlib.resources.open_text('lpbf_map.database', filename) as f:
                data = json.load(f)
                
            return cls(
                name=data.get("name", material_name),
                density=data.get("density", data.get("rho")),
                specific_heat=data.get("specific_heat", data.get("C_p")),
                thermal_conductivity=data.get("thermal_conductivity", data.get("k")),
                melting_temperature=data.get("melting_temperature", data.get("T_m")),
                boiling_temperature=data.get("boiling_temperature", data.get("T_b")), 
                absorptivity=data.get("absorptivity", data.get("A")),
                thermal_diffusivity=data.get("thermal_diffusivity", data.get("alpha")),
                electrical_resistivity=data.get("electrical_resistivity", data.get("rho_e")),
                **{k: data.get(k) for k in cls._OPTIONAL_KEYS[1:]},
                property_evaluation=data.get("property_evaluation", 'mean')
            )
        except FileNotFoundError:
            raise FileNotFoundError(f"Material {filename} not found in native database.")
        except KeyError as e:
            raise ValueError(f"Material JSON {filename} is missing required field: {e}")

    @classmethod
    def from_dict(cls, data: dict, name: str = "Custom") -> "Material":
        """
        Helper method to create a material from an existing dictionary of old keys.
        """
        return cls(
            name=name,
            density=data.get("density", data.get("rho")),
            specific_heat=data.get("specific_heat", data.get("C_p")),
            thermal_conductivity=data.get("thermal_conductivity", data.get("k")),
            melting_temperature=data.get("melting_temperature", data.get("T_m")),
            boiling_temperature=data.get("boiling_temperature", data.get("T_b")),
            absorptivity=data.get("absorptivity", data.get("A")),
            thermal_diffusivity=data.get("thermal_diffusivity", data.get("alpha")),
            electrical_resistivity=data.get("electrical_resistivity", data.get("rho_e")),
            **{k: data.get(k) for k in cls._OPTIONAL_KEYS[1:]},
            property_evaluation=data.get("property_evaluation", 'mean')
        )

    def plot_absorptivity_models(self, wavelengths: np.ndarray = None, save_path: str = None):
        """
        Evaluates and plots all 5 mathematical models of absorptivity over a range of wavelengths.
        """
        import matplotlib.pyplot as plt
        if wavelengths is None:
            wavelengths = np.linspace(0.5e-6, 2.0e-6, 50)
            
        models = ['hagen_rubens', 'gusarov_smurov', 'boley_hex', 'boley_gaussian', 'boley_bimodal']
        labels = ['Hagen-Rubens', 'Gusarov-Smurov', 'Boley (Hexagonal)', 'Boley (Gaussian)', 'Boley (Bimodal)']
        
        fig, ax = plt.subplots(figsize=(8, 5))
        cmap = plt.cm.inferno
        colors = [cmap(i) for i in np.linspace(0.15, 0.85, len(models))]
        if isinstance(self.electrical_resistivity, TemperatureTable):
            raise ValueError("plot_absorptivity_models needs a constant electrical_resistivity; "
                             "use Material.resolve(T) first.")
        for m, lbl, color in zip(models, labels, colors):
            self.calculate_absorptivity(wavelengths, method=m)
            ax.plot(wavelengths * 1e9, self.absorptivity * 100, label=lbl, linewidth=2, color=color)
            
        ax.set_title(f"Absorptivity Models for {self.name}", fontsize=14, fontweight='bold')
        ax.set_xlabel("Wavelength (nm)", fontsize=12)
        ax.set_ylabel("Absorptivity (%)", fontsize=12)
        ax.grid(True, linestyle='--', alpha=0.7)
        ax.legend()
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        return fig, ax
