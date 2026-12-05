"""
Solidification path T(f_s) and the path-based hot-cracking indices built on it.

Sources of the path, in order of preference:
  1. a tabulated CALPHAD Scheil export (`scheil_temperature`, `scheil_solid_fraction` on the Material);
  2. the analytic Scheil equation for a dilute binary with a linear liquidus,
         T(f_s) = T_f - (T_f - T_L)·(1 - f_s)^(k - 1),     truncated at the eutectic temperature T_E;
  3. only `liquidus_temperature` / `solidus_temperature` (freezing range only; no path).

Indices (all evaluated on the path):
  * freezing range           T_L - T_S
  * terminal freezing range  T(f_s = 0.90) - T(f_s = 0.99)
  * Kou index (Kou 2015)     max |dT / d(f_s^1/2)| for f_s^1/2 in [a, 0.99]  (or its window mean)
  * Clyne–Davies CSC (1981)  t_V / t_R = (t_0.99 - t_0.90) / (t_0.90 - t_0.40), at constant cooling rate
                             the ratio of the matching temperature intervals
  * RDG (Rappaz, Drezet & Gremaud 1999) maximum feedable strain rate, see `rdg_max_strain_rate`.
"""
from dataclasses import dataclass
from typing import Optional

import numpy as np

_N_POINTS = 2000


@dataclass
class SolidificationPath:
    """ Monotonic solidification path: temperature [K] decreasing as solid fraction [-] increases. """
    temperature: np.ndarray
    solid_fraction: np.ndarray
    terminated: bool = True     # False when the path stops before solidification ends (no eutectic / solidus)

    def __post_init__(self):
        T = np.asarray(self.temperature, dtype=float).ravel()
        fs = np.asarray(self.solid_fraction, dtype=float).ravel()
        if T.size != fs.size or T.size < 3:
            raise ValueError("temperature and solid_fraction must be 1D arrays of equal length (>= 3).")
        order = np.argsort(fs, kind='stable')
        T, fs = T[order], fs[order]
        if np.any(np.diff(T) > 1e-9):
            raise ValueError("Temperature must not increase with solid fraction.")
        if fs[0] < 0 or fs[-1] > 1:
            raise ValueError("Solid fraction must lie in [0, 1].")
        self.temperature, self.solid_fraction = T, fs

    # ------------------------------------------------------------ constructors
    @classmethod
    def analytic_scheil(cls, solvent_melting_temperature: float, liquidus_temperature: float,
                        partition_coefficient: float, eutectic_temperature: Optional[float] = None,
                        n_points: int = _N_POINTS, solidus_temperature: Optional[float] = None
                        ) -> "SolidificationPath":
        """
        Scheil path of a dilute binary (linear liquidus, constant k, no solid diffusion).
        The path ends at the eutectic temperature, else at `solidus_temperature` if given (the remaining
        liquid then freezes there). With neither, Scheil never finishes (T → -∞ as f_s → 1): the path is
        kept to f_s = 0.9999 for the slope-based indices, but solidus and freezing range are NaN.
        """
        Tf, TL, k = float(solvent_melting_temperature), float(liquidus_temperature), float(partition_coefficient)
        if not 0 < k < 1:
            raise ValueError("Analytic Scheil needs 0 < partition_coefficient < 1.")
        if TL > Tf:
            raise ValueError("liquidus_temperature must not exceed solvent_melting_temperature.")
        s = np.linspace(0.0, np.sqrt(0.9999), n_points)      # uniform in sqrt(f_s)
        fs = s ** 2
        T = Tf - (Tf - TL) * (1.0 - fs) ** (k - 1.0)
        floor = eutectic_temperature if eutectic_temperature is not None else solidus_temperature
        if floor is None:
            return cls(T, fs, terminated=False)
        if floor is not None:
            TE = float(floor)
            if TE < TL:
                hit = T <= TE
                if hit.any():
                    i = int(np.argmax(hit))
                    fs_e = 1.0 - ((Tf - TE) / (Tf - TL)) ** (1.0 / (k - 1.0))   # f_s where T reaches T_E
                    fs = np.r_[fs[:i], fs_e, 1.0]
                    T = np.r_[T[:i], TE, TE]
            else:
                T, fs = np.array([TL, TL]), np.array([0.0, 1.0])
        return cls(T, fs)

    @classmethod
    def from_material(cls, material, idx: Optional[tuple] = None, shape: Optional[tuple] = None
                      ) -> Optional["SolidificationPath"]:
        """ Best available path for a Material (at grid index `idx` for material sweeps), or None. """
        if material.scheil_temperature is not None and material.scheil_solid_fraction is not None:
            return cls(material.scheil_temperature, material.scheil_solid_fraction)

        def pick(name):
            val = getattr(material, name, None)
            if val is None:
                return None
            arr = np.asarray(val, dtype=float)
            if arr.ndim == 0 or idx is None:
                return float(arr) if arr.ndim == 0 else None
            return float(np.broadcast_to(arr, shape)[idx])

        Tf, TL, k = pick('solvent_melting_temperature'), pick('liquidus_temperature'), pick('partition_coefficient')
        if None in (Tf, TL, k):
            return None
        return cls.analytic_scheil(Tf, TL, k, pick('eutectic_temperature'),
                                   solidus_temperature=pick('solidus_temperature'))

    # ----------------------------------------------------------------- queries
    @property
    def liquidus(self) -> float:
        return float(self.temperature[0])

    @property
    def solidus(self) -> float:
        return float(self.temperature[-1]) if self.terminated else np.nan

    @property
    def freezing_range(self) -> float:
        return self.liquidus - self.solidus

    def temperature_at(self, solid_fraction):
        """ T at given f_s (linear interpolation; flat at a eutectic plateau). """
        return np.interp(solid_fraction, self.solid_fraction, self.temperature)

    def temperature_interval(self, fs_start: float, fs_end: float) -> float:
        return float(self.temperature_at(fs_start) - self.temperature_at(fs_end))

    # ------------------------------------------------------------------ indices
    def kou_index(self, lower: float = 0.87, upper: float = 0.99, mode: str = 'max') -> float:
        """
        Kou crack-susceptibility index |dT/d(f_s^1/2)| [K] over f_s^1/2 in [lower, upper].
        mode='max' (Kou 2015: steepest slope near f_s^1/2 = 1, capped at 0.99) or 'mean' (window average).
        Eutectic plateaus (dT = 0) contribute zero slope, as in Kou's treatment.
        """
        s = np.linspace(lower, upper, 400)
        T = self.temperature_at(s ** 2)
        slope = np.abs(np.gradient(T, s))
        if mode == 'max':
            return float(slope.max())
        if mode == 'mean':
            return float(abs(T[-1] - T[0]) / (upper - lower))
        raise ValueError("mode must be 'max' or 'mean'.")

    def clyne_davies_csc(self, vulnerable=(0.90, 0.99), relaxation=(0.40, 0.90)) -> float:
        """ CSC = t_V / t_R at constant cooling rate, i.e. ΔT over the vulnerable over ΔT over the relaxation stage. """
        tv = self.temperature_interval(*vulnerable)
        tr = self.temperature_interval(*relaxation)
        return float(tv / tr) if tr > 0 else np.inf

    def rdg_max_strain_rate(self, temperature_gradient: float, isotherm_velocity: float,
                            liquid_viscosity: float, shrinkage: float, dendrite_arm_spacing: float,
                            cavitation_depression: float, fs_coalescence: float = 0.98) -> float:
        """
        RDG maximum strain rate [1/s] the mush can feed before the liquid pressure falls by the
        cavitation depression dp_c. With a uniform strain rate eps across the mush
        (Rappaz, Drezet & Gremaud, Metall. Mater. Trans. A 30, 1999):

            dp_eps = 180 (1+β) μ eps / (λ2² G²) ∫ f_s² F(T) / (1-f_s)³ dT,   F(T) = ∫_{T_s}^{T} f_s dT'
            dp_sh  = 180 β μ v_T / (λ2² G)       ∫ f_s² / (1-f_s)² dT
            eps_max = (dp_c - dp_sh) / [dp_eps / eps]

        Integrals run from the coalescence temperature (f_s = fs_coalescence) to the liquidus.
        Returns 0 when shrinkage alone exceeds dp_c (cracks without any strain).
        """
        dp_sh, per_strain = self._rdg_terms(temperature_gradient, isotherm_velocity, liquid_viscosity,
                                            shrinkage, dendrite_arm_spacing, fs_coalescence)
        return float(max(cavitation_depression - dp_sh, 0.0) / per_strain) if per_strain > 0 else np.inf

    def rdg_pressure_drop(self, temperature_gradient, isotherm_velocity, liquid_viscosity, shrinkage,
                          dendrite_arm_spacing, strain_rate, fs_coalescence: float = 0.98):
        """ RDG pressure drops (dp_strain, dp_shrinkage) [Pa] across the mush for a uniform strain rate. """
        dp_sh, per_strain = self._rdg_terms(temperature_gradient, isotherm_velocity, liquid_viscosity,
                                            shrinkage, dendrite_arm_spacing, fs_coalescence)
        return float(per_strain * strain_rate), float(dp_sh)

    def _rdg_terms(self, temperature_gradient, isotherm_velocity, liquid_viscosity, shrinkage,
                   dendrite_arm_spacing, fs_coalescence):
        G, vT, mu, beta, lam = (float(temperature_gradient), float(isotherm_velocity), float(liquid_viscosity),
                                float(shrinkage), float(dendrite_arm_spacing))
        m = self.solid_fraction <= fs_coalescence
        fs = np.r_[self.solid_fraction[m], fs_coalescence]
        T = np.r_[self.temperature[m], self.temperature_at(fs_coalescence)]
        # integrate from T_s (coalescence) upward: reverse to increasing T
        fs, T = fs[::-1], T[::-1]
        F = np.r_[0.0, np.cumsum(0.5 * (fs[1:] + fs[:-1]) * np.diff(T))]
        trap = getattr(np, 'trapezoid', None) or np.trapz        # NumPy < 2.0 compatibility
        a = trap(fs ** 2 * F / (1 - fs) ** 3, T)
        h = trap(fs ** 2 / (1 - fs) ** 2, T)
        dp_sh = 180 * beta * mu * vT / (lam ** 2 * G) * h
        per_strain = 180 * (1 + beta) * mu / (lam ** 2 * G ** 2) * a
        return dp_sh, per_strain
