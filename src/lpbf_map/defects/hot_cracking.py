"""
Solidification (hot) cracking criteria as DefectCriterion plugins.

Every criterion exposes a continuous `value(melt_pool, idx)` (NaN when its data is missing) and
`check()` returns `value > threshold`. Kou, Clyne–Davies and the freezing ranges are ranking
indices with no universal cutoff, so their thresholds are required arguments. Material-only values
are cached per material grid point, so a process grid costs one evaluation per alloy.

Data needs (Material keys):
  FreezingRangeCriterion          liquidus/solidus temperatures, or a solidification path
  TerminalFreezingRangeCriterion  solidification path
  KouIndexCriterion               solidification path
  ClyneDaviesCriterion            solidification path
  RDGCriterion                    path + liquid_viscosity, solidification_shrinkage, thermal_expansion,
                                  cavitation_pressure, and dendrite_arm_spacing or spacing-law constants;
                                  G, R and cooling rate come from MeltPool.solidification
A solidification path is a tabulated Scheil export (scheil_temperature + scheil_solid_fraction) or the
analytic Scheil inputs (solvent_melting_temperature, liquidus_temperature, partition_coefficient,
optional eutectic_temperature).
"""
import warnings
from abc import abstractmethod
from typing import Optional, Tuple

import numpy as np

from .base import DefectCriterion
from ..solidification_path import SolidificationPath
from ..solidification import characteristic_spacing

_MATERIAL_KEYS = ('liquidus_temperature', 'solidus_temperature', 'solvent_melting_temperature',
                  'partition_coefficient', 'eutectic_temperature', 'liquid_viscosity',
                  'solidification_shrinkage', 'thermal_expansion', 'cavitation_pressure',
                  'dendrite_arm_spacing', 'spacing_coefficient', 'spacing_exponent')


def _material_key(melt_pool, idx) -> tuple:
    """ Hashable identity of the material state at a grid point (process variables excluded). """
    mat = melt_pool.material
    vals = []
    for name in _MATERIAL_KEYS:
        v = getattr(mat, name, None)
        if v is None:
            vals.append(None)
        else:
            a = np.asarray(v, dtype=float)
            vals.append(float(a) if a.ndim == 0 or not melt_pool.is_vectorized
                        else float(np.broadcast_to(a, melt_pool.shape)[idx]))
    return tuple(vals)


def _table_key(material):
    """ Content hash of a tabulated Scheil path (None when absent), so the cache never goes stale. """
    T, fs = material.scheil_temperature, material.scheil_solid_fraction
    if T is None or fs is None:
        return None
    return hash((np.asarray(T, float).tobytes(), np.asarray(fs, float).tobytes()))


class HotCrackingCriterion(DefectCriterion):
    """ Base class: continuous susceptibility value plus threshold check. """
    requires_process = False

    def __init__(self, threshold: float):
        self.threshold = float(threshold)
        self._cache = {}
        self._warned = False

    @abstractmethod
    def _compute(self, melt_pool, idx) -> float:
        """ Susceptibility value at a grid point; NaN when data is missing. """

    def value(self, melt_pool, idx: Tuple[int, ...] = ()) -> float:
        key = None if self.requires_process else (_table_key(melt_pool.material), _material_key(melt_pool, idx))
        if key is not None and key in self._cache:
            return self._cache[key]
        val = float(self._compute(melt_pool, idx))
        if np.isnan(val) and not self._warned:
            warnings.warn(f"{type(self).__name__}: required material data missing; points are not flagged.")
            self._warned = True
        if key is not None:
            self._cache[key] = val
        return val

    def check(self, melt_pool, idx: Tuple[int, ...]) -> bool:
        val = self.value(melt_pool, idx)
        return bool(val > self.threshold) if np.isfinite(val) else False

    # helpers
    @staticmethod
    def _path(melt_pool, idx) -> Optional[SolidificationPath]:
        return SolidificationPath.from_material(melt_pool.material, idx if melt_pool.is_vectorized else None,
                                                melt_pool.shape)


class FreezingRangeCriterion(HotCrackingCriterion):
    """ Freezing range T_L - T_S [K]. Uses liquidus/solidus keys first, else the path. """

    def _compute(self, melt_pool, idx):
        TL = melt_pool.get_property('liquidus_temperature', idx)
        TS = melt_pool.get_property('solidus_temperature', idx)
        if TL is not None and TS is not None:
            return TL - TS
        path = self._path(melt_pool, idx)
        return path.freezing_range if path is not None else np.nan


class TerminalFreezingRangeCriterion(HotCrackingCriterion):
    """ Temperature interval of the terminal (vulnerable) stage, default f_s = 0.90 → 0.99 [K]. """

    def __init__(self, threshold: float, fs_start: float = 0.90, fs_end: float = 0.99):
        super().__init__(threshold)
        self.fs_start, self.fs_end = fs_start, fs_end

    def _compute(self, melt_pool, idx):
        path = self._path(melt_pool, idx)
        return path.temperature_interval(self.fs_start, self.fs_end) if path is not None else np.nan


class KouIndexCriterion(HotCrackingCriterion):
    """ Kou (2015) index |dT/d(f_s^1/2)| [K] near f_s^1/2 = 1 ('max') or averaged over a window ('mean'). """

    def __init__(self, threshold: float, lower: float = 0.87, upper: float = 0.99, mode: str = 'max'):
        super().__init__(threshold)
        self.lower, self.upper, self.mode = lower, upper, mode

    def _compute(self, melt_pool, idx):
        path = self._path(melt_pool, idx)
        return path.kou_index(self.lower, self.upper, self.mode) if path is not None else np.nan


class ClyneDaviesCriterion(HotCrackingCriterion):
    """ Clyne–Davies (1981) cracking susceptibility coefficient t_V/t_R at constant cooling rate [-]. """

    def _compute(self, melt_pool, idx):
        path = self._path(melt_pool, idx)
        return path.clyne_davies_csc() if path is not None else np.nan


class RDGCriterion(HotCrackingCriterion):
    """
    Rappaz–Drezet–Gremaud (1999). value = (dp_strain + dp_shrinkage) / dp_c, the interdendritic
    pressure drop relative to the cavitation depression; cracking when value > threshold (default 1).
    The strain rate is alpha_th · cooling rate; G, R and the cooling rate are the centreline means
    from MeltPool.solidification. `max_strain_rate()` gives the classic RDG eps_max.

    EXPERIMENTAL: the integrals follow the widely cited form of the RDG equations and still need to
    be checked against the original paper; results depend strongly on `fs_coalescence` and λ2.
    """
    requires_process = True

    def __init__(self, threshold: float = 1.0, fs_coalescence: float = 0.98):
        super().__init__(threshold)
        self.fs_coalescence = fs_coalescence

    def _compute(self, melt_pool, idx):
        path = self._path(melt_pool, idx)
        get = lambda n: melt_pool.get_property(n, idx)
        mu, beta, a_th, dpc = get('liquid_viscosity'), get('solidification_shrinkage'), \
            get('thermal_expansion'), get('cavitation_pressure')
        if path is None or None in (mu, beta, a_th, dpc):
            return np.nan
        summary = melt_pool.solidification.summary
        key = idx if melt_pool.is_vectorized else ()
        G, R, Tdot = (float(summary[k][key]) for k in ('G_mean', 'R_mean', 'cooling_rate_mean'))
        if not np.isfinite(G):
            return np.nan
        lam = get('dendrite_arm_spacing')
        if lam is None:
            a_s, n_s = get('spacing_coefficient'), get('spacing_exponent')
            if a_s is None or n_s is None:
                return np.nan
            lam = float(characteristic_spacing(Tdot, a_s, n_s))
        dp_eps, dp_sh = path.rdg_pressure_drop(G, R, mu, beta, lam, a_th * Tdot, self.fs_coalescence)
        return (dp_eps + dp_sh) / dpc
