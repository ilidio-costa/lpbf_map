"""
Defect / quality criteria specific to powder-fed laser DED. They read the track outputs of `DEDMeltPool`.

The thresholds are process conventions, not material constants: change them to the window your application
accepts (cladding usually aims for low dilution, AM builds need enough remelting to bond layers).

    InsufficientDilutionCriterion  dilution < min_dilution            → weak metallurgical bond / lack of fusion
    ExcessiveDilutionCriterion     dilution > max_dilution            → composition pick-up from the substrate
    WettingAngleCriterion          wetting angle > max_angle (90°)    → overhanging bead: inter-track voids when
                                                                        overlapping (geometric argument; tune it)
    LowCatchmentCriterion          catchment < min_catchment          → powder waste / unstable layer growth
    LayerHeightMismatchCriterion   |h − Δz| / Δz > tolerance          → standoff drift over many layers
                                   (needs layer_thickness = machine z-increment)
For overlap lack of fusion between tracks/layers use the L-PBF `LackOfFusionCriterion`: DEDMeltPool supplies
the track height as the layer thickness when no z-increment is set.
"""
from typing import Tuple

import numpy as np

from .base import DefectCriterion


def _at(melt_pool, name: str, idx: Tuple[int, ...]) -> float:
    val = np.asarray(melt_pool.track[name])
    return float(val if val.ndim == 0 else val[idx])


class InsufficientDilutionCriterion(DefectCriterion):
    def __init__(self, min_dilution: float = 0.10):
        self.min_dilution = min_dilution

    def value(self, melt_pool, idx: Tuple[int, ...] = ()) -> float:
        return _at(melt_pool, 'dilution', idx)

    def check(self, melt_pool, idx: tuple) -> bool:
        d = self.value(melt_pool, idx)
        return bool(d != d or d < self.min_dilution)   # no pool (NaN) counts as no bond


class ExcessiveDilutionCriterion(DefectCriterion):
    def __init__(self, max_dilution: float = 0.50):
        self.max_dilution = max_dilution

    def value(self, melt_pool, idx: Tuple[int, ...] = ()) -> float:
        return _at(melt_pool, 'dilution', idx)

    def check(self, melt_pool, idx: tuple) -> bool:
        d = self.value(melt_pool, idx)
        return bool(d == d and d > self.max_dilution)


class WettingAngleCriterion(DefectCriterion):
    def __init__(self, max_angle: float = 90.0):
        self.max_angle = max_angle   # degrees

    def value(self, melt_pool, idx: Tuple[int, ...] = ()) -> float:
        return _at(melt_pool, 'wetting_angle', idx)

    def check(self, melt_pool, idx: tuple) -> bool:
        a = self.value(melt_pool, idx)
        return bool(a == a and a > self.max_angle)


class LowCatchmentCriterion(DefectCriterion):
    def __init__(self, min_catchment: float = 0.5):
        self.min_catchment = min_catchment

    def value(self, melt_pool, idx: Tuple[int, ...] = ()) -> float:
        return _at(melt_pool, 'catchment_efficiency', idx)

    def check(self, melt_pool, idx: tuple) -> bool:
        return bool(self.value(melt_pool, idx) < self.min_catchment)


class LayerHeightMismatchCriterion(DefectCriterion):
    def __init__(self, tolerance: float = 0.25):
        self.tolerance = tolerance

    def value(self, melt_pool, idx: Tuple[int, ...] = ()) -> float:
        dz = melt_pool.parameters.layer_thickness
        if dz is None:
            return float('nan')
        dz = float(np.broadcast_to(dz, melt_pool.shape)[idx]) if melt_pool.is_vectorized else float(dz)
        return (_at(melt_pool, 'track_height', idx) - dz) / dz

    def check(self, melt_pool, idx: tuple) -> bool:
        r = self.value(melt_pool, idx)
        return bool(r == r and abs(r) > self.tolerance)
