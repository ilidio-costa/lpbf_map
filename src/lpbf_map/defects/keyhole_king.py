import numpy as np
from typing import Tuple, Optional

from .base import DefectCriterion
from ..meltpool import MeltPool


class KeyholeKingCriterion(DefectCriterion):
    """
    King et al. (2014) keyhole criterion on the normalised enthalpy (their Eqs. 2.6 and 2.7,
    using the Hann et al. 2011 calibration):

        ΔH/h_s = A·P / (h_s · sqrt(π · α · v · σ³)),     h_s = ρ · c_p · T_m

    Keyholing is predicted when ΔH/h_s > threshold. The default threshold is King's theoretical
    estimate π·T_b/T_m (Eq. 2.7). King's own 316L experiments placed the transition near
    ΔH/h_s ≈ 30 ± 4, so pass threshold=30 to use the empirical value instead.

    σ is the standard deviation of the Gaussian intensity, I ∝ exp(-r² / 2σ²). The package's
    beam_radius is a = √2·σ (I ∝ exp(-r²/a²), as in Eagar–Tsai and Rubenchik), so σ = a / √2.
    King's h_s has no substrate temperature: preheat does not enter this criterion.
    """
    def __init__(self, threshold: Optional[float] = None):
        self.threshold = threshold

    def value(self, melt_pool: MeltPool, idx: Tuple[int, ...] = ()) -> float:
        """ Normalised enthalpy ΔH/h_s at a grid point [-]. """
        get = lambda name: melt_pool.get_property(name, idx)
        sigma = get('beam_radius') / np.sqrt(2.0)
        h_s = get('density') * get('specific_heat') * get('melting_temperature')
        return (get('absorptivity') * get('laser_power')
                / (h_s * np.sqrt(np.pi * get('thermal_diffusivity') * get('scan_speed') * sigma ** 3)))

    def threshold_at(self, melt_pool: MeltPool, idx: Tuple[int, ...] = ()) -> float:
        if self.threshold is not None:
            return float(self.threshold)
        return np.pi * melt_pool.get_property('boiling_temperature', idx) / melt_pool.get_property('melting_temperature', idx)

    def check(self, melt_pool: MeltPool, idx: Tuple[int, ...]) -> bool:
        return bool(self.value(melt_pool, idx) > self.threshold_at(melt_pool, idx))
