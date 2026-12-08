from typing import Tuple

from .base import DefectCriterion


class LackOfFusionCriterion(DefectCriterion):
    """
    Geometric inter-track overlap criterion for lack of fusion (Seede et al. 2020; used by
    Zhu et al. 2021 and Sheikh et al. 2024):

        (h / W)² + t / (t + D) ≥ 1   →  lack of fusion

    with hatch spacing h, layer thickness t, melt-pool width W and depth D. Equivalently the
    maximum hatch spacing is h_max = W · sqrt(1 - t / (t + D)).
    Returns False (not flagged) when hatch spacing or layer thickness is not set.
    """
    def value(self, melt_pool, idx: Tuple[int, ...] = ()) -> float:
        depth = float(melt_pool.depth[idx] if melt_pool.is_vectorized else melt_pool.depth)
        width = float(melt_pool.width[idx] if melt_pool.is_vectorized else melt_pool.width)
        t = melt_pool.get_property('layer_thickness', idx)
        h = melt_pool.get_property('hatch_spacing', idx)
        if t is None or h is None:
            return float('nan')
        if depth <= 1e-12 or width <= 1e-12:
            return float('inf')
        return (h / width) ** 2 + t / (t + depth)

    def check(self, melt_pool, idx: tuple) -> bool:
        val = self.value(melt_pool, idx)
        return bool(val >= 1.0) if val == val else False
