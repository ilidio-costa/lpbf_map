import numpy as np
from typing import Tuple

from .base import DefectCriterion
from ..meltpool import MeltPool


class BallingYadroitsevCriterion(DefectCriterion):
    """
    Yadroitsev et al. (2010) stability criterion for a melt track (partially wetting cylinder
    segment), as used by Zhu et al. 2021 and Sheikh et al. 2024:

        π · W / L > sqrt(2/3)   →  stable track;     π · W / L ≤ sqrt(2/3)  →  balling

    with melt-pool width W and length L. `threshold` defaults to sqrt(2/3).
    (Earlier versions flagged W / t < 1; that is not Yadroitsev's criterion.)
    """
    def __init__(self, threshold: float = float(np.sqrt(2.0 / 3.0))):
        self.threshold = threshold

    def value(self, melt_pool: MeltPool, idx: Tuple[int, ...] = ()) -> float:
        width = float(melt_pool.width[idx] if melt_pool.is_vectorized else melt_pool.width)
        length = float(melt_pool.length[idx] if melt_pool.is_vectorized else melt_pool.length)
        if length <= 0:
            return float('inf')         # no melt track: nothing to break up
        return np.pi * width / length

    def check(self, melt_pool: MeltPool, idx: Tuple[int, ...]) -> bool:
        return bool(self.value(melt_pool, idx) <= self.threshold)
