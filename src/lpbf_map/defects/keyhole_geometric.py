from .base import DefectCriterion
from typing import Tuple
from ..meltpool import MeltPool

class KeyholeGeometricCriterion(DefectCriterion):
    """
    Depth-to-beam-radius criterion for keyhole porosity.
    Returns True if the melt pool is deeper than `threshold` beam radii (D > threshold · a).
    For the width-to-depth ratio criterion (W/D < threshold, "key06" in the article) use
    KeyholeCriterion.
    """
    def __init__(self, threshold: float = 2.0):
        self.threshold = threshold
        
    def check(self, melt_pool: MeltPool, idx: Tuple[int, ...]) -> bool:
        depth = float(melt_pool.depth[idx] if melt_pool.is_vectorized else melt_pool.depth)
        beam_radius = melt_pool.get_property('beam_radius', idx)
        return depth > beam_radius * self.threshold
