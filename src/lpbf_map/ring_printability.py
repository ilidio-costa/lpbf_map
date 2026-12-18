"""
Printability maps for ring-shaped beams.

Sweeps laser power and scan speed for a RingMeltPool and classifies each point with the ring-adapted
indicators of RingMeltPool.defect_indicators (flank-based keyhole proxy, profile-overlap lack of fusion,
per-track Yadroitsev balling). The keyhole thresholds are not calibrated for ring beams: read the
keyhole region as "vapour-recoil risk", not as a validated boundary.
"""
from typing import Optional, Sequence

import numpy as np

from .materials import Material
from .parameters import ProcessParameters
from .ring_meltpool import RingMeltPool

# Same ids and colours as PrintabilitySpace (printability_plots.DEFECT_COLORS): 0 safe, 1 balling, 2 LoF, 3 keyhole
DEFECT_LABELS = {0: "Safe", 1: "Balling", 2: "LackOfFusion", 3: "Keyhole (proxy)"}

_INDICATOR_KEYS = ('lof_ratio', 'balling_ratio', 'flank_aspect_ratio', 'vapour_depth_ratio')
_DIM_KEYS = ('length', 'width', 'depth', 'center_depth', 'gap_width')
_SOLID_KEYS = ('G_mean', 'G_max', 'R_mean', 'cooling_rate_mean', 'cooling_rate_max', 'morphology_factor_mean',
               'equiaxed_fraction_mean', 'spacing_mean')


def _make_pool(material, ring_radius, center_power_fraction, P, v, a, h, t, T0, solid_resolution=40):
    return RingMeltPool(material, ProcessParameters(laser_power=P, scan_speed=v, beam_radius=a,
                                                    hatch_spacing=h, layer_thickness=t, ambient_temperature=T0),
                        ring_radius=ring_radius, center_power_fraction=center_power_fraction,
                        solidification_resolution=solid_resolution)


def _evaluate_point(material, ring_radius, center_power_fraction, P, v, a, h, t, T0, indicator_kwargs):
    pool = _make_pool(material, ring_radius, center_power_fraction, P, v, a, h, t, T0)
    d = pool.dimensions
    ind = pool.defect_indicators(**indicator_kwargs)
    out = {k: getattr(d, k) for k in _DIM_KEYS}
    out.update({k: float(ind.get(k, np.nan)) for k in _INDICATOR_KEYS})
    out['keyhole'] = bool(ind['keyhole'])
    out['lack_of_fusion'] = bool(ind['lack_of_fusion']) if ind['lack_of_fusion'] is not None else False
    out['balling'] = bool(ind['balling'])
    return out


def _solidification_point(material, ring_radius, center_power_fraction, P, v, a, h, t, T0, solid_resolution):
    return _make_pool(material, ring_radius, center_power_fraction, P, v, a, h, t, T0,
                      solid_resolution).solidification_summary


def _parallel(func, jobs, n_jobs):
    try:
        from joblib import Parallel, delayed
        return Parallel(n_jobs=n_jobs)(delayed(func)(*j) for j in jobs)
    except ImportError:
        return [func(*j) for j in jobs]


class RingPrintabilityMap:
    """
    Power × speed printability map for a ring beam.

        rpm = RingPrintabilityMap(mat, ring_radius=150e-6, laser_power=np.linspace(150, 600, 15),
                                  scan_speed=np.linspace(0.4, 2.0, 15), beam_radius=40e-6,
                                  hatch_spacing=120e-6, layer_thickness=40e-6)
        rpm.evaluate()                      # parallel over grid points (joblib if installed)
        rpm.plot_map(); rpm.plot_individual_defects(); rpm.plot_indicator('flank_aspect_ratio')
        rpm.plot_indicator('cooling_rate_mean')   # solidification is computed on first request, then cached
        rpm.plot_map(style='voxel')               # one cell per grid point instead of smoothed boundaries

    evaluate() computes dimensions and defect indicators. Solidification quantities (G, R, cooling rate,
    G/R, ...; the keys of RingMeltPool.solidification_summary) are computed the first time one is asked
    for, through plot_indicator or results_for, using the n_jobs of the last evaluate().

    Quantities are stored in SI units and converted for display only (dimensions shown in µm), as in
    PrintabilitySpace. plot_style ('smooth' or 'voxel') sets how regions are drawn; see
    printability_plots.STYLES.

    Defect priority on overlap follows DefectSuite: the lowest id wins (balling > lack of fusion > keyhole).
    """

    def __init__(self, material: Material, ring_radius: float, laser_power: Sequence[float],
                 scan_speed: Sequence[float], beam_radius: float, hatch_spacing: Optional[float] = None,
                 layer_thickness: Optional[float] = None, center_power_fraction: float = 0.0,
                 ambient_temperature: float = 298.0, solidification_resolution: int = 30,
                 plot_style: str = 'smooth', **indicator_kwargs):
        self.material = material
        self.ring_radius = float(ring_radius)
        self.laser_power = np.asarray(laser_power, float)
        self.scan_speed = np.asarray(scan_speed, float)
        self.beam_radius = float(beam_radius)
        self.hatch_spacing = hatch_spacing
        self.layer_thickness = layer_thickness
        self.center_power_fraction = float(center_power_fraction)
        self.ambient_temperature = float(ambient_temperature)
        self.solidification_resolution = int(solidification_resolution)
        self.plot_style = plot_style            # 'smooth' or 'voxel'; plot methods can override with style=
        self._n_jobs = -1
        self.indicator_kwargs = indicator_kwargs
        self.results: dict = {}
        self.defect_map: Optional[np.ndarray] = None
        self.defect_labels = dict(DEFECT_LABELS)
        if hatch_spacing is None or layer_thickness is None:
            del self.defect_labels[2]

    @property
    def grids(self):
        """(speed_grid, power_grid), shaped (n_power, n_speed): rows are powers, columns speeds."""
        return np.meshgrid(self.scan_speed, self.laser_power)

    def _jobs(self, tail):
        head = (self.material, self.ring_radius, self.center_power_fraction)
        common = (self.beam_radius, self.hatch_spacing, self.layer_thickness, self.ambient_temperature)
        return [(*head, P, v, *common, *tail) for P in self.laser_power for v in self.scan_speed]

    @property
    def _shape(self):
        return (self.laser_power.size, self.scan_speed.size)

    def evaluate(self, n_jobs: int = -1):
        """Evaluates dimensions and defect indicators at every grid point (parallel with joblib if installed)."""
        self._n_jobs = n_jobs
        rows = _parallel(_evaluate_point, self._jobs((self.indicator_kwargs,)), n_jobs)
        self.results = {k: np.array([r[k] for r in rows]).reshape(self._shape) for k in rows[0]}
        dm = np.zeros(self._shape, dtype=int)          # lowest id wins, as in DefectSuite
        dm[self.results['keyhole']] = 3
        if 2 in self.defect_labels:
            dm[self.results['lack_of_fusion']] = 2
        dm[self.results['balling']] = 1
        self.defect_map = dm
        return self

    def _compute_solidification(self):
        rows = _parallel(_solidification_point, self._jobs((self.solidification_resolution,)), self._n_jobs)
        for k in _SOLID_KEYS:
            self.results[k] = np.array([r[k] for r in rows], float).reshape(self._shape)

    def results_for(self, key: str) -> np.ndarray:
        """Grid of one stored quantity (rows powers, columns speeds); solidification keys computed on first use."""
        self._require(key)
        return self.results[key]

    def _require(self, key=None):
        if self.defect_map is None:
            raise RuntimeError("Call evaluate() first.")
        if key is None or key in self.results:
            return
        if key in _SOLID_KEYS:
            self._compute_solidification()
            return
        raise KeyError(f"Unknown quantity '{key}'. Available: {sorted(set(self.results) | set(_SOLID_KEYS))}.")

    def _title(self):
        t = f"{self.material.name} ring beam: R = {self.ring_radius * 1e6:.0f} µm, a = {self.beam_radius * 1e6:.0f} µm"
        if self.center_power_fraction > 0:
            t += f", centre {self.center_power_fraction:.0%}"
        return t

    def plot_map(self, save_path: Optional[str] = None, style: Optional[str] = None):
        """Combined printability map (same style as PrintabilitySpace)."""
        from .printability_plots import plot_2d_printability_map
        self._require()
        V, P = self.grids
        labels = {k: v for k, v in self.defect_labels.items() if k == 0 or (self.defect_map == k).any()}
        return plot_2d_printability_map(V, P, self.defect_map, labels,
                                        title=f"Ring Printability Map\n{self._title()}", save_path=save_path,
                                        style=style or self.plot_style)

    def plot_individual_defects(self, save_path: Optional[str] = None, style: Optional[str] = None):
        """One panel per criterion, ignoring the priority overlap."""
        from .printability_plots import plot_individual_defects_map
        self._require()
        V, P = self.grids
        maps = {1: np.where(self.results['balling'], 1, 0), 3: np.where(self.results['keyhole'], 3, 0)}
        if 2 in self.defect_labels:
            maps[2] = np.where(self.results['lack_of_fusion'], 2, 0)
        return plot_individual_defects_map(V, P, maps, self.defect_labels, save_path=save_path,
                                           style=style or self.plot_style)

    def plot_indicator(self, key: str, threshold: Optional[float] = None, save_path: Optional[str] = None,
                       style: Optional[str] = None):
        """
        Contour map of one stored quantity: an indicator (lof_ratio, balling_ratio, flank_aspect_ratio,
        vapour_depth_ratio), a dimension (length, width, depth, center_depth, gap_width; shown in µm) or a
        solidification quantity (G_mean, G_max, R_mean, cooling_rate_mean, cooling_rate_max,
        morphology_factor_mean, ...), computed on first request.
        """
        from .printability_plots import plot_value_map
        self._require(key)
        V, P = self.grids
        vals = self.results_for(key)
        unit = ''
        if key in _DIM_KEYS:
            vals, unit = vals * 1e6, 'µm'
            threshold = None if threshold is None else threshold * 1e6
        units = {'G_mean': 'K/m', 'G_max': 'K/m', 'R_mean': 'm/s', 'cooling_rate_mean': 'K/s',
                 'cooling_rate_max': 'K/s', 'morphology_factor_mean': 'K·s/m²', 'spacing_mean': 'm'}
        unit = units.get(key, unit)
        return plot_value_map(V, P, vals, threshold=threshold, title=f"{key}\n{self._title()}",
                              x_label="Scanning Velocity (m/s)", y_label="Laser Power (W)", unit=unit,
                              save_path=save_path, style=style or self.plot_style)
