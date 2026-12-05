"""
Solidification conditions and microstructure estimation.

Takes the steady-state Eagar-Tsai temperature field of a travelling Gaussian
source and evaluates the solidification conditions on the trailing edge of
the melt pool (the T = melting_temperature isotherm behind the peak):

    temperature_gradient  G   = |grad T|                       [K/m]
    solidification_rate   R   = scan_speed * (dT/dx) / |grad T|  [m/s]
    cooling_rate          G*R = scan_speed * dT/dx            [K/s]
    morphology_factor     G/R                                [K·s/m²]
    growth_direction          = grad T / |grad T|  (grains grow up the gradient)

Optional material constants enable:
    * Columnar-to-equiaxed transition (CET) following Hunt (1984) as modified by
      Gäumann et al. (2001):  equiaxed volume fraction
          phi = 1 - exp( -4*pi*N0 / (3*(n+1)^3) * (a*R / G^n)^(3/n) )
      Hunt's limits: phi < 0.0066 → fully columnar, phi > 0.49 → fully equiaxed.
    * Characteristic cell / dendrite arm spacing from cooling rate:
          spacing = a_s * (G*R)^(-n_s)

Sign convention (consistent with meltpool.py): the source travels in +x, the
tail of the pool lies at x < 0, and z ≤ 0 points into the part.

Model limits: the Eagar-Tsai field is conduction-mode, constant-property, with
no latent heat or fluid flow. Values are best read as trends across a
processing map, not as absolute predictions, and the Eagar-Tsai pool depth can
be shallower than MeltPool.depth (which uses the Gladush-Smurov/Eagar-Tsai
hybrid) in the keyhole regime.
"""

from dataclasses import dataclass, field
from typing import Optional, Tuple, Dict

import numpy as np

from .meltpool import MeltPool, _calculate_eagar_tsai_meltpool_dimensions

# Hunt (1984) morphology limits on the equiaxed volume fraction
FULLY_COLUMNAR_FRACTION = 0.0066
FULLY_EQUIAXED_FRACTION = 0.49

_QUAD_NODES = 250
_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(_QUAD_NODES)
_BATCH = 4000


## =================== Vectorised Eagar-Tsai field ==================== ##

def _eagar_tsai_field(x, y, z, laser_power, scan_speed, beam_radius, material_dict,
                      ambient_temperature=0.0, with_gradient=False):
    """
    Vectorised Eagar-Tsai temperature (and analytic gradient) at arrays of points.

    Uses the same s = u² substitution, integration window and node count as
    `_calculate_eagar_tsai_temperature_at_point`, so values agree with the
    scalar solver; gradients are obtained by differentiating under the integral.

    Returns T, or (T, dT/dx, dT/dy, dT/dz), each with the broadcast shape of x, y, z.
    """
    x, y, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float), np.asarray(z, float))
    out_shape = x.shape
    x, y, z = x.ravel(), y.ravel(), z.ravel()

    # Local shorthand for formula alignment (see naming_conventions.md §5):
    #   alpha -> thermal_diffusivity [m²/s]
    #   v     -> scan_speed [m/s]
    #   r     -> beam_radius [m]
    alpha = material_dict['thermal_diffusivity']
    v, r = scan_speed, beam_radius
    pre_factor = (material_dict['absorptivity'] * laser_power / (np.pi * material_dict['thermal_conductivity'])) \
        * np.sqrt(alpha / np.pi)

    T = np.empty(x.size)
    if with_gradient:
        dTx, dTy, dTz = np.empty(x.size), np.empty(x.size), np.empty(x.size)

    for start in range(0, x.size, _BATCH):
        sl = slice(start, start + _BATCH)
        xb, yb, zb = x[sl, None], y[sl, None], z[sl, None]

        t_peak = np.maximum(0.0, -xb / v) + r / v
        spread = np.maximum(np.sqrt(4.0 * alpha * t_peak) / v, r / v)
        u_lo = np.sqrt(np.maximum(0.0, t_peak - 8.0 * spread))
        u_hi = np.sqrt(t_peak + 8.0 * spread)
        half = 0.5 * (u_hi - u_lo)
        u = half * _GL_NODES[None, :] + 0.5 * (u_hi + u_lo)
        s = u * u

        denom = 4.0 * alpha * s + r * r
        with np.errstate(divide='ignore', invalid='ignore'):
            term_z = np.where(zb != 0, zb * zb / (4.0 * alpha * s), 0.0)
        f = 2.0 * np.exp(-term_z - (yb * yb + (xb + v * s) ** 2) / denom) / denom
        wf = f * _GL_WEIGHTS[None, :]
        scale = pre_factor * half[:, 0]

        T[sl] = scale * wf.sum(axis=1) + ambient_temperature
        if with_gradient:
            dTx[sl] = scale * (wf * (-2.0 * (xb + v * s) / denom)).sum(axis=1)
            dTy[sl] = scale * (wf * (-2.0 * yb / denom)).sum(axis=1)
            dTz[sl] = scale * (wf * (-zb / (2.0 * alpha * s))).sum(axis=1)

    if with_gradient:
        return (T.reshape(out_shape), dTx.reshape(out_shape),
                dTy.reshape(out_shape), dTz.reshape(out_shape))
    return T.reshape(out_shape)


def _trailing_front(y, z, x_grid, laser_power, scan_speed, beam_radius, material_dict,
                    ambient_temperature, n_bisect=40):
    """
    For each (y, z) point, finds the x position of the trailing T = T_m isotherm
    (where that point re-solidifies) and evaluates T and grad T there.

    Returns (melted_mask, peak_temperature, x_front, dTx, dTy, dTz), each with the shape of y.
    """
    melting_temperature = material_dict['melting_temperature']
    y = np.asarray(y, float)
    z = np.asarray(z, float)
    shape = y.shape
    yf, zf = y.ravel(), z.ravel()

    T_scan = _eagar_tsai_field(x_grid[None, :], yf[:, None], zf[:, None], laser_power, scan_speed,
                               beam_radius, material_dict, ambient_temperature)
    i_peak = np.argmax(T_scan, axis=1)
    T_peak = T_scan[np.arange(yf.size), i_peak]
    melted = T_peak >= melting_temperature

    # Bracket: last node behind the peak that is still solid, and the node after it.
    idx = np.arange(x_grid.size)[None, :]
    below = (T_scan < melting_temperature) & (idx < i_peak[:, None])
    j = np.where(below.any(axis=1), x_grid.size - 1 - np.argmax(below[:, ::-1], axis=1), 0)
    j = np.minimum(j, x_grid.size - 2)
    lo = x_grid[j].copy()
    hi = x_grid[j + 1].copy()

    m = melted
    for _ in range(n_bisect):
        mid = 0.5 * (lo[m] + hi[m])
        T_mid = _eagar_tsai_field(mid, yf[m], zf[m], laser_power, scan_speed, beam_radius,
                                  material_dict, ambient_temperature)
        hot = T_mid >= melting_temperature
        hi_m, lo_m = hi[m], lo[m]
        hi_m[hot] = mid[hot]
        lo_m[~hot] = mid[~hot]
        hi[m], lo[m] = hi_m, lo_m

    x_front = np.full(yf.size, np.nan)
    x_front[m] = 0.5 * (lo[m] + hi[m])
    dTx = np.full(yf.size, np.nan)
    dTy = np.full(yf.size, np.nan)
    dTz = np.full(yf.size, np.nan)
    if m.any():
        _, gx, gy, gz = _eagar_tsai_field(x_front[m], yf[m], zf[m], laser_power, scan_speed, beam_radius,
                                          material_dict, ambient_temperature, with_gradient=True)
        dTx[m], dTy[m], dTz[m] = gx, gy, gz

    return (melted.reshape(shape), T_peak.reshape(shape), x_front.reshape(shape), dTx.reshape(shape),
            dTy.reshape(shape), dTz.reshape(shape))


## =========================== Microstructure laws ===================== ##

def equiaxed_fraction(temperature_gradient, solidification_rate, cet_coefficient, cet_exponent,
                      nucleation_density):
    """
    Gäumann et al. (2001) modification of Hunt's CET model.

    Args:
        temperature_gradient: G [K/m]
        solidification_rate:  R [m/s]
        cet_coefficient:      a [K^n·s/m] (constitutional undercooling ΔT^n = a·R)
        cet_exponent:         n [-]
        nucleation_density:   N0 [1/m³]
    Returns:
        Equiaxed volume fraction phi in [0, 1].
    """
    G = np.asarray(temperature_gradient, float)
    R = np.asarray(solidification_rate, float)
    n = cet_exponent
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        ratio = (cet_coefficient * R / G ** n) ** (3.0 / n)
        phi = 1.0 - np.exp(-4.0 * np.pi * nucleation_density / (3.0 * (n + 1.0) ** 3) * ratio)
    return np.where(np.isfinite(phi), phi, np.nan)


def cet_boundary_gradient(solidification_rate, equiaxed_fraction_level, cet_coefficient, cet_exponent,
                          nucleation_density):
    """ Inverts the Gäumann/Hunt relation: G at which phi equals the given level for each R. """
    R = np.asarray(solidification_rate, float)
    n = cet_exponent
    c = -4.0 * np.pi * nucleation_density / (3.0 * (n + 1.0) ** 3 * np.log(1.0 - equiaxed_fraction_level))
    return (cet_coefficient * R) ** (1.0 / n) * c ** (1.0 / 3.0)


def characteristic_spacing(cooling_rate, coefficient, exponent):
    """ Cell / dendrite arm spacing λ = coefficient · (cooling_rate)^(-exponent). """
    with np.errstate(divide='ignore', invalid='ignore'):
        return coefficient * np.asarray(cooling_rate, float) ** (-exponent)


## ============================ Result containers ====================== ##

@dataclass
class SolidificationField:
    """
    Solidification conditions over a 2D section of the solidified track.

    For view='transverse' the section is the y–z plane (grid axes: z rows, y columns).
    For view='longitudinal' the data is 1D along depth on the centreline (y = 0).
    Arrays are NaN outside the melted region.
    """
    view: str
    y: np.ndarray
    z: np.ndarray
    melted: np.ndarray
    x_front: np.ndarray
    temperature_gradient: np.ndarray
    solidification_rate: np.ndarray
    cooling_rate: np.ndarray
    growth_direction: np.ndarray           # (..., 3) unit vector (x, y, z)
    equiaxed_fraction: Optional[np.ndarray] = None
    characteristic_spacing: Optional[np.ndarray] = None
    peak_temperature: Optional[np.ndarray] = None
    melting_temperature: float = 0.0
    meltpool_width: float = 0.0
    meltpool_depth: float = 0.0

    @property
    def morphology_factor(self) -> np.ndarray:
        """ G/R [K·s/m²]: high → planar/cellular, low → dendritic. """
        with np.errstate(divide='ignore', invalid='ignore'):
            return self.temperature_gradient / self.solidification_rate

    @property
    def morphology(self) -> Optional[np.ndarray]:
        """ 0 = columnar, 1 = mixed, 2 = equiaxed (Hunt limits); None without CET constants. """
        if self.equiaxed_fraction is None:
            return None
        phi = self.equiaxed_fraction
        out = np.full(phi.shape, np.nan)
        out[phi < FULLY_COLUMNAR_FRACTION] = 0
        out[(phi >= FULLY_COLUMNAR_FRACTION) & (phi <= FULLY_EQUIAXED_FRACTION)] = 1
        out[phi > FULLY_EQUIAXED_FRACTION] = 2
        return out


## ============================== Main object ========================== ##

@dataclass
class Solidification:
    """
    Solidification & microstructure estimator built on top of a MeltPool.

    Example:
        pool = MeltPool(material, params)
        sol = Solidification(pool)            # or pool.solidification
        field = sol.transverse_field()        # G, R, cooling rate over the y–z section
        sol.plot_microstructure('transverse')
        sol.plot_gr_map()

    For vectorised MeltPools, `summary` returns per-grid-point statistics along
    the centreline solidification front, and `plot_map` contours them.
    """
    melt_pool: MeltPool
    _summary_cache: Optional[Dict[str, np.ndarray]] = field(default=None, repr=False)

    # ------------------------------------------------------------------ helpers
    def _point_inputs(self, idx: Optional[tuple]):
        pool = self.melt_pool
        mat = {}
        for prop in ['density', 'specific_heat', 'thermal_conductivity', 'melting_temperature',
                     'boiling_temperature', 'absorptivity', 'thermal_diffusivity']:
            mat[prop] = pool.get_property(prop, idx)
        laser_power = pool.get_property('laser_power', idx)
        scan_speed = pool.get_property('scan_speed', idx)
        beam_radius = pool.get_property('beam_radius', idx)
        ambient_temperature = pool.get_property('ambient_temperature', idx)
        return mat, laser_power, scan_speed, beam_radius, ambient_temperature

    def _micro_constants(self, idx: Optional[tuple]):
        mat = self.melt_pool.material

        def _get(name):
            val = getattr(mat, name, None)
            if val is None:
                return None
            if idx is None or not self.melt_pool.is_vectorized:
                return float(val)
            return float(np.broadcast_to(val, self.melt_pool.shape)[idx])

        return {name: _get(name) for name in
                ['cet_coefficient', 'cet_exponent', 'nucleation_density',
                 'spacing_coefficient', 'spacing_exponent']}

    def _require_scalar_index(self, idx):
        if self.melt_pool.is_vectorized and idx is None:
            raise ValueError("MeltPool is vectorised: pass idx=(i, j, ...) to select a grid point.")
        return idx if self.melt_pool.is_vectorized else None

    def _derive(self, scan_speed, dTx, dTy, dTz, consts):
        G = np.sqrt(dTx ** 2 + dTy ** 2 + dTz ** 2)
        with np.errstate(divide='ignore', invalid='ignore'):
            R = scan_speed * dTx / G
            direction = np.stack([dTx, dTy, dTz], axis=-1) / G[..., None]
        R = np.clip(R, 0.0, scan_speed)
        cooling = G * R
        phi = None
        if None not in (consts['cet_coefficient'], consts['cet_exponent'], consts['nucleation_density']):
            phi = equiaxed_fraction(G, R, consts['cet_coefficient'], consts['cet_exponent'],
                                    consts['nucleation_density'])
        spacing = None
        if None not in (consts['spacing_coefficient'], consts['spacing_exponent']):
            spacing = characteristic_spacing(cooling, consts['spacing_coefficient'], consts['spacing_exponent'])
        return G, R, cooling, direction, phi, spacing

    # ------------------------------------------------------------ public fields
    def transverse_field(self, idx: Optional[tuple] = None, resolution: int = 60) -> SolidificationField:
        """
        Solidification conditions over the full transverse (y–z) cross-section of the track.
        Each point is evaluated where the trailing melting isotherm passes it.
        """
        idx = self._require_scalar_index(idx)
        mat, P, v, r, T0 = self._point_inputs(idx)
        consts = self._micro_constants(idx)

        length, width, depth, x_tail, x_head = _calculate_eagar_tsai_meltpool_dimensions(
            P, v, r, mat, ambient_temperature=T0, resolution=250)
        if width <= 0 or depth <= 0:
            raise ValueError("No melt pool forms at these conditions (Eagar-Tsai peak < melting temperature).")

        half_w = 0.5 * width * 1.04
        y_axis = np.linspace(0.0, half_w, resolution // 2 + 1)
        z_axis = np.linspace(-depth * 1.04, 0.0, resolution)
        Y, Z = np.meshgrid(y_axis, z_axis)
        x_grid = np.linspace(x_tail - 0.05 * length, x_head, 160)

        melted, T_peak, x_front, dTx, dTy, dTz = _trailing_front(Y, Z, x_grid, P, v, r, mat, T0)

        # Mirror about y = 0 (dT/dy is odd in y).
        Y = np.concatenate([-Y[:, :0:-1], Y], axis=1)
        Z = np.concatenate([Z[:, :0:-1], Z], axis=1)
        def mirror(a, sign=1.0):
            left = a[:, :0:-1] if sign == 1.0 else sign * a[:, :0:-1]
            return np.concatenate([left, a], axis=1)
        melted, x_front, T_peak = mirror(melted), mirror(x_front), mirror(T_peak)
        dTx, dTy, dTz = mirror(dTx), mirror(dTy, -1.0), mirror(dTz)

        G, R, cooling, direction, phi, spacing = self._derive(v, dTx, dTy, dTz, consts)
        return SolidificationField('transverse', Y, Z, melted, x_front, G, R, cooling, direction,
                                   phi, spacing, peak_temperature=T_peak,
                                   melting_temperature=mat['melting_temperature'],
                                   meltpool_width=width, meltpool_depth=depth)

    def centreline_field(self, idx: Optional[tuple] = None, n_points: int = 40) -> SolidificationField:
        """ Solidification conditions along depth on the track centreline (y = 0, longitudinal plane). """
        if idx is None:
            idx = self._require_scalar_index(idx)
        return self._centreline(idx, n_points)

    def _centreline(self, idx, n_points):
        mat, P, v, r, T0 = self._point_inputs(idx)
        consts = self._micro_constants(idx)
        length, width, depth, x_tail, x_head = _calculate_eagar_tsai_meltpool_dimensions(
            P, v, r, mat, ambient_temperature=T0, resolution=250)
        if width <= 0 or depth <= 0:
            nan = np.full(n_points, np.nan)
            return SolidificationField('longitudinal', np.zeros(n_points), nan, np.zeros(n_points, bool), nan,
                                       nan, nan, nan, np.full((n_points, 3), np.nan))
        # Cosine spacing to resolve the steep change near the pool bottom.
        z = -depth * 0.5 * (1 + np.cos(np.linspace(0.02, 1.0, n_points) * np.pi))[::-1]
        z = np.sort(z)
        y = np.zeros_like(z)
        x_grid = np.linspace(x_tail - 0.05 * length, x_head, 160)
        melted, T_peak, x_front, dTx, dTy, dTz = _trailing_front(y, z, x_grid, P, v, r, mat, T0)
        G, R, cooling, direction, phi, spacing = self._derive(v, dTx, dTy, dTz, consts)
        return SolidificationField('longitudinal', y, z, melted, x_front, G, R, cooling, direction,
                                   phi, spacing, peak_temperature=T_peak,
                                   melting_temperature=mat['melting_temperature'],
                                   meltpool_width=width, meltpool_depth=depth)

    # ---------------------------------------------------------------- summaries
    @property
    def summary(self) -> Dict[str, np.ndarray]:
        """
        Per-grid-point statistics along the centreline solidification front (arrays of MeltPool.shape):
            G_mean, G_max (pool bottom), R_mean, cooling_rate_mean, cooling_rate_max,
            morphology_factor_mean, and equiaxed_fraction_mean / spacing_mean when constants exist.
        """
        if self._summary_cache is not None:
            return self._summary_cache
        shape = self.melt_pool.shape
        keys = ['G_mean', 'G_max', 'R_mean', 'cooling_rate_mean', 'cooling_rate_max',
                'morphology_factor_mean', 'equiaxed_fraction_mean', 'spacing_mean']
        out = {k: np.full(shape, np.nan) for k in keys}
        indices = list(np.ndindex(shape)) if len(shape) else [None]
        for idx in indices:
            f = self._centreline(idx, 30)
            if not np.any(f.melted):
                continue
            key = idx if idx is not None else ()
            G, R, Tdot = f.temperature_gradient, f.solidification_rate, f.cooling_rate
            out['G_mean'][key] = np.nanmean(G)
            out['G_max'][key] = np.nanmax(G)
            out['R_mean'][key] = np.nanmean(R)
            out['cooling_rate_mean'][key] = np.nanmean(Tdot)
            out['cooling_rate_max'][key] = np.nanmax(Tdot)
            with np.errstate(divide='ignore', invalid='ignore'):
                out['morphology_factor_mean'][key] = np.nanmean(np.where(R > 0, G / R, np.nan))
            if f.equiaxed_fraction is not None:
                out['equiaxed_fraction_mean'][key] = np.nanmean(f.equiaxed_fraction)
            if f.characteristic_spacing is not None:
                out['spacing_mean'][key] = np.nanmean(f.characteristic_spacing)
        self._summary_cache = out
        return out

    # -------------------------------------------------------------------- plots
    def plot_fields(self, idx: Optional[tuple] = None, resolution: int = 60, save_path: Optional[str] = None):
        """ Contour maps of G, R, cooling rate and G/R over the transverse section. """
        from .solidification_plots import plot_transverse_fields
        return plot_transverse_fields(self, self.transverse_field(idx, resolution), save_path=save_path)

    def plot_gr_map(self, idx: Optional[tuple] = None, resolution: int = 60, save_path: Optional[str] = None):
        """ Solidification (G–R) map of every point in the section, with iso-lines and CET bounds. """
        from .solidification_plots import plot_gr_map
        return plot_gr_map(self, self.transverse_field(idx, resolution), idx=idx, save_path=save_path)

    def plot_microstructure(self, view: str = 'transverse', idx: Optional[tuple] = None,
                            grain_spacing: Optional[float] = None, seed: int = 0,
                            resolution: int = 160, save_path: Optional[str] = None):
        """
        Schematic grain structure: columnar grains traced epitaxially from the fusion line
        along the local growth direction, plus equiaxed grains wherever the CET model
        predicts phi > 0.49 (requires CET constants on the Material).

        view: 'transverse' (y–z cross-section) or 'longitudinal' (x–z, along the scan).
        grain_spacing: seed spacing of columnar grains along the fusion line [m]
                       (default: melt pool width / 20, i.e. inherited grain width).
        """
        from .solidification_plots import plot_microstructure
        return plot_microstructure(self, view=view, idx=idx, grain_spacing=grain_spacing, seed=seed,
                                   resolution=resolution, save_path=save_path)

    def plot_map(self, quantity: str, x_axis: str, y_axis: str, fixed_indices: Optional[dict] = None,
                 save_path: Optional[str] = None):
        """ Contours a `summary` quantity (e.g. 'cooling_rate_mean') over a 2D slice of a parameter grid. """
        from .solidification_plots import plot_summary_map
        return plot_summary_map(self, quantity, x_axis, y_axis, fixed_indices, save_path=save_path)
