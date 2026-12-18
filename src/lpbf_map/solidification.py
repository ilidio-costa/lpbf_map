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

from typing import Callable, Dict, Optional

import numpy as np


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


def gaussian_field(laser_power, scan_speed, beam_radius, material_dict, ambient_temperature=0.0) -> Callable:
    """ Eagar-Tsai field of a Gaussian beam as a callable field(x, y, z, with_gradient=False). """
    def field(x, y, z, with_gradient=False):
        return _eagar_tsai_field(x, y, z, laser_power, scan_speed, beam_radius, material_dict,
                                 ambient_temperature, with_gradient=with_gradient)
    return field


def final_freezing_front(field: Callable, y, z, x_grid, melting_temperature, n_bisect=40):
    """
    For each (y, z) point, finds the x position where that point last re-solidifies and evaluates
    T and grad T there. `field(x, y, z, with_gradient=False)` is the steady temperature field of any
    source travelling in +x (returns T, or (T, dT/dx, dT/dy, dT/dz) with with_gradient=True).

    The source moves in +x, so a fixed point sees the field from large x to small x; the last freezing
    is the trailing-most crossing, x_f = min{x : T(x, y, z) >= T_m}. For a Gaussian beam a point melts
    once and this is the trailing isotherm; under a ring it can melt, freeze and remelt as the leading
    and trailing arcs pass, and only the last freezing sets the final microstructure.

    Returns (melted_mask, peak_temperature, x_front, dTx, dTy, dTz), each with the shape of y.
    """
    y = np.asarray(y, float)
    z = np.asarray(z, float)
    shape = y.shape
    yf, zf = y.ravel(), z.ravel()
    n_x = x_grid.size

    T_scan = field(x_grid[None, :], yf[:, None], zf[:, None])
    T_peak = T_scan.max(axis=1)
    melted = T_peak >= melting_temperature

    j = np.clip(np.argmax(T_scan >= melting_temperature, axis=1), 1, n_x - 1)   # first melted node
    lo, hi = x_grid[j - 1].copy(), x_grid[j].copy()                              # T(lo) < T_m <= T(hi)
    m = melted
    for _ in range(n_bisect):
        mid = 0.5 * (lo[m] + hi[m])
        hot = field(mid, yf[m], zf[m]) >= melting_temperature
        hi_m, lo_m = hi[m], lo[m]
        hi_m[hot] = mid[hot]
        lo_m[~hot] = mid[~hot]
        hi[m], lo[m] = hi_m, lo_m

    x_front = np.full(yf.size, np.nan)
    x_front[m] = 0.5 * (lo[m] + hi[m])
    grads = [np.full(yf.size, np.nan) for _ in range(3)]
    if m.any():
        _, gx, gy, gz = field(x_front[m], yf[m], zf[m], with_gradient=True)
        for arr, val in zip(grads, (gx, gy, gz)):
            arr[m] = val

    r = lambda a: a.reshape(shape)
    return r(melted), r(T_peak), r(x_front), r(grads[0]), r(grads[1]), r(grads[2])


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


## ===================== Shared by MeltPool and RingMeltPool ============ ##
# Both pools expose these through the same properties (temperature_gradient, solidification_rate,
# cooling_rate, ...) and methods (solidification_front, plot_microstructure, ...); each pool only
# supplies its own temperature field and pool extent.
#
# A solidification front is a plain dict:
#   view                    'transverse' (y–z section, arrays shaped (z rows, y columns))
#                           or 'longitudinal' (1D along depth on the centreline y = 0)
#   y, z, melted, x_front   point coordinates, melted mask, x of the last freezing [m]
#   temperature_gradient    G [K/m]
#   solidification_rate     R [m/s]
#   cooling_rate            G·R [K/s]
#   morphology_factor       G/R [K·s/m²]
#   growth_direction        (..., 3) unit vector (x, y, z)
#   equiaxed_fraction       phi, or None without CET constants
#   morphology              0 columnar / 1 mixed / 2 equiaxed (Hunt limits), or None
#   characteristic_spacing  cell / dendrite arm spacing [m], or None without constants
#   peak_temperature        peak T reached at each point [K]
#   melting_temperature, meltpool_width, meltpool_depth   scalars used by the plots
# Arrays are NaN outside the melted region.

SUMMARY_KEYS = ('G_mean', 'G_max', 'R_mean', 'cooling_rate_mean', 'cooling_rate_max',
                'morphology_factor_mean', 'equiaxed_fraction_mean', 'spacing_mean')


def micro_constants(pool, idx: Optional[tuple] = None) -> dict:
    """ Optional CET / spacing constants of the Material (None when absent). """
    return {name: pool.get_property(name, idx) for name in
            ['cet_coefficient', 'cet_exponent', 'nucleation_density', 'spacing_coefficient', 'spacing_exponent']}


def _derive(scan_speed, dTx, dTy, dTz, consts):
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


def _morphology(phi):
    if phi is None:
        return None
    out = np.full(phi.shape, np.nan)
    out[phi < FULLY_COLUMNAR_FRACTION] = 0
    out[(phi >= FULLY_COLUMNAR_FRACTION) & (phi <= FULLY_EQUIAXED_FRACTION)] = 1
    out[phi > FULLY_EQUIAXED_FRACTION] = 2
    return out


def _front_dict(view, y, z, melted, x_front, T_peak, dTx, dTy, dTz, scan_speed, consts,
                melting_temperature, width, depth) -> dict:
    G, R, cooling, direction, phi, spacing = _derive(scan_speed, dTx, dTy, dTz, consts)
    with np.errstate(divide='ignore', invalid='ignore'):
        morphology_factor = G / R
    return {'view': view, 'y': y, 'z': z, 'melted': melted, 'x_front': x_front,
            'temperature_gradient': G, 'solidification_rate': R, 'cooling_rate': cooling,
            'morphology_factor': morphology_factor, 'growth_direction': direction,
            'equiaxed_fraction': phi, 'morphology': _morphology(phi), 'characteristic_spacing': spacing,
            'peak_temperature': T_peak, 'melting_temperature': float(melting_temperature),
            'meltpool_width': float(width), 'meltpool_depth': float(depth)}


def solidification_front(field: Callable, scan_speed, melting_temperature, consts, *, x_tail, x_head,
                         width, depth, centreline_depth=None, view='transverse', resolution=60) -> dict:
    """
    Solidification conditions where each point of a section last freezes, for any steady source.

    field:            callable field(x, y, z, with_gradient=False), source travelling in +x
    x_tail, x_head:   x extent of the melt pool [m] (the scan grid runs from just behind x_tail to x_head)
    width, depth:     pool width and maximum depth [m]
    centreline_depth: melt depth at y = 0 [m] for view='longitudinal' (defaults to depth; a ring pool
                      can be shallower, or unmelted, on its centreline)
    view:             'transverse' (y–z section, mirrored about y = 0) or 'longitudinal' (depth at y = 0)
    """
    if width <= 0 or depth <= 0:
        raise ValueError("No melt pool forms at these conditions.")
    length = x_head - x_tail
    x_grid = np.linspace(x_tail - 0.05 * length, x_head, 160)

    if view == 'transverse':
        y_axis = np.linspace(0.0, 0.5 * width * 1.04, resolution // 2 + 1)
        z_axis = np.linspace(-depth * 1.04, 0.0, resolution)
        Y, Z = np.meshgrid(y_axis, z_axis)
        melted, T_peak, x_front, dTx, dTy, dTz = final_freezing_front(field, Y, Z, x_grid, melting_temperature)

        def mirror(a, sign=1.0):   # mirror about y = 0 (dT/dy is odd in y)
            return np.concatenate([sign * a[:, :0:-1], a], axis=1)
        Y, Z = mirror(Y, -1.0), mirror(Z)
        melted = np.concatenate([melted[:, :0:-1], melted], axis=1)
        x_front, T_peak = mirror(x_front), mirror(T_peak)
        dTx, dTy, dTz = mirror(dTx), mirror(dTy, -1.0), mirror(dTz)
    elif view == 'longitudinal':
        d0 = depth if centreline_depth is None else centreline_depth
        if d0 <= 0:
            raise ValueError("The centreline (y = 0) does not melt: no longitudinal section to show.")
        Z = np.sort(-d0 * 0.5 * (1 + np.cos(np.linspace(0.02, 1.0, resolution) * np.pi)))  # dense near bottom
        Y = np.zeros_like(Z)
        melted, T_peak, x_front, dTx, dTy, dTz = final_freezing_front(field, Y, Z, x_grid, melting_temperature)
    else:
        raise ValueError("view must be 'transverse' or 'longitudinal'.")

    return _front_dict(view, Y, Z, melted, x_front, T_peak, dTx, dTy, dTz, scan_speed, consts,
                       melting_temperature, width, depth)


def front_statistics(front: dict) -> Dict[str, float]:
    """ Means and maxima of G, R, G·R, G/R (and phi, spacing when available) over the melted points. """
    out = {k: float('nan') for k in SUMMARY_KEYS}
    ok = front['melted'] & np.isfinite(front['temperature_gradient'])
    if not ok.any():
        return out
    G, R, C = front['temperature_gradient'][ok], front['solidification_rate'][ok], front['cooling_rate'][ok]
    out['G_mean'], out['G_max'] = float(np.mean(G)), float(np.max(G))
    out['R_mean'] = float(np.mean(R))
    out['cooling_rate_mean'], out['cooling_rate_max'] = float(np.mean(C)), float(np.max(C))
    with np.errstate(divide='ignore', invalid='ignore'):
        out['morphology_factor_mean'] = float(np.nanmean(np.where(R > 0, G / R, np.nan)))
    if front['equiaxed_fraction'] is not None:
        out['equiaxed_fraction_mean'] = float(np.nanmean(front['equiaxed_fraction'][ok]))
    if front['characteristic_spacing'] is not None:
        out['spacing_mean'] = float(np.nanmean(front['characteristic_spacing'][ok]))
    return out
