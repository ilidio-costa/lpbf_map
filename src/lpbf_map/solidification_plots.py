"""
Visualisations for the Solidification module:
    plot_transverse_fields : G, R, cooling rate and G/R over the track cross-section
    plot_gr_map            : solidification map (G vs R) with iso-lines and CET limits
    plot_microstructure    : schematic grain structure (transverse or longitudinal)
    plot_summary_map       : a summary quantity contoured over a parameter grid
"""
from typing import Optional

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, ListedColormap
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import cKDTree

from .solidification import (
    FULLY_COLUMNAR_FRACTION, FULLY_EQUIAXED_FRACTION, cet_boundary_gradient,
)
from .units import get_parameter_formatting

_UM = 1e6
_AXIAL_LIMIT = 0.2   # in-plane fraction of the growth direction below which grains are 'axial'


def _fusion_outline(ax, field, scale=_UM, **kw):
    T_m = field.melting_temperature if field.peak_temperature is not None else None
    style = dict(colors='k', linewidths=1.2)
    style.update(kw)
    if T_m is not None:
        ax.contour(field.y * scale, field.z * scale, field.peak_temperature, levels=[T_m], **style)


def plot_transverse_fields(solidification, field, save_path: Optional[str] = None):
    """ 2×2 contour maps of G, R, cooling rate and G/R across the transverse section. """
    panels = [
        (field.temperature_gradient, 'Temperature gradient G', 'K/m', True),
        (field.solidification_rate, 'Solidification rate R', 'm/s', False),
        (field.cooling_rate, 'Cooling rate G·R', 'K/s', True),
        (field.morphology_factor, 'Morphology factor G/R', 'K·s/m²', True),
    ]
    aspect = field.meltpool_depth / max(field.meltpool_width, 1e-12)
    fig, axes = plt.subplots(2, 2, figsize=(11, 2 * 4.2 * max(aspect, 0.35) + 1.6), constrained_layout=True)
    for ax, (data, title, unit, log) in zip(axes.ravel(), panels):
        d = np.where(field.melted & np.isfinite(data) & (data > 0 if log else True), data, np.nan)
        if log:
            lo, hi = np.nanpercentile(d, 1), np.nanmax(d)
            levels = np.geomspace(lo, hi, 30)
            norm = LogNorm(lo, hi)
            ax.contourf(field.y * _UM, field.z * _UM, np.clip(d, lo, hi), levels=levels,
                        norm=norm, cmap='inferno')
        else:
            norm = plt.Normalize(np.nanmin(d), np.nanmax(d))
            ax.contourf(field.y * _UM, field.z * _UM, d, levels=30, norm=norm, cmap='inferno')
        _fusion_outline(ax, field)
        ax.set_aspect('equal')
        ax.set_title(title, fontsize=12)
        ax.set_xlabel('Y (µm)')
        ax.set_ylabel('Z (µm)')
        cbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap='inferno'), ax=ax, shrink=0.9)
        cbar.set_label(unit)
    name = solidification.melt_pool.material.name
    fig.suptitle(f'{name} Solidification Conditions (transverse section)', fontsize=14)
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    return fig, axes


def plot_gr_map(solidification, field, idx=None, save_path: Optional[str] = None):
    """
    Solidification map: every point of the section in G–R space (coloured by depth),
    with iso-lines of cooling rate (G·R) and morphology factor (G/R), and the Hunt/Gäumann
    columnar and equiaxed limits when the Material carries CET constants.
    """
    m = field.melted & np.isfinite(field.temperature_gradient) & (field.solidification_rate > 0)
    G = field.temperature_gradient[m]
    R = field.solidification_rate[m]
    depth = -field.z[m] * _UM

    fig, ax = plt.subplots(figsize=(7.5, 6))
    sc = ax.scatter(R, G, c=depth, cmap='inferno_r', s=10, edgecolors='none', zorder=3)
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label('Depth below surface (µm)')

    ax.set_xscale('log')
    ax.set_yscale('log')
    R_lo, R_hi = max(R.min() * 0.5, 1e-4), R.max() * 2
    G_lo, G_hi = G.min() * 0.5, G.max() * 2
    ax.set_xlim(R_lo, R_hi)
    ax.set_ylim(G_lo, G_hi)
    R_line = np.geomspace(R_lo, R_hi, 100)

    # Iso-cooling-rate lines (G·R = const) and iso-G/R lines.
    for tdot in 10.0 ** np.arange(3, 9):
        G_line = tdot / R_line
        if np.any((G_line > G_lo) & (G_line < G_hi)):
            ax.plot(R_line, G_line, color='0.55', lw=0.8, ls='--', zorder=1)
            k = np.argmin(np.abs(np.log(G_line) - np.log(np.sqrt(G_lo * G_hi))))
            ax.text(R_line[k], G_line[k], f'{tdot:.0e} K/s', fontsize=7, color='0.35', rotation=-35,
                    ha='center', va='bottom')
    for gr in 10.0 ** np.arange(5, 13):
        G_line = gr * R_line
        if np.any((G_line > G_lo) & (G_line < G_hi)):
            ax.plot(R_line, G_line, color='0.75', lw=0.8, ls=':', zorder=1)

    mat = solidification.melt_pool.material
    consts = solidification._micro_constants(idx if solidification.melt_pool.is_vectorized else None)
    if None not in (consts['cet_coefficient'], consts['cet_exponent'], consts['nucleation_density']):
        args = (consts['cet_coefficient'], consts['cet_exponent'], consts['nucleation_density'])
        G_col = cet_boundary_gradient(R_line, FULLY_COLUMNAR_FRACTION, *args)
        G_eq = cet_boundary_gradient(R_line, FULLY_EQUIAXED_FRACTION, *args)
        ax.plot(R_line, G_col, color='#1f6fb4', lw=2, label='Fully columnar above')
        ax.plot(R_line, G_eq, color='#c0392b', lw=2, label='Fully equiaxed below')
        ax.fill_between(R_line, G_eq, G_col, color='0.85', alpha=0.5, zorder=0, label='Mixed')
        ax.legend(loc='lower left', fontsize=9, frameon=False)

    ax.set_xlabel('Solidification rate R (m/s)', fontsize=12)
    ax.set_ylabel('Temperature gradient G (K/m)', fontsize=12)
    ax.set_title(f'{mat.name} Solidification Map', fontsize=14)
    ax.grid(True, which='major', alpha=0.2)
    fig.text(0.01, 0.01, 'dashed: constant cooling rate G·R    dotted: constant G/R (decades)',
             fontsize=8, color='0.4')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    return fig, ax


## ------------------------------------------------------------ microstructure

def _grain_colormap(n, seed):
    # Independent stream from the seed-placement RNG, otherwise colour would track position.
    rng = np.random.default_rng([seed, 0xC0102])
    hues = rng.random(n)
    sat = 0.35 + 0.35 * rng.random(n)
    val = 0.70 + 0.28 * rng.random(n)
    from matplotlib.colors import hsv_to_rgb
    return ListedColormap(hsv_to_rgb(np.c_[hues, sat, val]))


def _equiaxed_labels(points, n0, area_bounds, rng, start_label):
    """ Nearest-seed (Voronoi) labelling with 2D seed density ~ N0^(2/3). """
    (x0, x1), (z0, z1) = area_bounds
    density_2d = n0 ** (2.0 / 3.0)
    n_seeds = int(np.clip(density_2d * (x1 - x0) * (z1 - z0), 20, 20000))
    seeds = np.c_[rng.uniform(x0, x1, n_seeds), rng.uniform(z0, z1, n_seeds)]
    _, nearest = cKDTree(seeds).query(points)
    return start_label + nearest


def _transverse_grains(solidification, field, grain_spacing, seed, resolution, idx=None):
    y_axis = field.y[0, :]
    z_axis = field.z[:, 0]
    G = field.temperature_gradient
    # In-plane (y–z) growth direction; grains grow up the gradient into the liquid.
    gy = np.nan_to_num(field.growth_direction[..., 1])
    gz = np.nan_to_num(field.growth_direction[..., 2])
    interp_gy = RegularGridInterpolator((z_axis, y_axis), gy, bounds_error=False, fill_value=0.0)
    interp_gz = RegularGridInterpolator((z_axis, y_axis), gz, bounds_error=False, fill_value=0.0)
    T_m = field.melting_temperature
    interp_T = RegularGridInterpolator((z_axis, y_axis), field.peak_temperature, bounds_error=False,
                                       fill_value=0.0)

    # Fusion line from the peak-temperature contour.
    import contourpy
    lines = contourpy.contour_generator(y_axis, z_axis, field.peak_temperature).lines(T_m)
    boundary = max(lines, key=len)
    seg = np.r_[0, np.cumsum(np.hypot(*np.diff(boundary, axis=0).T))]
    s_seeds = np.arange(grain_spacing / 2, seg[-1], grain_spacing)
    rng = np.random.default_rng(seed)
    s_seeds = np.clip(s_seeds + rng.uniform(-0.3, 0.3, s_seeds.size) * grain_spacing, 0, seg[-1])
    seeds = np.c_[np.interp(s_seeds, seg, boundary[:, 0]), np.interp(s_seeds, seg, boundary[:, 1])]

    # Trace each grain along the in-plane growth direction (RK2).
    step = grain_spacing / 6.0
    max_steps = int(4 * (field.meltpool_width + field.meltpool_depth) / step)
    pts, labels = [], []
    for k, p in enumerate(seeds):
        p = p.copy()
        for _ in range(max_steps):
            q = p[::-1][None, :]
            d = np.array([interp_gy(q)[0], interp_gz(q)[0]])
            mag = np.hypot(*d)
            if mag < _AXIAL_LIMIT:  # growth has turned along the scan direction
                break
            mid = p + 0.5 * step * d / mag
            qm = mid[::-1][None, :]
            dm = np.array([interp_gy(qm)[0], interp_gz(qm)[0]])
            magm = np.hypot(*dm)
            if magm < 1e-9:
                break
            p = p + step * dm / magm
            if p[1] > 0 or interp_T(p[::-1][None, :])[0] < T_m * 0.999:
                break
            pts.append(p.copy())
            labels.append(k)
        pts.append(seeds[k])
        labels.append(k)
    pts = np.asarray(pts)
    labels = np.asarray(labels)

    # Pixel labelling.
    ny = resolution * 2
    nz = max(int(resolution * field.meltpool_depth / field.meltpool_width * 2), 40)
    py = np.linspace(y_axis[0], y_axis[-1], ny)
    pz = np.linspace(z_axis[0] * 1.15, 0, nz)
    PY, PZ = np.meshgrid(py, pz)
    flat = np.c_[PY.ravel(), PZ.ravel()]
    inside = interp_T(np.c_[PZ.ravel(), PY.ravel()]) >= T_m
    label_img = np.full(flat.shape[0], -1)
    _, nearest = cKDTree(pts).query(flat[inside])
    label_img[inside] = labels[nearest]
    n_labels = seeds.shape[0]

    # Axial grains: where growth points along the scan direction, columnar grains are cut
    # end-on by the transverse section and appear as small, roughly equiaxed cross-sections.
    in_plane = np.hypot(interp_gy(np.c_[PZ.ravel(), PY.ravel()]), interp_gz(np.c_[PZ.ravel(), PY.ravel()]))
    axial = inside & (in_plane < _AXIAL_LIMIT)
    if axial.any():
        n_ax = max(int(axial.sum() * (py[1] - py[0]) * (pz[1] - pz[0]) / grain_spacing ** 2 * 1.5), 3)
        ax_pts = flat[axial]
        ax_seeds = ax_pts[rng.choice(ax_pts.shape[0], size=min(n_ax, ax_pts.shape[0]), replace=False)]
        _, nearest = cKDTree(ax_seeds).query(ax_pts)
        label_img[axial] = n_labels + nearest
        n_labels += ax_seeds.shape[0]

    eq_mask = None
    if field.equiaxed_fraction is not None:
        phi = RegularGridInterpolator((z_axis, y_axis), np.nan_to_num(field.equiaxed_fraction),
                                      bounds_error=False, fill_value=0.0)(np.c_[PZ.ravel(), PY.ravel()])
        eq = inside & (phi > FULLY_EQUIAXED_FRACTION)
        if eq.any():
            n0 = solidification._micro_constants(idx)['nucleation_density']
            eq_labels = _equiaxed_labels(flat[eq], n0, ((py[0], py[-1]), (pz[0], 0)), rng, n_labels)
            label_img[eq] = eq_labels
            n_labels = int(eq_labels.max()) + 1
            eq_mask = eq.reshape(PY.shape)

    return PY, PZ, label_img.reshape(PY.shape), n_labels, boundary, eq_mask


def _longitudinal_grains(solidification, field, grain_spacing, seed, resolution, idx=None):
    m = field.melted & np.isfinite(field.temperature_gradient)
    z = field.z[m]
    gx = field.growth_direction[m, 0]
    gz = field.growth_direction[m, 2]
    depth = field.meltpool_depth
    # Grain trajectory x(z): dx/dz = gx/gz, capped where growth turns along the scan.
    slope = np.clip(gx / np.maximum(gz, 1e-9), 0, 6.0)
    z_fine = np.linspace(-depth, 0, 400)
    slope_f = np.interp(z_fine, z, slope)
    drift = np.r_[0, np.cumsum(0.5 * (slope_f[1:] + slope_f[:-1]) * np.diff(z_fine))]

    window = 4.0 * max(depth, field.meltpool_width / 2)
    rng = np.random.default_rng(seed)
    x_seeds = np.arange(-drift[-1] - grain_spacing, window + grain_spacing, grain_spacing)
    x_seeds = np.sort(x_seeds + rng.uniform(-0.3, 0.3, x_seeds.size) * grain_spacing)

    nx = resolution * 3
    nz = max(int(nx * 1.25 * depth / window), 40)
    px = np.linspace(0, window, nx)
    pz = np.linspace(-depth * 1.25, 0, nz)
    PX, PZ = np.meshgrid(px, pz)
    inside = PZ >= -depth
    x0 = PX - np.interp(PZ, z_fine, drift)
    label_img = np.where(inside, np.searchsorted(x_seeds, x0), -1)
    n_labels = x_seeds.size + 1

    eq_mask = None
    if field.equiaxed_fraction is not None:
        phi = np.interp(PZ, z, np.nan_to_num(field.equiaxed_fraction[m]))
        eq = inside & (phi > FULLY_EQUIAXED_FRACTION)
        if eq.any():
            n0 = solidification._micro_constants(idx)['nucleation_density']
            pts = np.c_[PX[eq], PZ[eq]]
            eq_labels = _equiaxed_labels(pts, n0, ((0, window), (-depth, 0)), rng, n_labels)
            label_img[eq] = eq_labels
            n_labels = int(eq_labels.max()) + 1
            eq_mask = eq
    return PX, PZ, label_img, n_labels, (z_fine, drift), eq_mask


def plot_microstructure(solidification, view='transverse', idx=None, grain_spacing=None, seed=0,
                        resolution=160, save_path: Optional[str] = None):
    """ Schematic grain map. See Solidification.plot_microstructure for the model. """
    if view not in ('transverse', 'longitudinal'):
        raise ValueError("view must be 'transverse' or 'longitudinal'.")
    if view == 'transverse':
        field = solidification.transverse_field(idx, resolution=60)
    else:
        field = solidification.centreline_field(idx, n_points=60)
    if grain_spacing is None:
        grain_spacing = field.meltpool_width / 20.0

    if view == 'transverse':
        AX1, AZ, labels, n_labels, outline, eq_mask = _transverse_grains(
            solidification, field, grain_spacing, seed, resolution, idx)
    else:
        AX1, AZ, labels, n_labels, outline, eq_mask = _longitudinal_grains(
            solidification, field, grain_spacing, seed, resolution, idx)

    span_h = AX1.max() - AX1.min()
    span_v = -AZ.min()
    fig_w = 9.0
    fig, ax = plt.subplots(figsize=(fig_w, max(fig_w * span_v / span_h + 1.4, 3.0)))
    ax.set_facecolor('0.88')
    img = np.ma.masked_less(labels, 0).astype(float)
    ax.pcolormesh(AX1 * _UM, AZ * _UM, img, cmap=_grain_colormap(max(n_labels, 2), seed),
                  vmin=0, vmax=max(n_labels - 1, 1), shading='nearest', rasterized=True)

    if view == 'transverse':
        ax.plot(outline[:, 0] * _UM, outline[:, 1] * _UM, color='k', lw=1.3)
        ax.set_xlabel('Y (µm)')
        title_view = 'Transverse'
    else:
        ax.axhline(-field.meltpool_depth * _UM, color='k', lw=1.3)
        ax.annotate('', xy=(0.99, -0.16), xytext=(0.84, -0.16), xycoords='axes fraction',
                    arrowprops=dict(arrowstyle='->', color='k', lw=1.4), annotation_clip=False)
        ax.text(0.83, -0.16, 'scan direction', transform=ax.transAxes, ha='right', va='center', fontsize=9)
        ax.set_xlabel('X (µm)')
        title_view = 'Longitudinal'

    ax.set_ylabel('Z (µm)')
    ax.set_aspect('equal')
    mat = solidification.melt_pool.material.name
    note = 'columnar (epitaxial, traced along ∇T)'
    if eq_mask is not None:
        note += ' + equiaxed (φ > 0.49)'
    ax.set_title(f'{mat} Schematic Microstructure ({title_view})\n{note}', fontsize=12)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    return fig, ax


## ------------------------------------------------------------ parameter maps

_SUMMARY_LABELS = {
    'G_mean': ('Mean temperature gradient', 'K/m', True),
    'G_max': ('Max temperature gradient', 'K/m', True),
    'R_mean': ('Mean solidification rate', 'm/s', False),
    'cooling_rate_mean': ('Mean cooling rate', 'K/s', True),
    'cooling_rate_max': ('Max cooling rate', 'K/s', True),
    'morphology_factor_mean': ('Mean G/R', 'K·s/m²', True),
    'equiaxed_fraction_mean': ('Mean equiaxed fraction', '-', False),
    'spacing_mean': ('Mean cell spacing', 'µm', False),
}


def plot_summary_map(solidification, quantity, x_axis, y_axis, fixed_indices=None,
                     save_path: Optional[str] = None):
    pool = solidification.melt_pool
    if quantity not in _SUMMARY_LABELS:
        raise ValueError(f"Unknown quantity '{quantity}'. Choose from {list(_SUMMARY_LABELS)}.")
    data_full = solidification.summary[quantity]
    x_grid, y_grid, *_ = pool.slice_2d_dimensions(x_axis, y_axis, fixed_indices)

    shape = pool.shape
    slice_obj = [slice(None)] * len(shape)
    for dim, b in (fixed_indices or {}).items():
        slice_obj[dim] = b
    data = data_full[tuple(slice_obj)]
    if quantity == 'spacing_mean':
        data = data * _UM

    title, unit, log = _SUMMARY_LABELS[quantity]
    x_name, x_unit, x_scale = get_parameter_formatting(x_axis)
    y_name, y_unit, y_scale = get_parameter_formatting(y_axis)

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    d = np.where(np.isfinite(data) & ((data > 0) if log else True), data, np.nan)
    if np.all(np.isnan(d)):
        raise ValueError("No melt pool anywhere on this slice.")
    if log:
        lo, hi = np.nanmin(d), np.nanmax(d)
        levels = np.geomspace(lo, hi * 1.0001, 25)
        norm = LogNorm(lo, hi)
        cf = ax.contourf(x_grid * x_scale, y_grid * y_scale, d, levels=levels, norm=norm, cmap='inferno')
    else:
        norm = plt.Normalize(np.nanmin(d), np.nanmax(d))
        cf = ax.contourf(x_grid * x_scale, y_grid * y_scale, d, levels=25, norm=norm, cmap='inferno')
    cl = ax.contour(x_grid * x_scale, y_grid * y_scale, d, levels=cf.levels[::4], colors='k',
                    linewidths=0.5, alpha=0.6)
    ax.clabel(cl, inline=True, fontsize=7, fmt='%.2g')
    cbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap='inferno'), ax=ax)
    cbar.set_label(unit)
    ax.set_xlabel(f'{x_name} ({x_unit})' if x_unit else x_name, fontsize=12)
    ax.set_ylabel(f'{y_name} ({y_unit})' if y_unit else y_name, fontsize=12)
    ax.set_title(f'{pool.material.name} {title}', fontsize=14)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    return fig, ax
