""" Plots for ThermalHistory: preheat against layer number and preheat maps over a parameter grid. """
from typing import Optional

import numpy as np
import matplotlib.pyplot as plt

from .units import get_parameter_formatting


def plot_preheat_curve(history, n_layers: int, save_path: Optional[str] = None):
    if len(history.shape) != 0:
        raise ValueError("plot_preheat_curve needs a scalar parameter set; slice the grid first.")
    curve = history.preheat_curve(n_layers)
    T0 = float(history.parameters.ambient_temperature)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(np.arange(n_layers), curve, color=plt.cm.inferno(0.55), lw=2)
    ax.axhline(T0, color='0.6', lw=1, ls='--')
    ax.text(n_layers * 0.99, T0, 'ambient', ha='right', va='bottom', fontsize=9, color='0.4')
    ax.set_xlabel('Layer number', fontsize=12)
    ax.set_ylabel('Effective preheat (K)', fontsize=12)
    ax.set_title(f'{history.material.name} Heat Accumulation', fontsize=14)
    ax.grid(True, ls='--', alpha=0.5)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    return fig, ax


def _axis_values(history, name):
    for obj in (history.parameters, history.strategy, history.material):
        val = getattr(obj, name, None)
        if val is not None:
            return np.broadcast_to(np.asarray(val, dtype=float), history.shape)
    raise ValueError(f"Axis '{name}' not found on parameters, strategy or material.")


def plot_preheat_map(history, x_axis, y_axis, fixed_indices=None, save_path: Optional[str] = None):
    shape = history.shape
    if len(shape) < 2:
        raise ValueError("plot_map needs at least a 2D grid.")
    sl = [slice(None)] * len(shape)
    for dim, b in (fixed_indices or {}).items():
        sl[dim] = b
    sl = tuple(sl)
    X, Y = _axis_values(history, x_axis)[sl], _axis_values(history, y_axis)[sl]
    Z = history.effective_ambient_temperature[sl]
    hot = history.exceeds_melting[sl]

    xn, xu, xs = get_parameter_formatting(x_axis)
    yn, yu, ys = get_parameter_formatting(y_axis)
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    cf = ax.contourf(X * xs, Y * ys, Z, levels=25, cmap='inferno')
    cl = ax.contour(X * xs, Y * ys, Z, levels=cf.levels[::4], colors='k', linewidths=0.5, alpha=0.6)
    ax.clabel(cl, inline=True, fontsize=7, fmt='%.0f')
    if hot.any():
        ax.contourf(X * xs, Y * ys, hot.astype(float), levels=[0.5, 1.5], colors='none', hatches=['//'])
    fig.colorbar(cf, ax=ax).set_label('Effective preheat (K)')
    ax.set_xlabel(f'{xn} ({xu})' if xu else xn, fontsize=12)
    ax.set_ylabel(f'{yn} ({yu})' if yu else yn, fontsize=12)
    ax.set_title(f'{history.material.name} Effective Preheat', fontsize=14)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    return fig, ax


def plot_printability_comparison(spaces, titles, x_axis, y_axis, fixed_indices=None,
                                 save_path: Optional[str] = None):
    """
    Side-by-side printability maps (e.g. without / with heat accumulation) on shared axes,
    using the same defect colours as PrintabilitySpace.plot_2d. Returns (fig, axes, area_fractions)
    where area_fractions[i][label] is the share of the slice each class occupies.
    """
    import matplotlib.patches as mpatches
    from scipy.ndimage import gaussian_filter
    from .printability_plots import DEFECT_COLORS

    n = len(spaces)
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n + 1.8, 5.2), sharey=True)
    axes = np.atleast_1d(axes)
    xn, xu, xs = get_parameter_formatting(x_axis)
    yn, yu, ys = get_parameter_formatting(y_axis)
    fractions = []
    labels = spaces[0].defect_labels
    for ax, space, title in zip(axes, spaces, titles):
        X, Y, D = space.slice_2d(x_axis, y_axis, fixed_indices)
        frac = {}
        for uid in sorted(space.defect_labels):
            mask = (D == uid).astype(float)
            frac[space.defect_labels[uid]] = float(mask.mean())
            ax.contourf(X * xs, Y * ys, gaussian_filter(mask, sigma=1.0), levels=[0.5, 2.0],
                        colors=[DEFECT_COLORS.get(uid, '#333333')], alpha=0.9)
        fractions.append(frac)
        ax.set_title(f"{title}\nsafe: {100 * frac.get('Safe', 0):.0f}% of map", fontsize=12)
        ax.set_xlabel(f'{xn} ({xu})' if xu else xn, fontsize=12)
        ax.set_box_aspect(1)
    axes[0].set_ylabel(f'{yn} ({yu})' if yu else yn, fontsize=12)
    patches = [mpatches.Patch(color=DEFECT_COLORS.get(uid, '#333333'), label=labels[uid]) for uid in sorted(labels)]
    axes[-1].legend(handles=patches, loc='center left', bbox_to_anchor=(1.04, 0.5), frameon=False)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    return fig, axes, fractions


def _cross_section_with_beam(history, y, z, beam_position):
    from .solidification import _eagar_tsai_field
    T = history.temperature_field(y, z)
    q = history._inputs()
    md = {'thermal_diffusivity': float(q['alpha']), 'absorptivity': float(q['A']),
          'thermal_conductivity': float(q['k'])}
    # current vector, beam at the section: Eagar–Tsai cross-section just behind the beam
    return T + _eagar_tsai_field(-float(history.parameters.beam_radius), y, z, float(q['P']), float(q['v']),
                                 float(history.parameters.beam_radius), md, 0.0)


def plot_temperature_field(history, track_counts, width, depth, save_path: Optional[str] = None):
    """ Cross-sections (y–z) as the current track starts, after an increasing number of earlier tracks. """
    from dataclasses import replace
    if len(history.shape):
        raise ValueError("plot_temperature_field needs a scalar parameter set.")
    h = float(history.parameters.hatch_spacing)
    Tm = float(np.max(history.material.melting_temperature))
    T0 = float(history.parameters.ambient_temperature)
    y = np.linspace(-width, 0.25 * width, 360)
    z = np.linspace(-depth, 0, 120)
    Y, Z = np.meshgrid(y, z)
    fields = [replace(history, strategy=replace(history.strategy, tracks_before=int(n))).temperature_field(Y, Z)
              for n in track_counts]
    vmax = max(f.max() for f in fields)
    fig, axes = plt.subplots(len(track_counts), 1, figsize=(10, 2.0 * len(track_counts) + 1.2), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, n, F in zip(axes, track_counts, fields):
        cf = ax.contourf(Y * 1e6, Z * 1e6, F, levels=np.linspace(T0, vmax, 40), cmap='inferno', extend='max')
        for kk in range(1, int(n) + 1):
            if -kk * h >= y[0]:
                ax.plot(-kk * h * 1e6, 0, marker='v', color='w', ms=4, clip_on=False)
        ax.plot(0, 0, marker='v', color='#3a7bd5', ms=8, clip_on=False)
        ax.set_aspect('equal')
        ax.set_ylabel('z (µm)')
        ax.set_title(f'after {n} earlier track{"s" if n != 1 else ""}: preheat at the new track '
                     f'{F[-1, np.argmin(np.abs(y))]:.0f} K', fontsize=10, loc='left')
    axes[-1].set_xlabel('y (µm), new track at 0, earlier tracks to the left (▼)')
    fig.colorbar(cf, ax=axes, shrink=0.9).set_label('Temperature (K)')
    fig.suptitle(f'{history.material.name}: heat left behind by earlier tracks (cross-section)', fontsize=13)
    if save_path:
        plt.savefig(save_path, dpi=250, bbox_inches='tight')
    return fig, axes


def plot_build_history(history, n_layers, depth, save_path: Optional[str] = None):
    """ Temperature below the current surface (no in-layer tracks) as layers are added. """
    from dataclasses import replace
    if len(history.shape):
        raise ValueError("plot_build_history needs a scalar parameter set.")
    if history.strategy.interlayer_time is None:
        raise ValueError("Set ScanStrategy.interlayer_time to model layer heating.")
    z = np.linspace(-depth, 0, 150)
    layers = np.unique(np.linspace(1, n_layers, 120).astype(int))
    M = np.array([replace(history, strategy=replace(history.strategy, layers_before=int(n), tracks_before=0,
                                                    rescan_count=history.strategy.rescan_count)
                          ).temperature_field(np.zeros_like(z), z) for n in layers]).T
    t = float(history.parameters.layer_thickness)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    cf = ax.contourf(layers, z * 1e3, M, levels=40, cmap='inferno')
    base = -(float(history.strategy.base_height) + layers * t) * 1e3
    ax.plot(layers, base, color='w', lw=1.2, ls='--')
    inside = np.flatnonzero(base >= -depth * 1e3)
    if inside.size:
        i = inside[len(inside) // 2]
        ax.text(layers[i], base[i], '  baseplate (held at T₀)', color='w', va='bottom', fontsize=9, clip_on=True)
    ax.set_ylim(-depth * 1e3, 0)
    ax.set_xlabel('layer number (time →)')
    ax.set_ylabel('depth below the current surface (mm)')
    fig.colorbar(cf, ax=ax).set_label('Temperature (K)')
    ax.set_title(f'{history.material.name}: heat building up layer by layer '
                 f'({float(history.strategy.interlayer_time):g} s between layers)', fontsize=12)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=250, bbox_inches='tight')
    return fig, ax


def plot_scan_snapshot(history, beam_fraction, tracks_shown, save_path: Optional[str] = None):
    """ Scan path (reality) and the simulated surface / cross-section temperature at the same moment. """
    from matplotlib.patches import FancyArrowPatch
    if len(history.shape):
        raise ValueError("plot_scan_snapshot needs a scalar parameter set.")
    s = history.strategy
    L = float(s.track_length)
    h = float(history.parameters.hatch_spacing)
    n = s.tracks_before if tracks_shown is None else min(tracks_shown, s.tracks_before)
    xb = beam_fraction * L
    Tm = float(np.max(history.material.melting_temperature))
    T0 = float(history.parameters.ambient_temperature)
    x = np.linspace(0, L, 500)
    y = np.linspace(-(n + 0.5) * h, 2.5 * h, 260)
    X, Y = np.meshgrid(x, y)
    T = history.surface_field(X, Y, xb)

    fig = plt.figure(figsize=(15, 6.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.35, 1], height_ratios=[1, 1])
    ax0 = fig.add_subplot(gs[:, 0])
    cf = ax0.contourf(X * 1e3, Y * 1e3, np.minimum(T, Tm * 1.3), levels=np.linspace(T0, Tm * 1.3, 45),
                      cmap='inferno')
    ax0.contour(X * 1e3, Y * 1e3, T, levels=[Tm], colors='#3a7bd5', linewidths=1.4)
    for k in range(0, n + 1):                                  # scan path: done vectors + current one
        forward = s.scan_pattern == 'unidirectional' or k % 2 == 0
        yk = -k * h * 1e3
        x_end = xb if k == 0 else L
        a, b = (0, x_end) if forward else (L, 0)
        if k == 0:
            ax0.plot([0, L], [yk, yk], color='w', lw=0.8, ls=':', alpha=0.8)
        ax0.add_patch(FancyArrowPatch((a * 1e3, yk), (b * 1e3, yk), arrowstyle='-|>', mutation_scale=9,
                                      color='w', lw=0.8, alpha=0.75 if k else 1.0))
    ax0.plot(xb * 1e3, 0, 'o', ms=9, mfc='none', mec='#3a7bd5', mew=2)
    ax0.set_aspect('equal')
    ax0.set_xlabel('x along the vector (mm)')
    ax0.set_ylabel('y across vectors (mm)')
    ax0.set_title(f'Scan strategy and surface temperature, beam at {beam_fraction:.0%} of vector {n + 1}\n'
                  f'({s.scan_pattern}, vectors {L * 1e3:g} mm, hatch {h * 1e6:.0f} µm; blue line = melt pool)',
                  fontsize=11)
    fig.colorbar(cf, ax=ax0, shrink=0.8).set_label('Temperature (K)')

    # cross-section through the beam
    ax1 = fig.add_subplot(gs[0, 1])
    yy = np.linspace(-(min(n, 8) + 0.5) * h, 2.0 * h, 260)
    zz = np.linspace(-3 * h, 0, 110)
    YY, ZZ = np.meshgrid(yy, zz)
    Tc = _cross_section_with_beam(history, YY, ZZ, xb)
    ax1.contourf(YY * 1e6, ZZ * 1e6, np.minimum(Tc, Tm * 1.3), levels=np.linspace(T0, Tm * 1.3, 45), cmap='inferno')
    ax1.contour(YY * 1e6, ZZ * 1e6, Tc, levels=[Tm], colors='#3a7bd5', linewidths=1.4)
    ax1.set_aspect('equal')
    ax1.set_xlabel('y (µm)'); ax1.set_ylabel('z (µm)')
    ax1.set_title('Cross-section through the beam (simulation)', fontsize=11)

    # what the model passes on
    ax2 = fig.add_subplot(gs[1, 1])
    ax2.plot(x * 1e3, history.surface_field(x, np.zeros_like(x), xb, include_beam=False), color='0.2', lw=2,
             label='preheat ahead of / behind the beam on this vector')
    ax2.axhline(T0, color='0.6', ls='--', lw=1, label='nominal ambient T₀')
    ax2.axvline(xb * 1e3, color='#3a7bd5', lw=1.2)
    ax2.set_xlabel('x along the current vector (mm)'); ax2.set_ylabel('T (K)')
    ax2.set_title('Preheat along the current vector (the T_eff passed to MeltPool)', fontsize=11)
    ax2.legend(frameon=False, fontsize=8); ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches='tight')
    return fig, (ax0, ax1, ax2)
