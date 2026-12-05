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
