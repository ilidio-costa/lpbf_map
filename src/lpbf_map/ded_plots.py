""" Plots for DEDMeltPool: track-geometry sweeps and a schematic track cross-section. """
from typing import Optional

import numpy as np
import matplotlib.pyplot as plt

from .units import get_parameter_formatting


def plot_track_geometry(pool, sweep_axis: str, save_path: Optional[str] = None):
    """ Width/height/depth [mm] and dilution/catchment [-] against a 1D sweep of `sweep_axis`. """
    if len(pool.shape) != 1:
        raise ValueError("plot_track_geometry needs a 1D parameter sweep.")
    raw = getattr(pool.parameters, sweep_axis, None)
    if raw is None:
        raw = getattr(pool.material, sweep_axis)
    name, unit, scale = get_parameter_formatting(sweep_axis)
    x = np.broadcast_to(raw, pool.shape) * scale

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))
    for key, label in (('width', 'Width'), ('track_height', 'Height'), ('depth', 'Depth')):
        val = pool.width if key == 'width' else pool.depth if key == 'depth' else pool.track_height
        ax1.plot(x, np.broadcast_to(val, pool.shape) * 1e3, marker='o', ms=3, label=label)
    ax1.set_xlabel(f"{name} ({unit})" if unit else name)
    ax1.set_ylabel('mm')
    ax1.legend(frameon=False)
    ax2.plot(x, np.broadcast_to(pool.dilution, pool.shape), marker='o', ms=3, label='Dilution')
    ax2.plot(x, np.broadcast_to(pool.catchment_efficiency, pool.shape), marker='s', ms=3, label='Catchment')
    ax2.set_xlabel(f"{name} ({unit})" if unit else name)
    ax2.set_ylim(0, 1)
    ax2.legend(frameon=False)
    for ax in (ax1, ax2):
        ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches='tight')
    return fig, (ax1, ax2)


def plot_cross_section(pool, idx: Optional[tuple] = None, save_path: Optional[str] = None):
    """ Parabolic clad (height h, chord W) above the substrate and a half-ellipse melt region of depth d. """
    def at(v):
        v = np.asarray(v)
        return float(v if (idx is None or v.ndim == 0) else v[idx])
    W, d, h = at(pool.width) * 1e3, at(pool.depth) * 1e3, at(pool.track_height) * 1e3
    y = np.linspace(-W / 2, W / 2, 200)
    fig, ax = plt.subplots(figsize=(5, 3.5))
    span = max(W, 1e-3)
    ax.axhline(0, color='0.3', lw=0.8)
    ax.fill_between(y, 0, h * (1 - (2 * y / W) ** 2) if W > 0 else 0 * y, color='#4C78A8', alpha=0.7, label='Clad')
    ax.fill_between(y, -d * np.sqrt(np.clip(1 - (2 * y / W) ** 2, 0, 1)) if W > 0 else 0 * y, 0,
                    color='#F58518', alpha=0.6, label='Remelted substrate')
    ax.set_xlim(-0.8 * span, 0.8 * span)
    ax.set_aspect('equal')
    ax.set_xlabel('y (mm)')
    ax.set_ylabel('z (mm)')
    ax.set_title(f"W = {W:.2f} mm, h = {h:.2f} mm, d = {d:.2f} mm, "
                 f"D = {at(pool.dilution) * 100:.0f} %", fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc='lower right')
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches='tight')
    return fig, ax
