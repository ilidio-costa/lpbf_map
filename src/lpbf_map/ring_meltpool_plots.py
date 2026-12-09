import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle
from typing import Optional


def plot_ring_views(pool, view_type: str = 'top', save_path: Optional[str] = None, resolution: int = 120,
                    remove_background: bool = False, y_slice: float = 0.0):
    """
    Thermal field of a RingMeltPool, same look as MeltPool.plot_top_view / plot_side_view:
    inferno temperature map, cyan dashed melting isotherm, equal axes in µm.

    view_type 'top'  : surface (z = 0), X vs Y, with the beam ring (and centre spot) outlined in white.
    view_type 'side' : longitudinal section at y = y_slice, X vs depth Z.
    """
    if view_type not in ('top', 'side'):
        raise ValueError("view_type must be 'top' or 'side'.")

    Tm = float(pool.material.melting_temperature)
    Tamb = float(pool.parameters.ambient_temperature)
    a = float(pool.parameters.beam_radius)
    R = float(pool.ring_radius)
    dims = pool.dimensions
    melted = dims.length > 0.0

    # Extents: the melted region plus the beam footprint, padded
    beam_half = R + 2.0 * a
    x_min = min(dims.x_tail if melted else -3.0 * beam_half, -beam_half)
    x_max = max(dims.x_front if melted else beam_half, beam_half)
    pad = 0.1 * (x_max - x_min)
    x_min, x_max = x_min - pad, x_max + pad

    X = np.linspace(x_min, x_max, resolution)
    if view_type == 'top':
        y_max = max(dims.width / 2.0 * 1.15 if melted else 0.0, beam_half)
        Yh = np.linspace(0.0, y_max, resolution // 2 + 1)
        Th = pool.temperature_field(X[None, :], Yh[:, None], 0.0)          # y >= 0 (field is symmetric)
        Y = np.concatenate([-Yh[:0:-1], Yh])
        T = np.concatenate([Th[:0:-1], Th], axis=0)
        V = Y
    else:
        z_max = max(dims.depth * 1.3 if melted else 0.0, beam_half)
        Z = np.linspace(-z_max, 0.0, max(resolution // 2, 40))
        T = pool.temperature_field(X[None, :], float(y_slice), Z[:, None])
        V = Z

    Xm, Vm = np.meshgrid(X * 1e6, V * 1e6)
    T_hi = max(float(T.max()), Tm) * 1.05
    levels = np.linspace(Tamb, T_hi, 50)
    plot_data = np.ma.masked_less(T, Tm) if remove_background else T

    span_x, span_v = (x_max - x_min), (V.max() - V.min())
    fig_w = 7.5
    fig_h = max(fig_w * span_v / span_x, 1.2) + 1.6
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), constrained_layout=True)

    cf = ax.contourf(Xm, Vm, plot_data, levels=levels, cmap='inferno', vmin=Tamb, vmax=T_hi, extend='both')
    if T.max() > Tm:
        ax.contour(Xm, Vm, T, levels=[Tm], colors='cyan', linewidths=1.5, linestyles='--')

    if view_type == 'top':
        ax.add_patch(Circle((0, 0), R * 1e6, fill=False, ec='white', ls=':', lw=1.2))
        if pool.center_power_fraction > 0.0:
            ax.add_patch(Circle((0, 0), float(pool.center_radius) * 1e6, fill=False, ec='white', ls=':', lw=1.2))
        ax.set_ylabel("Y (µm)")
    else:
        ax.set_ylabel("Z (µm)")
    ax.set_xlabel("X (µm)")
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.2)

    cbar = fig.colorbar(cf, ax=ax, location='right', aspect=30)
    cbar.set_label('Temperature (K)', fontsize=12)

    title = f"{pool.material.name} Ring Melt Pool {view_type.title()} View"
    if view_type == 'side':
        title += f" (y = {y_slice * 1e6:.0f} µm)"
    if not melted:
        info = "No Melt Pool"
    elif view_type == 'top':
        info = f"L: {dims.length * 1e6:.1f}µm | W: {dims.width * 1e6:.1f}µm"
        if dims.gap_width > 0.0:
            info += f" | gap: {dims.gap_width * 1e6:.1f}µm"
    else:
        info = f"D: {dims.depth * 1e6:.1f}µm | centre D: {dims.center_depth * 1e6:.1f}µm"
    ax.set_title(f"{title}\n{info}", fontsize=12)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    return fig, ax


def plot_ring_cross_section(pool, save_path: Optional[str] = None, resolution: int = 100,
                            hatch_spacing: Optional[float] = None, layer_thickness: Optional[float] = None):
    """
    Transverse section of a RingMeltPool: the peak temperature reached at each (y, z) while the beam passes
    (max over x), which is what the solidified track cross-section shows. Melting isotherm in cyan, boiling
    isotherm in white, flank extents as brackets, neighbouring tracks (hatch_spacing) dashed grey and the
    layer thickness as a dotted line.
    """
    h = hatch_spacing if hatch_spacing is not None else pool.parameters.hatch_spacing
    t = layer_thickness if layer_thickness is not None else pool.parameters.layer_thickness
    h = None if h is None else float(h)
    t = None if t is None else float(t)

    Tm = float(pool.material.melting_temperature)
    Tb = getattr(pool.material, 'boiling_temperature', None)
    Tamb = float(pool.parameters.ambient_temperature)
    a = float(pool.parameters.beam_radius)
    R = float(pool.ring_radius)
    dims = pool.dimensions
    melted = dims.length > 0.0

    y_half = max(dims.width / 2.0 * 1.2 if melted else 0.0, R + 2.0 * a)
    if h is not None:
        y_half = max(y_half, h + 0.5 * dims.width)
    z_max = max(dims.depth * 1.5 if melted else 0.0, 2.0 * a)
    x_lo = dims.x_tail if melted else -6.0 * (R + a)
    x_hi = dims.x_front if melted else 2.0 * (R + a)

    xs = np.linspace(x_lo, x_hi, max(40, resolution // 2))
    Yh = np.linspace(0.0, y_half, resolution // 2 + 1)
    Z = np.linspace(-z_max, 0.0, max(40, resolution // 2))
    G = pool.temperature_field(xs[:, None, None], Yh[None, :, None], Z[None, None, :]).max(axis=0)  # (y, z)
    Y = np.concatenate([-Yh[:0:-1], Yh])
    G = np.concatenate([G[:0:-1], G], axis=0).T  # (z, y)

    Ym, Zm = np.meshgrid(Y * 1e6, Z * 1e6)
    T_hi = max(float(G.max()), Tm) * 1.05
    fig_w = 8.0
    fig, ax = plt.subplots(figsize=(fig_w, max(fig_w * z_max / (2 * y_half), 1.5) + 1.8), constrained_layout=True)
    cf = ax.contourf(Ym, Zm, G, levels=np.linspace(Tamb, T_hi, 50), cmap='inferno', vmin=Tamb, vmax=T_hi,
                     extend='both')
    if G.max() > Tm:
        ax.contour(Ym, Zm, G, levels=[Tm], colors='cyan', linewidths=1.5, linestyles='--')
    if Tb is not None and G.max() > float(Tb):
        ax.contour(Ym, Zm, G, levels=[float(Tb)], colors='white', linewidths=1.2, linestyles='-')

    if melted:
        y_p, d_p = dims.full_profile()
        if h is not None:
            for k in (-1, 1):
                ax.plot((y_p + k * h) * 1e6, -d_p * 1e6, color='0.75', lw=1.0, ls='--')
        for f in pool.flanks:
            ax.annotate('', xy=(f.y_min * 1e6, -f.depth * 1e6 - 0.04 * z_max * 1e6),
                        xytext=(f.y_max * 1e6, -f.depth * 1e6 - 0.04 * z_max * 1e6),
                        arrowprops=dict(arrowstyle='|-|,widthA=0.25,widthB=0.25', color='lime', lw=1.0, shrinkA=0, shrinkB=0))
    if t is not None:
        ax.axhline(-t * 1e6, color='white', ls=':', lw=1.0)

    ax.set_xlim(Y[0] * 1e6, Y[-1] * 1e6)
    ax.set_aspect('equal')
    ax.set_xlabel("Y (µm)")
    ax.set_ylabel("Z (µm)")
    ax.grid(True, alpha=0.2)
    cbar = fig.colorbar(cf, ax=ax, location='right', aspect=30)
    cbar.set_label('Peak temperature (K)', fontsize=12)

    title = f"{pool.material.name} Ring Melt Pool Cross Section"
    if not melted:
        info = "No Melt Pool"
    else:
        ind = pool.defect_indicators(hatch_spacing=h, layer_thickness=t)
        info = f"W: {dims.width * 1e6:.1f}µm | D: {dims.depth * 1e6:.1f}µm | flank D/W: {ind['flank_aspect_ratio']:.2f}"
        if 'overlap_depth' in ind:
            info += f" | overlap D: {ind['overlap_depth'] * 1e6:.1f}µm"
    ax.set_title(f"{title}\n{info}", fontsize=12)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    return fig, ax
