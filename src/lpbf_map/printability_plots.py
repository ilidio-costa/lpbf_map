import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
from mpl_toolkits.mplot3d import Axes3D
from scipy.ndimage import gaussian_filter
import numpy as np
from typing import Dict, Optional, Tuple, List

# Shared defect palette (priority id → colour): 0=Safe, 1=Balling, 2=LoF, 3=Keyhole, 4=Hot cracking
DEFECT_COLORS = {
    0: '#140b34',
    1: '#f6d746',
    2: '#e55c30',
    3: '#84206b',
    4: '#3a7bd5',
}

# Region drawing style shared by every map (`style` argument):
#   'smooth' — each defect mask is blurred with a Gaussian filter (sigma = 1 grid cell) and filled above 0.5,
#              giving curved boundaries that read well next to experimental points; the boundary position
#              is interpolated, so it is only as good as the grid spacing.
#   'voxel'  — every grid point is drawn as a flat cell centred on it, showing exactly what was computed.
STYLES = ('smooth', 'voxel')


def _check_style(style):
    if style not in STYLES:
        raise ValueError(f"style must be one of {STYLES}, got {style!r}.")


def _cell_corners(A: np.ndarray) -> np.ndarray:
    """ Corners (n+1, m+1) of the cells centred on a structured 2D grid A (n, m), extrapolated at the edges. """
    A = np.asarray(A, float)
    if A.shape[0] > 1:
        A = np.vstack([2 * A[:1] - A[1:2], A, 2 * A[-1:] - A[-2:-1]])
    else:
        A = np.vstack([A, A, A])
    if A.shape[1] > 1:
        A = np.hstack([2 * A[:, :1] - A[:, 1:2], A, 2 * A[:, -1:] - A[:, -2:-1]])
    else:
        A = np.hstack([A, A, A])
    return 0.25 * (A[:-1, :-1] + A[1:, :-1] + A[:-1, 1:] + A[1:, 1:])


def _fill_mask(ax, x_grid, y_grid, mask, color, style='smooth', alpha=0.9, outline=False):
    """ Fills the region where mask is true, in the chosen style (2D axes). """
    _check_style(style)
    mask = np.asarray(mask, bool)
    if not mask.any():
        return
    if style == 'smooth':
        smoothed = gaussian_filter(mask.astype(float), sigma=1.0)
        ax.contourf(x_grid, y_grid, smoothed, levels=[0.5, 2.0], colors=[color], alpha=alpha)
        if outline:
            ax.contour(x_grid, y_grid, smoothed, levels=[0.5], colors=[color], linewidths=2.0)
    else:
        ax.pcolormesh(_cell_corners(x_grid), _cell_corners(y_grid), np.ma.masked_where(~mask, np.ones(mask.shape)),
                      cmap=mcolors.ListedColormap([color]), vmin=0, vmax=1, alpha=alpha, shading='flat',
                      edgecolors=color if outline else 'face', linewidth=0.3 if outline else 0)


def _fill_mask_3d(ax, x_grid, y_grid, mask, color, z_offset, style='smooth', alpha=0.9):
    """ Same as _fill_mask on a horizontal plane z = z_offset of a 3D axes. """
    _check_style(style)
    mask = np.asarray(mask, bool)
    if not mask.any():
        return
    if style == 'smooth':
        smoothed = gaussian_filter(mask.astype(float), sigma=1.0)
        ax.contourf(x_grid, y_grid, smoothed, levels=[0.5, 2.0], colors=[color], alpha=alpha,
                    zdir='z', offset=z_offset)
    else:
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection
        X, Y = _cell_corners(x_grid), _cell_corners(y_grid)
        quads = [[(X[i, j], Y[i, j], z_offset), (X[i + 1, j], Y[i + 1, j], z_offset),
                  (X[i + 1, j + 1], Y[i + 1, j + 1], z_offset), (X[i, j + 1], Y[i, j + 1], z_offset)]
                 for i, j in zip(*np.nonzero(mask))]
        ax.add_collection3d(Poly3DCollection(quads, facecolors=color, edgecolors=color, linewidths=0.2,
                                             alpha=alpha))


def plot_2d_printability_map(x_grid: np.ndarray, y_grid: np.ndarray,
                             defect_map: np.ndarray, defect_labels: Dict[int, str],
                             x_label: str = "Scanning Velocity (m/s)",
                             y_label: str = "Laser Power (W)",
                             title: str = "L-PBF Printability Map\nDeterministic Defect Boundaries",
                             save_path: Optional[str] = None, style: str = 'smooth'):
    """
    Renders the Printability Space Map as a 2D plot.
    style='smooth' fills Gaussian-smoothed masks (curved boundaries, no interpolation between integer
    categories); style='voxel' draws one flat cell per grid point.

    Args:
        x_grid:        2D array of values for the horizontal axis.
        y_grid:        2D array of values for the vertical axis.
        defect_map:    Integer defect label array with the same shape as x_grid/y_grid.
        defect_labels: Mapping of integer label → human-readable defect name.
        x_label:       Label for the horizontal axis.
        y_label:       Label for the vertical axis.
        save_path:     Optional file path to save the figure.
        style:         'smooth' or 'voxel' (see STYLES).
    """
    _check_style(style)
    fig, ax = plt.subplots(figsize=(10, 8))

    colors_dict = DEFECT_COLORS

    unique_ids = sorted(list(defect_labels.keys()))

    for uid in unique_ids:
        _fill_mask(ax, x_grid, y_grid, defect_map == uid, colors_dict.get(uid, '#333333'), style)

    ax.set_title(title, fontsize=16, fontweight='bold')
    ax.set_xlabel(x_label, fontsize=14)
    ax.set_ylabel(y_label, fontsize=14)

    # Custom Legend
    patches = [mpatches.Patch(color=colors_dict.get(uid, '#333333'), label=defect_labels[uid])
               for uid in unique_ids]
    ax.legend(handles=patches, loc='center left', bbox_to_anchor=(1.05, 0.5), framealpha=0.9)

    ax.set_box_aspect(1)
    
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    return fig, ax

def plot_individual_defects_map(x_grid: np.ndarray, y_grid: np.ndarray,
                                individual_maps: Dict[int, np.ndarray], defect_labels: Dict[int, str],
                                x_label: str = "Scanning Velocity (m/s)",
                                y_label: str = "Laser Power (W)",
                                save_path: Optional[str] = None, style: str = 'smooth'):
    """
    Renders an array of subplots where each subplot isolates and visualizes a single defect criterion.
    style: 'smooth' or 'voxel' (see STYLES).
    """
    _check_style(style)
    unique_ids = [uid for uid in defect_labels.keys() if uid != 0 and uid in individual_maps]
    unique_ids = sorted(unique_ids)
    n_defects = len(unique_ids)
    
    if n_defects == 0:
        raise ValueError("No defect criteria found.")
        
    cols = min(3, n_defects)
    rows = (n_defects + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 5.5, rows * 4.5))
    if n_defects == 1:
        axes = np.array([axes])
    axes = axes.flatten()
    
    colors_dict = {}
    for uid in unique_ids:
        lbl = defect_labels[uid].lower()
        if 'balling' in lbl:
            colors_dict[uid] = '#f6d746'
        elif 'lackoffusion' in lbl or 'lack of fusion' in lbl:
            colors_dict[uid] = '#e55c30'
        elif 'keyhole' in lbl:
            colors_dict[uid] = '#84206b'
        else:
            colors_dict[uid] = '#333333'
            
    for idx, uid in enumerate(unique_ids):
        ax = axes[idx]
        color = colors_dict.get(uid, '#333333')
        label = defect_labels.get(uid, f"Defect {uid}")
        
        defect_slice = individual_maps[uid]
        binary_mask = (defect_slice == uid).astype(float)
        
        if np.sum(binary_mask) > 0:
            _fill_mask(ax, x_grid, y_grid, binary_mask > 0, color, style)
        else:
            ax.text(0.5, 0.5, "No Defects Triggered", horizontalalignment='center', verticalalignment='center', transform=ax.transAxes, color='gray', fontsize=12)
            
        ax.set_title(label, fontsize=14, fontweight='bold')
        ax.set_xlabel(x_label, fontsize=12)
        ax.set_ylabel(y_label, fontsize=12)
        
    # Hide any unused subplots
    for idx in range(n_defects, len(axes)):
        axes[idx].set_visible(False)
        
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
    return fig, axes

def plot_3d_safe_zone_evolution(x_grid: np.ndarray, y_grid: np.ndarray, z_grid: np.ndarray, 
                                defect_map_3d: np.ndarray, z_var_name: str, 
                                defect_labels: Dict[int, str],
                                x_label: str = "Scanning Velocity (m/s)",
                                y_label: str = "Laser Power (W)",
                                save_path: Optional[str] = None, style: str = 'smooth'):
    """
    Plots a 3D deterministic map showing the evolution of the Safe Zone.
    Extracts 2D slices along the Z-axis. Base layer shows all defects, higher layers show only the safe zone.
    style: 'smooth' or 'voxel' (see STYLES).
    """
    _check_style(style)
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Formatting
    from .units import get_parameter_formatting
    z_name, z_unit, z_scale = get_parameter_formatting(z_var_name)
    z_label = f"{z_name} ({z_unit})" if z_unit else z_name

    colors_dict = {
        0: '#140b34', # Safe Zone
        1: '#f6d746', # Balling
        2: '#e55c30', # Lack of Fusion
        3: '#84206b'  # Keyhole
    }
    unique_ids = sorted(list(defect_labels.keys()))
    
    # Determine the unique Z slices (assuming z_grid varies along axis 2)
    z_unique = np.unique(z_grid)
    z_unique = sorted(z_unique)
    
    # Determine which axis z_grid varies along
    z_axis_idx = None
    for i in range(3):
        if z_grid.shape[i] > 1:
            slc = [0, 0, 0]
            slc[i] = slice(None)
            if len(np.unique(z_grid[tuple(slc)])) > 1:
                z_axis_idx = i
                break
                
    if z_axis_idx is None:
        raise ValueError("z_grid does not vary along any axis!")

    for idx, z_val in enumerate(z_unique):
        z_plot_offset = z_val * z_scale
        
        # Find index of z_val along z_axis_idx
        slc = [0, 0, 0]
        slc[z_axis_idx] = slice(None)
        z_array_1d = z_grid[tuple(slc)]
        slice_idx = np.where(z_array_1d == z_val)[0][0]
        
        # Extract 2D slice by taking along the Z axis
        x_slice = np.take(x_grid, slice_idx, axis=z_axis_idx)
        y_slice = np.take(y_grid, slice_idx, axis=z_axis_idx)
        defect_slice = np.take(defect_map_3d, slice_idx, axis=z_axis_idx)

        if idx == 0:
            # Base layer: plot all defects
            for uid in unique_ids:
                color = colors_dict.get(uid, '#333333')
                _fill_mask_3d(ax, x_slice, y_slice, defect_slice == uid, color, z_plot_offset, style)
        else:
            # Higher layers: plot safe zone only
            _fill_mask_3d(ax, x_slice, y_slice, defect_slice == 0, colors_dict[0], z_plot_offset, style,
                          alpha=0.35)

    ax.set_title(f"Safe Zone Evolution vs {z_label.split('(')[0]}", fontsize=14, pad=20)
    ax.set_xlabel(x_label, fontsize=12, labelpad=10)
    ax.set_ylabel(y_label, fontsize=12, labelpad=10)
    ax.set_zlabel(z_label, fontsize=12, labelpad=10)
    
    ax.set_zlim(z_unique[0] * z_scale, z_unique[-1] * z_scale * 1.05)
    
    patches = [mpatches.Patch(color=colors_dict.get(uid, '#333333'), label=defect_labels[uid]) for uid in unique_ids]
    ax.legend(handles=patches, loc='center left', bbox_to_anchor=(1.1, 0.5), framealpha=0.9)
    ax.view_init(elev=25, azim=-45)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
    return fig, ax

def plot_criterion_sweep_map(x_grid: np.ndarray, y_grid: np.ndarray,
                             sweep_maps: dict, criterion_name: str,
                             x_label: str = "Scanning Velocity (m/s)",
                             y_label: str = "Laser Power (W)",
                             save_path: str = None, style: str = 'smooth'):
    """
    Plots a stair-like parameter sweep map for a specific criterion evaluated across multiple thresholds.
    style: 'smooth' or 'voxel' (see STYLES).
    """
    _check_style(style)
    fig, ax = plt.subplots(figsize=(8, 8))
    
    thresholds = sorted(list(sweep_maps.keys()))
    
    # Use a colormap to generate sequential colors
    cmap = plt.cm.inferno
    colors = [cmap(i) for i in np.linspace(0.2, 0.9, len(thresholds))]
    
    for idx, th in enumerate(thresholds):
        single_map = sweep_maps[th]
        binary_mask = (single_map == 1).astype(float)
        
        # Only plot if there's an actual boundary to draw
        if np.sum(binary_mask) == 0:
            continue
            
        _fill_mask(ax, x_grid, y_grid, binary_mask > 0, colors[idx], style, alpha=0.6, outline=True)
        
    ax.set_box_aspect(1)
    ax.set_title(f"{criterion_name} Parameter Sweep", fontsize=16, fontweight='bold')
    ax.set_xlabel(x_label, fontsize=14)
    ax.set_ylabel(y_label, fontsize=14)
    
    import matplotlib.patches as mpatches
    patches = [mpatches.Patch(color=colors[idx], label=f"Threshold = {th}") for idx, th in enumerate(thresholds)]
    ax.legend(handles=patches, loc='center left', bbox_to_anchor=(1.05, 0.5), framealpha=0.9)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
    return fig, ax


def plot_value_map(x_grid, y_grid, values, threshold=None, title='', x_label='', y_label='', unit='',
                   save_path: Optional[str] = None, style: str = 'smooth'):
    """
    Map of a continuous value with the threshold drawn as a dashed line.
    style='smooth' → filled contours (25 levels); style='voxel' → one flat cell per grid point.
    """
    _check_style(style)
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    finite = np.isfinite(values)
    if not finite.any():
        raise ValueError("No finite values to plot (missing material data?).")
    if style == 'smooth':
        cf = ax.contourf(x_grid, y_grid, np.where(finite, values, np.nan), levels=25, cmap='inferno')
    else:
        cf = ax.pcolormesh(_cell_corners(x_grid), _cell_corners(y_grid), np.ma.masked_invalid(values),
                           cmap='inferno', shading='flat')
    fig.colorbar(cf, ax=ax).set_label(unit)
    if threshold is not None and np.nanmin(values) < threshold < np.nanmax(values):
        cs = ax.contour(x_grid, y_grid, values, levels=[threshold], colors='w', linewidths=1.5, linestyles='--')
        ax.clabel(cs, fmt=lambda v: f'threshold {v:g}', fontsize=8)
    ax.set_xlabel(x_label, fontsize=12)
    ax.set_ylabel(y_label, fontsize=12)
    ax.set_title(title, fontsize=14)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    return fig, ax
