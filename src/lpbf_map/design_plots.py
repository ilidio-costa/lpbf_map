""" Plot a DesignTable: candidates coloured by predicted class, selected runs numbered on top. """
from typing import Optional

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from .printability_plots import DEFECT_COLORS
from .units import get_parameter_formatting


def plot_design(design, x_axis: str, y_axis: str, save_path: Optional[str] = None):
    c = design.candidates
    xn, xu, xs = get_parameter_formatting(x_axis)
    yn, yu, ys = get_parameter_formatting(y_axis)
    x, y = c.values[x_axis] * xs, c.values[y_axis] * ys
    fig, ax = plt.subplots(figsize=(8, 6))
    present = sorted(set(c.defect.tolist()))
    for uid in present:
        m = c.defect == uid
        safe = uid == 0
        ax.scatter(x[m], y[m], s=26 if safe else 12, color=DEFECT_COLORS.get(uid, '#9e9e9e'),
                   alpha=0.95 if safe else 0.4, edgecolors='none', zorder=2 if safe else 1)
    sel = design.selected
    ax.scatter(x[sel], y[sel], s=90, facecolor='white', edgecolor='k', linewidth=1.3, zorder=3)
    for k, i in enumerate(sel, start=1):
        ax.annotate(str(k), (x[i], y[i]), fontsize=7, ha='center', va='center', zorder=4)
    handles = [mpatches.Patch(color=DEFECT_COLORS.get(u, '#9e9e9e'), label=c.defect_labels.get(u, str(u)))
               for u in present]
    handles.append(plt.Line2D([], [], marker='o', ls='', markerfacecolor='white', markeredgecolor='k',
                              markersize=9, label=f'Selected runs ({len(sel)})'))
    ax.legend(handles=handles, loc='center left', bbox_to_anchor=(1.02, 0.5), frameon=False)
    ax.set_xlabel(f'{xn} ({xu})' if xu else xn, fontsize=12)
    ax.set_ylabel(f'{yn} ({yu})' if yu else yn, fontsize=12)
    others = [n for n in c.names if n not in (x_axis, y_axis)]
    sub = f"\nprojection; also varied: {', '.join(o.replace('_', ' ') for o in others)}" if others else ''
    ax.set_title(f'Design of experiments{sub}', fontsize=13)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    return fig, ax
