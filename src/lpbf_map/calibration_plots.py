""" Parity plot of measured vs predicted melt-pool dimensions before and after calibration. """
from typing import Optional

import numpy as np
import matplotlib.pyplot as plt


def plot_parity(calibrator, result, gp=None, design_space=None, save_path: Optional[str] = None):
    data = calibrator.data
    nominal = {k: calibrator.priors[k][0] for k in calibrator.names}
    before = dict(zip(('width', 'depth'), calibrator.predict(nominal)))
    after = dict(zip(('width', 'depth'), calibrator.predict(result.map_estimate)))
    if gp is not None and design_space is not None:
        from .calibration import _unit_coords
        mu, _ = gp.predict(_unit_coords(design_space, data.values))
        after[gp.target] = after[gp.target] * np.exp(mu)
    targets = data.targets
    fig, axes = plt.subplots(1, len(targets), figsize=(5.2 * len(targets), 4.8))
    axes = np.atleast_1d(axes)
    for ax, t in zip(axes, targets):
        y = data.values[t] * 1e6
        lim = [0.8 * min(y.min(), before[t].min() * 1e6), 1.2 * max(y.max(), before[t].max() * 1e6)]
        ax.plot(lim, lim, color='0.6', lw=1, ls='--')
        ax.scatter(y, before[t] * 1e6, s=30, color=plt.cm.inferno(0.75), label='Nominal model')
        lab = 'Calibrated' + (' + GP' if gp is not None and t == getattr(gp, 'target', None) else '')
        ax.scatter(y, after[t] * 1e6, s=30, color=plt.cm.inferno(0.25), label=lab)
        ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect('equal')
        ax.set_xlabel(f'Measured {t} (µm)'); ax.set_ylabel(f'Predicted {t} (µm)')
        ax.grid(True, ls='--', alpha=0.4); ax.legend(frameon=False)
    fig.suptitle(f'{calibrator.material.name} melt-pool calibration', fontsize=14)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    return fig, axes
