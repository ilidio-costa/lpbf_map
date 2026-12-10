""" Plots for temperature-dependent Material properties. """
from typing import Optional

import numpy as np
import matplotlib.pyplot as plt

_LABELS = {
    'density': ('Density', 'kg/m³'),
    'specific_heat': ('Specific heat', 'J/(kg·K)'),
    'thermal_conductivity': ('Thermal conductivity', 'W/(m·K)'),
    'thermal_diffusivity': ('Thermal diffusivity', 'm²/s'),
    'absorptivity': ('Absorptivity', '–'),
    'electrical_resistivity': ('Electrical resistivity', 'Ω·m'),
}


def plot_temperature_tables(material, ambient_temperature=298.15, temperature_range=None,
                            save_path: Optional[str] = None):
    names = material.temperature_dependent_properties
    if not names:
        raise ValueError(f"{material.name} has no temperature-dependent properties.")
    Tm = float(np.max(material.melting_temperature))
    T0s = np.atleast_1d(np.asarray(ambient_temperature, dtype=float))
    lo, hi = temperature_range or (min(T0s.min(), min(getattr(material, n).bounds[0] for n in names)) - 50,
                                   max(Tm, max(getattr(material, n).bounds[1] for n in names)) + 50)
    T = np.linspace(lo, hi, 400)
    n = len(names)
    fig, axes = plt.subplots(1, n, figsize=(4.6 * n, 4.0), squeeze=False)
    colors = plt.cm.inferno(np.linspace(0.25, 0.75, len(T0s)))
    for ax, name in zip(axes[0], names):
        table = getattr(material, name)
        title, unit = _LABELS.get(name, (name, ''))
        ax.plot(T, table(T), color='0.2', lw=1.8)
        ax.plot(table.temperature, table.value, 'o', color='0.2', ms=4)
        ax.axvline(Tm, color='0.6', ls=':', lw=1)
        for T0, c in zip(T0s, colors):
            eff = float(material.effective_value(name, T0))
            ax.hlines(eff, T0, Tm, colors=[c], lw=1.6, linestyles='--',
                      label=f'effective, T₀ = {T0:.0f} K' if name == names[0] else None)
        ax.set_title(title, fontsize=12)
        ax.set_xlabel('Temperature (K)')
        ax.set_ylabel(unit)
        ax.grid(True, ls='--', alpha=0.4)
    fig.legend(loc='lower center', ncol=len(T0s), frameon=False)
    rule = material.property_evaluation
    fig.suptitle(f"{material.name} temperature-dependent properties (effective value: "
                 f"{'mean over [T₀, Tₘ]' if rule == 'mean' else rule})", fontsize=13)
    plt.tight_layout(rect=(0, 0.08, 1, 1))
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    return fig, axes
