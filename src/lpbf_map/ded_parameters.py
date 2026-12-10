"""
Process parameters for laser-beam directed energy deposition with blown powder (DED-LB/p, ISO/ASTM 52900).

DED differs from L-PBF in one structural way: the layer is not spread in advance. Material is added by a
powder stream, so track height and width are *outputs* of the model (they follow from the powder feed rate,
the catchment efficiency and the scan speed), and `layer_thickness` becomes an optional machine z-increment
that the predicted track height can be checked against.

`DEDProcessParameters` subclasses `ProcessParameters`, so everything that consumes process parameters
(MeltPool, PrintabilitySpace, plotting, get_point, ...) keeps working; the extra fields broadcast on the
same N-dimensional grid.
"""
import numpy as np
from dataclasses import dataclass
from typing import Union, Optional

from .parameters import ProcessParameters

Array = Union[float, np.ndarray]

_DED_FIELDS = ('powder_feed_rate', 'powder_spot_radius', 'particle_radius', 'particle_velocity',
               'interaction_length', 'particle_absorptivity', 'contact_angle')


@dataclass
class DEDProcessParameters(ProcessParameters):
    """
    Machine configuration for powder-fed laser DED (SI units; scalars or broadcastable arrays).

    Inherited:  laser_power [W], scan_speed [m/s], beam_radius [m] (1/e² radius of the beam at the substrate),
                hatch_spacing [m] (track offset), layer_thickness [m] (optional z-increment),
                ambient_temperature [K] (substrate / preheat temperature), wavelength [m].
    DED-specific:
        powder_feed_rate       ṁ    [kg/s]  total powder mass flow leaving the nozzle (required)
        powder_spot_radius     r_s  [m]     1/e² radius of the (Gaussian) powder stream at the substrate.
                                            Defaults to the beam radius (beam matched to the powder focus).
        particle_radius        r_p  [m]     mean powder particle radius (default 37.5 µm, i.e. a 45–106 µm cut)
        particle_velocity      v_p  [m/s]   particle speed in the stream (default 3 m/s)
        interaction_length     L    [m]     path the powder travels through the beam before the substrate.
                                            None (default) switches beam attenuation by the powder off.
        particle_absorptivity  A_p  [-]     absorptivity of a flying particle; None → material absorptivity.
        contact_angle          θ    [deg]   angle at which the liquid bead meets the substrate. Only used by
                                            DEDMeltPool(bead_width_model='wetting'); one number per alloy /
                                            substrate pair, measurable on a single cross-section.
    """
    powder_feed_rate: Optional[Array] = None
    powder_spot_radius: Optional[Array] = None
    particle_radius: Array = 37.5e-6
    particle_velocity: Array = 3.0
    interaction_length: Optional[Array] = None
    particle_absorptivity: Optional[Array] = None
    contact_angle: Optional[Array] = None

    def __post_init__(self):
        super().__post_init__()
        if self.powder_feed_rate is None:
            raise ValueError("DEDProcessParameters needs powder_feed_rate [kg/s].")
        if self.powder_spot_radius is None:
            self.powder_spot_radius = self.beam_radius
        for name in _DED_FIELDS:
            val = getattr(self, name)
            if val is not None:
                setattr(self, name, np.asarray(val, dtype=float))

        if np.any(self.powder_feed_rate < 0):
            raise ValueError("Powder feed rate must be non-negative.")
        for name in ('powder_spot_radius', 'particle_radius', 'particle_velocity'):
            if np.any(getattr(self, name) <= 0):
                raise ValueError(f"{name.replace('_', ' ').capitalize()} must be strictly positive.")
        if self.interaction_length is not None and np.any(self.interaction_length < 0):
            raise ValueError("Interaction length must be non-negative.")
        if self.contact_angle is not None and np.any((self.contact_angle <= 0) | (self.contact_angle >= 180)):
            raise ValueError("Contact angle must lie in (0, 180) degrees.")
        if self.particle_absorptivity is not None and np.any((self.particle_absorptivity < 0) |
                                                             (self.particle_absorptivity > 1)):
            raise ValueError("Particle absorptivity must lie in [0, 1].")

        arrays = [np.empty(self.shape)] + [getattr(self, n) for n in _DED_FIELDS if getattr(self, n) is not None]
        try:
            self.shape = np.broadcast_shapes(*[a.shape for a in arrays])
        except ValueError as e:
            raise ValueError(f"DED parameters cannot be broadcast to a single N-dimensional grid: {e}")

    # ------------------------------------------------------------------ derived quantities
    @property
    def mass_per_length(self) -> np.ndarray:
        """ Powder fed per unit track length ṁ / v [kg/m]. """
        return self.powder_feed_rate / self.scan_speed

    @property
    def specific_energy(self) -> np.ndarray:
        """ Laser energy per unit powder mass P / ṁ [J/kg] (∞ where no powder is fed). """
        with np.errstate(divide='ignore'):
            return self.laser_power / self.powder_feed_rate

    def powder_optical_depth(self, powder_density: Array) -> np.ndarray:
        """
        Optical depth of the powder stream (Beer–Lambert with the geometric cross-section σ = π r_p² and
        particle number density n = ṁ / (m_p · v_p · π r_s²)):

            τ = n σ L = 3 ṁ L / (4 ρ r_p v_p π r_s²)

        The transmitted fraction of the beam is exp(−τ). Zero when interaction_length is None.
        """
        if self.interaction_length is None:
            return np.zeros(self.shape)
        return 3.0 * self.powder_feed_rate * self.interaction_length / (
            4.0 * np.asarray(powder_density) * self.particle_radius * self.particle_velocity
            * np.pi * self.powder_spot_radius ** 2)

    def get_point(self, index_tuple: tuple) -> "DEDProcessParameters":
        def _get(arr):
            if arr is None:
                return None
            arr = np.asarray(arr)
            if arr.ndim == 0:
                return float(arr)
            return float(np.broadcast_to(arr, self.shape)[index_tuple])

        base = {k: _get(getattr(self, k)) for k in ('laser_power', 'scan_speed', 'beam_radius', 'hatch_spacing',
                                                     'layer_thickness', 'ambient_temperature', 'wavelength')}
        return DEDProcessParameters(**base, **{k: _get(getattr(self, k)) for k in _DED_FIELDS})

    def to_lpbf(self, laser_power: Optional[Array] = None) -> ProcessParameters:
        """ Plain ProcessParameters with the same beam/scan settings (optionally another power). """
        return ProcessParameters(laser_power=self.laser_power if laser_power is None else laser_power,
                                 scan_speed=self.scan_speed, beam_radius=self.beam_radius,
                                 hatch_spacing=self.hatch_spacing, layer_thickness=self.layer_thickness,
                                 ambient_temperature=self.ambient_temperature, wavelength=self.wavelength)
