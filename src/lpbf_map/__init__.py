"""
L-PBF Printability Space
A predictive analytical modeling library for L-PBF processing maps.
"""

try:
    from importlib.metadata import version as _version
    __version__ = _version("lpbf-map")
except Exception:  # not installed (e.g. running from a source checkout)
    __version__ = "2.0.1"

from .materials import Material, TemperatureTable
from .parameters import ProcessParameters
from .meltpool import MeltPool
from .printability import PrintabilitySpace
from .heat_accumulation import ScanStrategy, ThermalHistory
from .design import DesignSpace, CandidateSet, DesignTable
from .calibration import MeasurementSet, MeltPoolCalibrator, CalibrationResult, GaussianProcess, next_experiments
from .ded_parameters import DEDProcessParameters
from .ded_meltpool import DEDMeltPool
from .ded_calibration import DEDCalibrator
from .units import PARAMETER_UNITS, format_parameter_label, get_parameter_formatting
