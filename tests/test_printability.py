import pytest
import numpy as np
from lpbf_map.materials import Material
from lpbf_map.parameters import ProcessParameters
from lpbf_map.printability import PrintabilitySpace
from lpbf_map.defects.base import DefectSuite
from lpbf_map.meltpool import MeltPool
import os

def test_printability_space_orchestration():
    mat = Material.from_library("Ti64")
    
    # 3x3 Grid
    P_grid, v_grid = np.meshgrid([100, 200, 300], [0.5, 1.0, 1.5])
    
    params = ProcessParameters(
        laser_power=P_grid,
        scan_speed=v_grid,
        beam_radius=50e-6
    )
    
    space = PrintabilitySpace(MeltPool(mat, params), DefectSuite())
    
    # By default, without plugins, evaluate() should just fill the defect map with 0s (Safe)
    space.evaluate()
    assert np.all(space.defect_map == 0)
    assert space.defect_map.shape == (3, 3)

def test_printability_space_with_criterion():
    """ Replaces the old add_defect_plugin(1, "ball01", ...) test: ball01 = BallingPlateauRayleighCriterion. """
    from lpbf_map.defects import BallingPlateauRayleighCriterion
    mat = Material.from_library("Ti64")
    P_grid, v_grid = np.meshgrid([100, 200, 300], [0.5, 1.0, 1.5])
    params = ProcessParameters(laser_power=P_grid, scan_speed=v_grid, beam_radius=50e-6)
    suite = DefectSuite()
    suite.add(1, BallingPlateauRayleighCriterion())
    space = PrintabilitySpace(MeltPool(mat, params), suite)
    space.evaluate()
    assert set(np.unique(space.defect_map)) <= {0, 1}
    assert space.defect_labels[1] == "BallingPlateauRayleigh"


def test_plotting_bridge(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    from lpbf_map.defects import BallingPlateauRayleighCriterion
    mat = Material.from_library("Ti64")
    P_grid, v_grid = np.meshgrid([100, 200, 300], [0.5, 1.0, 1.5])
    params = ProcessParameters(laser_power=P_grid, scan_speed=v_grid, beam_radius=50e-6)
    suite = DefectSuite()
    suite.add(1, BallingPlateauRayleighCriterion())
    space = PrintabilitySpace(MeltPool(mat, params), suite)
    space.evaluate()
    save_file = os.path.join(tmp_path, "test_plot.png")
    space.plot_2d('scan_speed', 'laser_power', save_path=save_file)
    assert os.path.exists(save_file)
