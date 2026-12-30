"""Unit tests for toolbox.blockstructured.api.PlotPatchesOverFacesInPeanoBlockFormat"""

import peano4.api.datamodel
import toolbox.blockstructured.api
from peano4.api.solversteps.ActionSet import ActionSet

import pytest


@pytest.mark.parametrize("plot_cell_data", [True, False])
def test_face_events_plot_face_data(plot_cell_data):
    """! A face event knows the data of the face only """
    patch = peano4.api.datamodel.Patch((2, 4, 4), 2, "F")
    plotter = toolbox.blockstructured.api.PlotPatchesOverFacesInPeanoBlockFormat(
        "face", patch, "F", "description", "0.0", plot_cell_data=plot_cell_data
    )
    body = plotter.get_body_of_operation(ActionSet.OPERATION_TOUCH_FACE_FIRST_TIME)
    assert "fineGridFaceF.value" in body
    assert "fineGridCell" not in body
