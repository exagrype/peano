"""The generated kernels which copy between patches and face overlaps
(toolbox.blockstructured.api.PatchKernels), and how the action sets which use
them declare them."""

import re
import types

import pytest

import peano4.api.datamodel
import peano4.api.output
import peano4.api.solversteps
from peano4.api.taskgraph.compiler.SpawnCellTaskActionSet import SpawnCellTaskActionSet
from peano4.api.taskgraph.compiler.SpawnCellTaskWithPersistentGPUDataActionSet import (
    SpawnCellTaskWithPersistentGPUDataActionSet,
)
from peano4.api.taskgraph.compiler.SpawnTaskActionSet import SpawnTaskActionSet
import toolbox.blockstructured.api
from toolbox.blockstructured.api.PatchKernels import PatchKernel

ActionSet = peano4.api.solversteps.ActionSet

UNKNOWNS = 5
PATCH_SIZE = 6


def _patch(name, unknowns=UNKNOWNS):
    return peano4.api.datamodel.Patch((PATCH_SIZE,) * 3, unknowns, name)


def _overlap(name, unknowns=UNKNOWNS):
    return peano4.api.datamodel.Patch((2, PATCH_SIZE, PATCH_SIZE), unknowns, name)


def _reconstruct(unknowns=UNKNOWNS, name="Q"):
    return toolbox.blockstructured.api.ReconstructPatchWithHalo(
        _patch(name, unknowns),
        _overlap(name + "Face", unknowns),
        peano4.api.datamodel.Patch((PATCH_SIZE + 2,) * 3, unknowns, name + "Halo"),
    )


def _project(unknowns=UNKNOWNS, name="Q"):
    return toolbox.blockstructured.api.ProjectPatchOntoFaces(
        _patch(name, unknowns), _overlap(name + "Face", unknowns), "true", ""
    )


def _operation(action_set):
    if isinstance(action_set, toolbox.blockstructured.api.ProjectPatchOntoFaces):
        return ActionSet.OPERATION_TOUCH_CELL_LAST_TIME
    return ActionSet.OPERATION_TOUCH_CELL_FIRST_TIME


def _kernels(output):
    return [a for a in output.artefacts if isinstance(a, PatchKernel)]


def test_data_of_one_shape_share_a_kernel():
    output = peano4.api.output.Output()
    for action_set in [
        _project(name="Q"),
        _project(name="P"),
        _project(unknowns=3, name="Auxiliary"),
        _reconstruct(name="Q"),
    ]:
        action_set.construct_kernels(output)

    assert [k.name for k in _kernels(output)] == [
        PatchKernel(PatchKernel.PROJECT, UNKNOWNS, PATCH_SIZE, 1).name,
        PatchKernel(PatchKernel.PROJECT, 3, PATCH_SIZE, 1).name,
        PatchKernel(PatchKernel.RECONSTRUCT, UNKNOWNS, PATCH_SIZE, 1).name,
    ]
    assert output.makefile.generated_cppfiles == [
        k.implementation for k in _kernels(output)
    ]


@pytest.mark.parametrize("create", [_reconstruct, _project])
def test_action_set_calls_the_kernels_which_it_declares(create, tmp_path):
    action_set = create()
    output = peano4.api.output.Output()
    action_set.construct_kernels(output)
    (kernel,) = _kernels(output)
    kernel.generate(None, str(tmp_path))

    header = (tmp_path / kernel.header).read_text()
    body = action_set.get_body_of_operation(_operation(action_set))
    assert f'#include "{kernel.header}"' in action_set.get_includes()
    for dimensions in [2, 3]:
        assert f"void {kernel.function_name(dimensions)}(double*" in header
        assert kernel.call_name(dimensions) + "(" in body


def test_generating_twice_does_not_duplicate_the_kernels(tmp_path):
    kernel = PatchKernel(PatchKernel.PROJECT, UNKNOWNS, PATCH_SIZE, 1)
    files = [tmp_path / kernel.header, tmp_path / kernel.implementation]
    kernel.generate(None, str(tmp_path))
    first = [file.read_text() for file in files]
    kernel.generate(None, str(tmp_path))
    assert [file.read_text() for file in files] == first


@pytest.mark.parametrize("persistent", [False, True])
@pytest.mark.parametrize("create", [_reconstruct, _project])
def test_accelerator_version_only_for_persistent_gpu_data(create, persistent, tmp_path):
    action_set = create()
    action_set.persistent_gpu_data_enabled = persistent
    output = peano4.api.output.Output()
    action_set.construct_kernels(output)
    (kernel,) = _kernels(output)
    kernel.generate(None, str(tmp_path))

    assert ("int deviceNumber" in (tmp_path / kernel.header).read_text()) == persistent


@pytest.mark.parametrize("persistent", [False, True])
@pytest.mark.parametrize("create", [_reconstruct, _project])
def test_action_sets_do_not_use_new_and_delete(create, persistent):
    action_set = create()
    action_set.persistent_gpu_data_enabled = persistent
    body = action_set.get_body_of_operation(_operation(action_set))
    code = re.sub(r"//.*", "", body)
    assert not re.search(r"\b(new|delete)\b", code)


def test_functor_runs_on_the_reconstructed_patch():
    functor = "newQ[0] = oldQWithHalo[0];"
    action_set = toolbox.blockstructured.api.ReconstructPatchAndApplyFunctor(
        _patch("Q"),
        _overlap("QFace"),
        peano4.api.datamodel.Patch((PATCH_SIZE + 2,) * 3, UNKNOWNS, "QHalo"),
        functor,
    )
    body = action_set.get_body_of_operation(ActionSet.OPERATION_TOUCH_CELL_FIRST_TIME)
    kernel = PatchKernel(PatchKernel.RECONSTRUCT, UNKNOWNS, PATCH_SIZE, 1)
    assert body.index(kernel.call_name(3)) < body.index(functor)


@pytest.mark.parametrize(
    "wrapper",
    [
        SpawnTaskActionSet,
        SpawnCellTaskActionSet,
        SpawnCellTaskWithPersistentGPUDataActionSet,
    ],
)
def test_wrapping_action_sets_forward_the_kernels(wrapper):
    output = peano4.api.output.Output()
    wrapper.construct_kernels(types.SimpleNamespace(action_set=_project()), output)
    assert len(_kernels(output)) == 1
