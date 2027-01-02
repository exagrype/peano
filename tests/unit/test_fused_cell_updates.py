"""!Fused loop body of the Finite Volume cell update and the CUDA kernel generator."""

import types

import pytest

import exahype2.api
import exahype2.api.dslhype2.cuda as cuda
from exahype2.api.fv.actionsets import UpdateCellStatelessTasks
import peano4.api
import peano4.api.taskgraph


def _update_task(tmp_path, fused_kernel):
    solver = exahype2.api.Solver("Probe", 2)
    solver.add_pde_term(
        exahype2.api.Flux(implementation="F[0] = Q[0]; F[1] = Q[1];", stateless=True)
    )
    solver.add_pde_term(
        exahype2.api.MaxEigenvalue(implementation="*lambdaMax = 1.0;", stateless=True)
    )
    scheme = exahype2.api.fv.RusanovWithExplicitEuler(solver, 9)
    solver.numerical_scheme = scheme
    kernel = exahype2.api.construct_kernel_configuration_case(stateless=True)
    configurations = {exahype2.api.KernelFusion.SingleTask: [kernel]}
    if fused_kernel:
        configurations[exahype2.api.KernelFusion.StatelessTasks] = [kernel]
    scheme._generator = exahype2.api.fv.RusanovWithExplicitEulerGenerator(
        solver, configurations
    )
    exahype2_project = types.SimpleNamespace(
        periodic_BC=[True, True, True], _dimensions=2
    )
    peano_project = peano4.api.Project(["probe"], "probe", str(tmp_path))
    graph = peano4.api.taskgraph.Graph()
    scheme.construct_output(exahype2_project, peano_project, graph)
    [update] = [task for task in graph.tasks if task.name == "Probe_Update cell"]
    return update


def test_update_has_no_fused_body_without_a_fused_kernel(tmp_path):
    assert _update_task(tmp_path, fused_kernel=False).fused_touch_first_time is None


def test_the_stateless_tasks_kernel_of_the_user_processes_the_set(tmp_path):
    fused = _update_task(tmp_path, fused_kernel=True).fused_touch_first_time
    assert "ProbeQ" in fused.get_argument_initialisation()
    # Once for the set, once for the single task
    assert fused.get_code().count("timeStepWithRusanov") == 2


@pytest.mark.parametrize("needs_device", [True, False])
def test_single_task_kernel_takes_over_where_the_fused_one_cannot(needs_device):
    solver = exahype2.api.Solver("Probe", 2)
    solver.numerical_scheme = exahype2.api.fv.RusanovWithExplicitEuler(solver, 9)
    code = UpdateCellStatelessTasks(
        solver,
        stateless_tasks_kernel_call="statelessTasksKernel(patchData);",
        single_task_kernel_call="singleTaskKernel(patchData);",
        stateless_tasks_kernel_needs_device=needs_device,
    ).get_code()
    fused_branch, single_branch = code.split("} else {")
    assert "patchData(static_cast<int>(arguments.size()))" in fused_branch
    assert "statelessTasksKernel" in fused_branch
    assert "arguments.size() > 1" in fused_branch
    assert ("targetDevice >= 0" in fused_branch) == needs_device
    assert "patchData(1)" in single_branch
    assert "singleTaskKernel" in single_branch


_KERNEL = """define ptx_kernel void @peanoBatchKernel(ptr %0) {
  call void asm sideeffect "// PEANO_SCRATCH $0", "l"(ptr %25) #8
  %69 = tail call dereferenceable_or_null(792) ptr @malloc(i64 792)
  %70 = call ptr @malloc(i64 8)
  tail call void @free(ptr %69)
  call void @free(ptr %70)
  ret void
}"""


def test_temporaries_go_into_local_memory(monkeypatch):
    monkeypatch.delenv("PEANO_CUDA_TEMPORARIES", raising=False)
    ir, scratch_per_patch, local_memory = cuda._replace_heap_allocations(_KERNEL)
    assert (scratch_per_patch, local_memory) == (0, 800 + 16)
    assert "@malloc" not in ir and "@free" not in ir
    lines = ir.split("\n")
    # Static allocas have to be in the entry block
    assert lines[1] == "  %peano.temporary0 = alloca [800 x i8], align 16"
    assert lines[2] == "  %peano.temporary1 = alloca [16 x i8], align 16"
    assert "  %70 = getelementptr i8, ptr %peano.temporary1, i64 0" in lines


def test_temporaries_can_go_into_global_scratch_memory(monkeypatch):
    monkeypatch.setenv("PEANO_CUDA_TEMPORARIES", "global")
    ir, scratch_per_patch, local_memory = cuda._replace_heap_allocations(_KERNEL)
    assert (scratch_per_patch, local_memory) == (800 + 16, 0)
    assert "@malloc" not in ir and "alloca" not in ir
    assert "  %70 = getelementptr i8, ptr %25, i64 800" in ir


def test_allocations_of_unknown_size_are_rejected():
    with pytest.raises(AssertionError):
        cuda._replace_heap_allocations(
            _KERNEL.replace("@malloc(i64 8)", "@malloc(i64 %n)")
        )
