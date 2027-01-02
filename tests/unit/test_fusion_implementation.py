# This file is part of the Peano project. For conditions of distribution and
# use, please see the copyright notice at www.peano-framework.org
import os
import re

import pytest

import exahype2.api
import peano4.api

PEANO_ROOT = os.path.join(os.path.dirname(__file__), "..", "..")


def _generate_main(project, tmp_path, monkeypatch):
    # The artefacts are written relative to the current directory
    monkeypatch.chdir(tmp_path)
    project.main.construct_output(project.output, "Main")
    for artefact in project.output.artefacts:
        artefact.generate(peano4.api.output.Overwrite.Default, str(tmp_path))
    return (tmp_path / "Main.cpp").read_text()


def _exahype2_project():
    return exahype2.api.Project(["tests"], "test", executable="test")


def test_members_match_the_cpp_enumeration():
    with open(
        os.path.join(
            PEANO_ROOT, "src", "tarch", "multicore", "orchestration", "Strategy.h"
        )
    ) as header:
        body = (
            header.read().split("enum class FusionImplementation {")[1].split("};")[0]
        )
    body = re.sub(r"/\*.*?\*/", "", body, flags=re.DOTALL)
    assert re.findall(r"\w+", body) == [
        member.name for member in peano4.api.FusionImplementation
    ]


def test_peano4_main_does_not_touch_the_orchestration_by_default(tmp_path, monkeypatch):
    main = _generate_main(
        peano4.api.Project(["tests"], "test", str(tmp_path)), tmp_path, monkeypatch
    )
    assert "setOrchestration" not in main
    assert "orchestration/Strategy.h" not in main


def test_peano4_main_sets_the_fusion_implementation(tmp_path, monkeypatch):
    project = peano4.api.Project(["tests"], "test", str(tmp_path))
    project.fusion_implementation = peano4.api.FusionImplementation.LazyEvaluation
    main = _generate_main(project, tmp_path, monkeypatch)
    assert '#include "tarch/multicore/orchestration/Strategy.h"' in main
    assert (
        "tarch::multicore::setOrchestration(::tarch::multicore::orchestration::createDefaultStrategy("
        "::tarch::multicore::orchestration::FusionImplementation::LazyEvaluation));"
    ) in main


def test_exahype2_orchestration_follows_the_fusion_implementation():
    project = _exahype2_project()
    assert (
        project.multicore_orchestration_expression
        == "tarch::multicore::orchestration::createDefaultStrategy()"
    )
    project.fusion_implementation = peano4.api.FusionImplementation.TimedExecution
    assert project.multicore_orchestration_expression.endswith(
        "FusionImplementation::TimedExecution)"
    )


def test_exahype2_rejects_two_orchestrations():
    project = _exahype2_project()
    project.set_multicore_orchestration("new MyOrchestration()")
    project.fusion_implementation = peano4.api.FusionImplementation.LazyEvaluation
    with pytest.raises(ValueError):
        project.multicore_orchestration_expression


@pytest.mark.parametrize("value", ["LazyEvaluation", 2])
def test_only_members_are_accepted(value, tmp_path):
    with pytest.raises(TypeError):
        _exahype2_project().fusion_implementation = value
    with pytest.raises(TypeError):
        peano4.api.Project(["tests"], "test", str(tmp_path)).fusion_implementation = (
            value
        )


def test_peano4_main_sets_the_limit(tmp_path, monkeypatch):
    project = peano4.api.Project(["tests"], "test", str(tmp_path))
    project.max_number_of_held_back_tasks = 1000
    main = _generate_main(project, tmp_path, monkeypatch)
    assert (
        "tarch::multicore::setOrchestration(::tarch::multicore::orchestration::createDefaultStrategy(1000));"
    ) in main


def test_exahype2_orchestration_follows_the_limit():
    project = _exahype2_project()
    assert project.max_number_of_held_back_tasks is None
    project.max_number_of_held_back_tasks = 1000
    assert project.multicore_orchestration_expression.endswith(
        "createDefaultStrategy(1000)"
    )
    project.fusion_implementation = peano4.api.FusionImplementation.LazyEvaluation
    assert project.multicore_orchestration_expression.endswith(
        "FusionImplementation::LazyEvaluation, 1000)"
    )


@pytest.mark.parametrize("value", [0, -1, 2**31, 1.5, "1000", True])
def test_limit_has_to_be_a_positive_int(value):
    with pytest.raises((TypeError, ValueError)):
        _exahype2_project().max_number_of_held_back_tasks = value
