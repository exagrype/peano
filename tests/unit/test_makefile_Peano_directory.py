# This file is part of the Peano project. For conditions of distribution and
# use, please see the copyright notice at www.peano-framework.org
"""!

Where peano4.api.output.Makefile searches for a Peano installation

"""

import pytest

import peano4.api.output


@pytest.fixture(autouse=True)
def clear_environment(monkeypatch):
    monkeypatch.delenv("PEANO_SRC_ROOT_DIR", raising=False)
    monkeypatch.delenv("PEANO_CMAKE_BUILD_DIR", raising=False)


def _create_Autotools_installation(directory, compiler):
    (directory / "src" / "peano4").mkdir(parents=True)
    (directory / "config.log").write_text("  $ ./configure\n")
    (directory / "src" / "Makefile").write_text(f"CXX = {compiler}\n")


def _create_CMake_installation(directory):
    (directory / "src" / "peano4").mkdir(parents=True)
    (directory / "build").mkdir()
    (directory / "build" / "PeanoTargets.cmake").write_text("")
    (directory / "build" / "CMakeCache.txt").write_text(
        "CMAKE_CXX_COMPILER:FILEPATH=cmake-compiler\n"
    )


def _parse(directory, output_directory):
    makefile = peano4.api.output.Makefile()
    makefile.parse_configure_script_outcome(directory, output_directory)
    return makefile.d


@pytest.fixture
def layout(tmp_path, monkeypatch):
    """!

    The path ../peano points to tmp_path/output/peano from the output directory
    tmp_path/output/run, and to tmp_path/call/peano from the working directory
    tmp_path/call/here.

    """
    (tmp_path / "output").mkdir()
    (tmp_path / "call" / "here").mkdir(parents=True)
    monkeypatch.chdir(tmp_path / "call" / "here")
    return tmp_path


def test_output_directory_comes_first(layout):
    _create_Autotools_installation(layout / "output" / "peano", "output-compiler")
    _create_Autotools_installation(layout / "call" / "peano", "call-compiler")
    d = _parse("../peano", str(layout / "output" / "run"))
    assert d["CONFIGUREPATH"] == "../peano"
    assert d["CXX"] == "output-compiler"


def test_fall_back_to_working_directory(layout):
    _create_Autotools_installation(layout / "call" / "peano", "call-compiler")
    d = _parse("../peano", str(layout / "output" / "run"))
    assert d["CONFIGUREPATH"] == str((layout / "call" / "peano").resolve())
    assert d["CXX"] == "call-compiler"


def test_unconfigured_installation_is_skipped(layout):
    (layout / "output" / "peano" / "src" / "peano4").mkdir(parents=True)
    _create_Autotools_installation(layout / "call" / "peano", "call-compiler")
    assert _parse("../peano", str(layout / "output" / "run"))["CXX"] == "call-compiler"


def test_absolute_path(layout):
    _create_Autotools_installation(layout / "elsewhere", "absolute-compiler")
    d = _parse(str(layout / "elsewhere"), str(layout / "output" / "run"))
    assert d["CONFIGUREPATH"] == str(layout / "elsewhere")
    assert d["CXX"] == "absolute-compiler"


def test_no_installation_names_both_locations(layout):
    with pytest.raises(Exception) as error:
        _parse("../peano", str(layout / "output" / "run"))
    assert str((layout / "output" / "peano").resolve()) in str(error.value)
    assert str((layout / "call" / "peano").resolve()) in str(error.value)


@pytest.mark.parametrize("location", ["output", "call"])
def test_CMake_build_directory_is_relative_to_output_directory(layout, location):
    _create_CMake_installation(layout / location / "peano")
    d = _parse("../peano", str(layout / "output" / "run"))
    expected_root = (
        "../peano"
        if location == "output"
        else str((layout / "call" / "peano").resolve())
    )
    assert d["CMAKE_BUILD_DIR"] == expected_root + "/build"
    assert d["CXX"] == "cmake-compiler"


def test_environment_variables_follow_the_same_search_order(layout, monkeypatch):
    _create_CMake_installation(layout / "call" / "peano")
    monkeypatch.setenv("PEANO_SRC_ROOT_DIR", "../peano")
    monkeypatch.setenv("PEANO_CMAKE_BUILD_DIR", "../peano/build")
    d = _parse("does-not-exist", str(layout / "output" / "run"))
    assert d["CONFIGUREPATH"] == str((layout / "call" / "peano").resolve())
    assert d["CMAKE_BUILD_DIR"] == str((layout / "call" / "peano" / "build").resolve())
    assert d["CXX"] == "cmake-compiler"
