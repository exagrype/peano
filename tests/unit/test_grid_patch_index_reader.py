"""Unit tests for the offline load balancing's reader of patch index files (@ref toolbox.loadbalancing.api.input.GridPatchFileReader.GridPatchIndexFileReader)."""

import pytest

import toolbox.loadbalancing.api.input.GridPatchFileReader as GridPatchFileReader


def _patch_file(path, patches):
    """! Text patch file of 2d patches, given as (offset, size) tuples"""
    lines = [
        "# Peano patch file ",
        "# Version 0.2 ",
        "format ASCII",
        "dimensions 2",
        'begin cell-metadata "cell-marker"',
        "  number-of-unknowns 1",
        "  number-of-dofs-per-axis 1",
        "  description is-refined",
        "end cell-metadata",
    ]
    for offset, size in patches:
        lines += [
            "begin patch",
            "  offset %e %e" % offset,
            "  size %e %e" % size,
            '  begin cell-values "cell-marker"',
            "     0",
            "  end cell-values",
            "end patch",
        ]
    path.write_text("\n".join(lines) + "\n")


def _coarse_cells():
    """! The 3x3 cells of the domain [-0.5,0.5]^2"""
    h = 1.0 / 3.0
    return [((-0.5 + i * h, -0.5 + j * h), (h, h)) for i in range(3) for j in range(3)]


def _fine_cells(first_x, first_y):
    """! The 3x3 fine cells within the coarse cell whose lower left corner is (first_x, first_y)"""
    h = 1.0 / 9.0
    return [
        ((first_x + i * h, first_y + j * h), (h, h)) for i in range(3) for j in range(3)
    ]


@pytest.fixture
def index_file(tmp_path):
    """! Index with two snapshots: a regular one with one file, and a refined one with two files"""
    _patch_file(
        tmp_path / "mesh-0.peano-patch-file", _coarse_cells() + _fine_cells(-0.5, -0.5)
    )
    _patch_file(
        tmp_path / "mesh-1.peano-patch-file", _coarse_cells() + _fine_cells(-0.5, -0.5)
    )
    _patch_file(
        tmp_path / "mesh-2.peano-patch-file",
        _coarse_cells() + _fine_cells(0.5 - 1.0 / 3.0, 0.5 - 1.0 / 3.0),
    )
    index = tmp_path / "mesh.peano-patch-file"
    index.write_text(
        "# Peano patch file \nformat ASCII\n\n"
        'begin dataset\n  timestamp  0.0\n  include "mesh-0.peano-patch-file"\nend dataset\n'
        'begin dataset\n  timestamp  1.0\n  include "mesh-1.peano-patch-file"\n'
        '  include "mesh-2.peano-patch-file"\nend dataset\n'
    )
    return str(index)


def test_last_snapshot_is_the_default(index_file):
    assert GridPatchFileReader.LAST_SNAPSHOT == -1
    tree = GridPatchFileReader.GridPatchIndexFileReader(index_file)
    explicit = GridPatchFileReader.GridPatchIndexFileReader(index_file, snapshot=1)
    assert tree._subtree_count == explicit._subtree_count == 2
    assert tree._leaf_count == explicit._leaf_count


def test_snapshot_can_be_picked(index_file):
    first = GridPatchFileReader.GridPatchIndexFileReader(index_file, snapshot=0)
    last = GridPatchFileReader.GridPatchIndexFileReader(index_file)
    assert first._subtree_count == 1
    assert last._subtree_count == 2
    assert last._leaf_count > first._leaf_count


def test_dimensions_and_domain_are_read_from_the_files(index_file):
    tree = GridPatchFileReader.GridPatchIndexFileReader(index_file, snapshot=0)
    assert tree._dimension == 2
    assert tuple(tree._domain_offset) == pytest.approx((-0.5, -0.5))
    assert tuple(tree._domain_size) == pytest.approx((1.0, 1.0))


def test_wrong_dimensions_are_rejected(index_file):
    with pytest.raises(ValueError):
        GridPatchFileReader.GridPatchIndexFileReader(index_file, dimensions=3)


@pytest.mark.parametrize("snapshot", [2, -3])
def test_snapshot_out_of_range_is_rejected(index_file, snapshot):
    with pytest.raises(ValueError):
        GridPatchFileReader.GridPatchIndexFileReader(index_file, snapshot=snapshot)


def test_a_patch_file_counts_as_one_snapshot_of_one_subtree(index_file, tmp_path):
    tree = GridPatchFileReader.GridPatchIndexFileReader(
        str(tmp_path / "mesh-1.peano-patch-file")
    )
    assert tree._subtree_count == 1
    with pytest.raises(ValueError):
        GridPatchFileReader.GridPatchIndexFileReader(
            str(tmp_path / "mesh-1.peano-patch-file"), snapshot=1
        )


def test_domain_of_the_simulation_replaces_the_one_of_the_files(index_file):
    """The files hold six digits, i.e. the exact domain of the run has to be passable"""
    tree = GridPatchFileReader.GridPatchIndexFileReader(
        index_file, domain_offset=[-0.5, -0.5], domain_size=[1.0000001, 1.0000001]
    )
    assert tree._domain_offset == (-0.5, -0.5)
    assert tree._domain_size == (1.0000001, 1.0000001)


@pytest.mark.parametrize(
    "arguments",
    [
        {"domain_offset": [-0.5, -0.5]},
        {"domain_size": [1.0, 1.0]},
        {"domain_offset": [-0.5], "domain_size": [1.0, 1.0]},
        {"domain_offset": [-0.5, -0.5], "domain_size": [2.0, 2.0]},
        {"domain_offset": [0.0, 0.0], "domain_size": [1.0, 1.0]},
    ],
)
def test_wrong_domain_is_rejected(index_file, arguments):
    with pytest.raises(ValueError):
        GridPatchFileReader.GridPatchIndexFileReader(index_file, **arguments)
