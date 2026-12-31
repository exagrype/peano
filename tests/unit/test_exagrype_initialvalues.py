import exagrype.api


def _implementation(term):
    return term.implementation.replace("\n", " ")


def test_single_black_hole_calls_the_library():
    implementation = _implementation(
        exagrype.api.initialvalues.single_black_hole(mass=0.5)
    )
    assert "::exagrype::initialvalues::singleBlackHole(Q, x, 0.0, 0.5)" in (
        implementation
    )


def test_boosted_black_hole_passes_mass_and_momentum():
    implementation = _implementation(
        exagrype.api.initialvalues.boosted_black_hole(mass=2.0, momentum=(0.5, 0.0, -1))
    )
    assert "::exagrype::initialvalues::boostedBlackHole(" in implementation
    assert "Q, x, 0.0, 2.0, {0.5, 0.0, -1.0}" in implementation
    assert "#ifdef UseGSL" in implementation


def test_binary_black_hole_passes_masses_separation_and_momentum():
    implementation = _implementation(
        exagrype.api.initialvalues.binary_black_hole(
            bare_mass=0.5, separation=8, momentum=(0.0, 0.1, 0.0)
        )
    )
    assert "::exagrype::initialvalues::binaryBlackHole(" in implementation
    assert "Q, x, 0.0, 0.5, 0.5, 8.0, {0.0, 0.1, 0.0}" in " ".join(implementation.split())


def test_binary_black_hole_of_unequal_masses():
    implementation = _implementation(
        exagrype.api.initialvalues.binary_black_hole(
            bare_mass=0.6, separation=1.0, bare_mass_minus=0.3
        )
    )
    assert "Q, x, 0.0, 0.6, 0.3, 1.0, {0.0, 0.0, 0.0}" in " ".join(implementation.split())
