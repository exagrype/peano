#include "CopyTest.h"

#include "tarch/tests/TestMacros.h"
#include "toolbox/blockstructured/Copy.h"

#include <functional>
#include <vector>


namespace {
  constexpr int    Unknowns  = 2;
  constexpr int    Interior  = 3;
  constexpr int    Halo      = 2;
  constexpr double Untouched = -1.0;

  int entries(int perAxis) {
    int result = Unknowns;
    for (int d = 0; d < Dimensions; d++) {
      result *= perAxis;
    }
    return result;
  }

  /**
   * Entry of a grid cell (x fastest) of a patch with the given halo, as
   * Peano serialises patches.
   */
  int index(const int (&cell)[3], int halo, int unknown) {
    const int perAxis = Interior + 2 * halo;
    int       result  = 0;
    for (int d = Dimensions - 1; d >= 0; d--) {
      result = result * perAxis + cell[d] + halo;
    }
    return result * Unknowns + unknown;
  }

  /**
   * Run body for each grid cell of the interior
   */
  void forEachInteriorCell(const std::function<void(const int (&)[3])>& body) {
    int       cell[3]  = {0, 0, 0};
    const int upper[3] = {Interior, Interior, Dimensions == 3 ? Interior : 1};
    for (cell[2] = 0; cell[2] < upper[2]; cell[2]++)
      for (cell[1] = 0; cell[1] < Interior; cell[1]++)
        for (cell[0] = 0; cell[0] < Interior; cell[0]++) {
          body(cell);
        }
  }
} // namespace


toolbox::blockstructured::tests::CopyTest::CopyTest():
  TestCase("toolbox::blockstructured::tests::CopyTest") {}


void toolbox::blockstructured::tests::CopyTest::run() {
  testMethod(testCutOffHalo);
  testMethod(testInsertIntoHalo);
}


void toolbox::blockstructured::tests::CopyTest::testCutOffHalo() {
  std::vector<double> withHalo(entries(Interior + 2 * Halo), 0.0);
  std::vector<double> without(entries(Interior), Untouched);
  forEachInteriorCell([&](const int(&cell)[3]) {
    for (int u = 0; u < Unknowns; u++) {
      withHalo[index(
        cell,
        Halo,
        u
      )] = 100 * cell[0] + 10 * cell[1] + cell[2] + 0.5 * u
           - 7.0; // also negative, zero
    }
  });

  copyUnknowns(Interior, withHalo.data(), Halo, without.data(), 0, Unknowns);

  forEachInteriorCell([&](const int(&cell)[3]) {
    for (int u = 0; u < Unknowns; u++) {
      validateEqualsWithParams2(
        without[index(cell, 0, u)],
        withHalo[index(cell, Halo, u)],
        cell[0],
        u
      );
    }
  });
}


void toolbox::blockstructured::tests::CopyTest::testInsertIntoHalo() {
  std::vector<double> without(entries(Interior), 0.0);
  std::vector<double> withHalo(entries(Interior + 2 * Halo), Untouched);
  forEachInteriorCell([&](const int(&cell)[3]) {
    for (int u = 0; u < Unknowns; u++) {
      without[index(cell, 0, u)] = 100 * cell[0] + 10 * cell[1] + cell[2] + u;
    }
  });

  copyUnknowns(Interior, without.data(), 0, withHalo.data(), Halo, Unknowns);

  int copied = 0;
  forEachInteriorCell([&](const int(&cell)[3]) {
    for (int u = 0; u < Unknowns; u++) {
      validateEqualsWithParams2(
        withHalo[index(cell, Halo, u)],
        without[index(cell, 0, u)],
        cell[0],
        u
      );
      copied++;
    }
  });
  int untouched = 0;
  for (double value : withHalo) {
    if (value == Untouched) {
      untouched++;
    }
  }
  validateEqualsWithParams2(
    untouched,
    entries(Interior + 2 * Halo) - copied,
    untouched,
    copied
  );
}
