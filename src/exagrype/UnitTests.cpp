// This file is part of the ExaGRyPE project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#include "UnitTests.h"

#include "tarch/tests/TreeTestCaseCollection.h"

#include "exagrype/ccz4/tests/ConstraintDampingTest.h"
#include "exagrype/ccz4/tests/FlatSpacetimeTest.h"
#include "exagrype/ccz4/tests/GammaDriverTest.h"
#include "exagrype/horizons/tests/HorizonTrackerTest.h"


tarch::tests::TestCase* exagrype::getUnitTests() {
  tarch::tests::TreeTestCaseCollection* result = new tarch::tests::TreeTestCaseCollection();

  result->addTestCase(new exagrype::ccz4::tests::ConstraintDampingTest());
  result->addTestCase(new exagrype::ccz4::tests::FlatSpacetimeTest());
  result->addTestCase(new exagrype::ccz4::tests::GammaDriverTest());
  result->addTestCase(new exagrype::horizons::tests::HorizonTrackerTest());

  return result;
}
