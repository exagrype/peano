// This file is part of the ExaGRyPE project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#include "exagrype/initialvalues/ApplyTwoPunctures.h"

#include "tarch/Assertions.h"

#ifdef UseGSL
void exagrype::initialvalues::ApplyTwoPunctures(
  double* __restrict__ Q,
  const tarch::la::Vector<Dimensions, double>& X,
  double                                       t,
  TP::TwoPunctures*                            tp,
  bool                                         low_res
) {
  constexpr int nVars   = 58;
  const double  coor[3] = {X[0], X[1], X[2]};
  double        LgradQ[3 * nVars];
  tarch::memset(Q, .0, nVars * sizeof(double));
  tp->Interpolate(coor, Q, low_res);
  // calculate corresponding soccz4 quantities
  TP_bindding::SOCCZ4Cal(Q);
  // calculate gradient for auxiliary variables
  TP_bindding::GradientCal(coor, Q, LgradQ, nVars, tp, low_res);
  // calculate the auxiliary variables
  TP_bindding::AuxiliaryCal(Q, LgradQ, nVars);
}

namespace {
  void clearMomentaAndSpins(TP::TwoPunctures* twoPunctures) {
    for (int d = 0; d < 3; d++) {
      twoPunctures->par_P_plus[d]  = 0.0;
      twoPunctures->par_S_plus[d]  = 0.0;
      twoPunctures->par_P_minus[d] = 0.0;
      twoPunctures->par_S_minus[d] = 0.0;
    }
  }

  TP::TwoPunctures* solve(TP::TwoPunctures* twoPunctures) {
    twoPunctures->grid_setup_method = "evaluation";
    twoPunctures->TP_epsilon        = 1e-6;

    twoPunctures->PrintParameters();
    twoPunctures->Run();
    return twoPunctures;
  }

  TP::TwoPunctures* createSingleBlackHole(
    double                              mass,
    const tarch::la::Vector<3, double>& momentum
  ) {
    TP::TwoPunctures* result = new TP::TwoPunctures();

    result->par_b            = 1.0;
    result->center_offset[0] = -1.0;
    result->center_offset[1] = 0.0;
    result->center_offset[2] = 0.0;
    result->target_M_plus    = mass;
    result->target_M_minus   = 0.0;
    clearMomentaAndSpins(result);
    for (int d = 0; d < 3; d++) {
      result->par_P_plus[d] = momentum[d];
    }
    return solve(result);
  }

  TP::TwoPunctures* createBinaryBlackHole(
    double                              bareMassPlus,
    double                              bareMassMinus,
    double                              separation,
    const tarch::la::Vector<3, double>& momentum
  ) {
    TP::TwoPunctures* result = new TP::TwoPunctures();

    result->par_b            = 0.5 * separation;
    result->center_offset[0] = 0.0;
    result->center_offset[1] = 0.0;
    result->center_offset[2] = 0.0;
    result->give_bare_mass   = true;
    result->par_m_plus       = bareMassPlus;
    result->par_m_minus      = bareMassMinus;
    clearMomentaAndSpins(result);
    for (int d = 0; d < 3; d++) {
      result->par_P_plus[d]  = momentum[d];
      result->par_P_minus[d] = -momentum[d];
    }
    return solve(result);
  }
} // namespace

void exagrype::initialvalues::singleBlackHole(
  double* __restrict__ Q,
  const tarch::la::Vector<Dimensions, double>& x,
  double                                       t,
  double                                       mass
) {
  static TP::TwoPunctures* twoPunctures = createSingleBlackHole(
    mass,
    {0.0, 0.0, 0.0}
  );
  assertionNumericalEquals2(twoPunctures->target_M_plus, mass, x, t);
  ApplyTwoPunctures(Q, x, t, twoPunctures, false);
}

void exagrype::initialvalues::boostedBlackHole(
  double* __restrict__ Q,
  const tarch::la::Vector<Dimensions, double>& x,
  double                                       t,
  double                                       mass,
  const tarch::la::Vector<3, double>&          momentum
) {
  static TP::TwoPunctures* twoPunctures = createSingleBlackHole(mass, momentum);
  assertionNumericalEquals2(twoPunctures->target_M_plus, mass, x, t);
  // The static solves TwoPunctures once: a later call with other parameters
  // would get the first solution
  for (int d = 0; d < 3; d++) {
    assertionNumericalEquals3(twoPunctures->par_P_plus[d], momentum[d], d, x, t);
  }
  ApplyTwoPunctures(Q, x, t, twoPunctures, false);
}

void exagrype::initialvalues::binaryBlackHole(
  double* __restrict__ Q,
  const tarch::la::Vector<Dimensions, double>& x,
  double                                       t,
  double                                       bareMassPlus,
  double                                       bareMassMinus,
  double                                       separation,
  const tarch::la::Vector<3, double>&          momentum
) {
  static TP::TwoPunctures* twoPunctures = createBinaryBlackHole(
    bareMassPlus,
    bareMassMinus,
    separation,
    momentum
  );
  assertionNumericalEquals2(twoPunctures->par_m_plus, bareMassPlus, x, t);
  assertionNumericalEquals2(twoPunctures->par_m_minus, bareMassMinus, x, t);
  assertionNumericalEquals2(twoPunctures->par_b, 0.5 * separation, x, t);
  for (int d = 0; d < 3; d++) {
    assertionNumericalEquals3(twoPunctures->par_P_plus[d], momentum[d], d, x, t);
    assertionNumericalEquals3(twoPunctures->par_P_minus[d], -momentum[d], d, x, t);
  }
  ApplyTwoPunctures(Q, x, t, twoPunctures, false);
}
#endif
