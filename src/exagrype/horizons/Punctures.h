// This file is part of the ExaGRyPE project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#pragma once

#include "exagrype/ahf/peano-input.h"

#include <array>
#include <limits>
#include <optional>
#include <string>
#include <vector>


namespace exagrype {
  namespace horizons {
    using Point  = std::array<double, 3>;
    using Patch  = ::exahype2::ccz4::ahf::PeanoPatch;
    using Region = ::exahype2::ccz4::ahf::PeanoGridData;

    /** Smallest volume edge length of the region, infinity if it is empty */
    double smallestVolume(const Region& region);

    /**
     * Puncture position: the minimum of phi
     *
     * phi = det(gamma)^(-1/6) goes to zero at the puncture. We take the volume
     * with the smallest phi and fit a parabola along each axis through it and
     * its two neighbours. Close to the puncture, phi ~ 4r^2/M^2, i.e. the fit
     * is (almost) exact, also if the puncture sits on a volume face, where
     * the plain minimum would be off by half a volume.
     *
     * @param near   Only volumes within window of near take part.
     * @param window Infinity: all volumes.
     * @return The position, or nothing if no volume takes part.
     */
    std::optional<Point> locatePuncture(
      const Region& region,
      const Point&  near   = {0.0, 0.0, 0.0},
      double        window = std::numeric_limits<double>::infinity()
    );

    /** Position and velocity of a puncture at its last measurement */
    struct PunctureTrack {
      bool   measured = false;
      double time     = 0.0;
      Point  position = {0.0, 0.0, 0.0};
      Point  velocity = {0.0, 0.0, 0.0};

      /** Linear extrapolation to time t */
      Point predict(double t) const;
    };

    /**
     * Next state of a track after a measurement at time t
     *
     * The velocity is the difference quotient of the last two positions. With
     * updateVelocity false, the track keeps its velocity: a measurement right
     * after the previous one (a retry, see HorizonTracker) would mostly see
     * the noise of the position fit.
     */
    PunctureTrack advance(
      const PunctureTrack& track,
      const Point&         position,
      double               t,
      bool                 updateVelocity = true
    );

    enum class PunctureStatus {
      /** The minimum of phi in the region */
      Accepted,
      /** The minimum of phi jumped, the minimum near the prediction instead */
      NearPrediction,
      /** The minimum of phi jumped and there are no data near the prediction */
      Rejected,
      /** The region holds no data */
      NotFound
    };

    std::string toString(PunctureStatus status);

    struct PunctureMeasurement {
      PunctureStatus status = PunctureStatus::NotFound;
      /** Measured position, unless the status is Rejected or NotFound */
      Point position = {0.0, 0.0, 0.0};
      /** Minimum of phi in the whole region */
      Point minimumOfPhi = {0.0, 0.0, 0.0};
      /** Where the track expects the puncture */
      Point predicted = {0.0, 0.0, 0.0};
      /** How far the puncture may be from the prediction */
      double window = std::numeric_limits<double>::infinity();
    };

    /**
     * Measure the puncture of one black hole in the region
     *
     * With maxSpeed > 0 and a measured track, the minimum of phi only counts
     * if the black hole can have got there: at most maxSpeed * (t - time of
     * the track) plus two volumes away from the predicted position. Otherwise
     * we take the minimum of phi within that distance of the prediction or,
     * if there are no data there, reject the measurement. With a diffusive
     * scheme, the real puncture can fade, and the minimum of phi then jumps to
     * an unrelated spot of the region.
     */
    PunctureMeasurement measurePuncture(
      const Region&        region,
      const PunctureTrack& track,
      double               t,
      double               maxSpeed
    );
  } // namespace horizons
} // namespace exagrype
