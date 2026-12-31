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
     * Does the cell with centre x and edge lengths h overlap the box around
     * centre with halfWidth? Never for a box which is not finite, e.g. one
     * that followed a puncture position of NaN: every comparison with NaN is
     * false, so such a box would overlap every cell, and the next collection
     * would gather the whole mesh.
     */
    bool boxOverlaps(
      const Point& centre,
      double       halfWidth,
      const Point& x,
      const Point& h
    );

    /**
     * Puncture position: the minimum of phi
     *
     * phi = det(gamma)^(-1/6) goes to zero at the puncture. We take the volume
     * with the smallest phi and fit a parabola along each axis through it and
     * its two neighbours. Close to the puncture, phi ~ 4r^2/M^2, i.e. the fit
     * is (almost) exact, also if the puncture sits on a volume face, where
     * the plain minimum would be off by half a volume. Volumes with a
     * non-finite phi do not take part, and an axis along which a neighbour
     * is not finite keeps the centre of the volume, so the position is
     * always finite.
     *
     * Within a window, the search descends along the neighbouring volumes
     * to a minimum of the region, from the minimum of phi in the window and
     * from the volume at near. The lower of the two minima within the window
     * plus two volumes wins. So a puncture which has just left the window is
     * still found, and so is the shallow well of a light black hole whose
     * window reaches the steeper slope of a heavy one. If neither minimum is
     * that close, the window only holds the slope of the well of a puncture
     * elsewhere, e.g. of a heavy black hole next to an unresolved light one,
     * and no puncture.
     *
     * @param near   Only volumes within window of near take part.
     * @param window Infinity: all volumes.
     * @return The position, or nothing if no volume takes part or the
     *         window holds no puncture.
     */
    std::optional<Point> locatePuncture(
      const Region& region,
      const Point&  near   = {0.0, 0.0, 0.0},
      double        window = std::numeric_limits<double>::infinity()
    );

    /** A local minimum of phi, see minimaOfPhi() */
    struct MinimumOfPhi {
      Point  position;
      double phi;
    };

    /**
     * Local minima of phi over the region, e.g. the wells of all punctures
     *
     * A volume is a minimum if its six neighbours are in the region, are
     * finite and have no smaller phi, so the region's border and holes in
     * it add no minima. Its position is refined as in locatePuncture().
     * Minima within two volumes of a lower one are the same minimum, e.g.
     * the two volumes on both sides of a puncture on a face.
     */
    std::vector<MinimumOfPhi> minimaOfPhi(const Region& region);

    /** phi of the volume which contains x, if any */
    std::optional<double> phiAt(const Region& region, const Point& x);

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
