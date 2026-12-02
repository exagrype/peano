// This file is part of the ExaGRyPE project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#pragma once

#include "exagrype/ahf/ah-finder-result.h"
#include "Punctures.h"

#include <cmath>
#include <cstddef>
#include <map>
#include <string>
#include <vector>


namespace exagrype {
  namespace horizons {
    /** Knobs of the apparent-horizon finder, see
     * exahype2::ccz4::ahf::AHSearchOptions */
    struct SearchOptions {
      /** Highest spherical harmonic degree of the surface */
      int lMax = 4;
      /** Support radius of the interpolation in volume widths */
      double supportInVolumes = 2.5;
      int    polynomialDegree = 3;
      double tolerance        = 1.0e-8;
      int    maxIterations    = 20;
    };

    /** A black hole the finder looks for: tracked puncture and mass */
    struct BlackHole {
      std::string id;
      Point       position;
      double      mass;
    };

    /** One individual or common horizon */
    struct Horizon {
      std::string id;
      bool        common     = false;
      bool        found      = false;
      int         attempt    = -1;
      int         attempts   = 0;
      int         iterations = 0;
      /** Reference point of the surface */
      Point  centre          = {NAN, NAN, NAN};
      double minRadius       = NAN;
      double meanRadius      = NAN;
      double maxRadius       = NAN;
      double area            = NAN;
      double irreducibleMass = NAN;
      double maxAbsExpansion = NAN;
      double residual        = NAN;
      /** Validation of a common horizon by the finder; "-" for an individual
       * one */
      std::string validation = "-";
    };

    struct SearchResult {
      std::vector<Horizon> horizons;
      /** Points of the finder's grid data, i.e. usable volumes */
      std::size_t points = 0;
      /** Volumes left out, see exahype2::ccz4::ahf::ReadGridFromPeano() */
      std::size_t skipped = 0;
      double      seconds = 0.0;
      /** Why the search failed, empty otherwise */
      std::string message;
    };

    /**
     * Surfaces of the last successful searches by horizon id, the starting
     * points of the next search
     */
    using PreviousSurfaces = std::
      map<std::string, ::exahype2::ccz4::ahf::AHFinderResult>;

    /**
     * Find the horizon of one black hole in the region
     *
     * Attempts, in this order: the previous surface moved to the new
     * puncture, the previous surface unchanged, then coordinate spheres
     * around the puncture of 0.5, 0.8, 0.35 and 1.0 times the mass. The first
     * attempt which converges wins and becomes the previous surface of the
     * next search.
     *
     * @return One horizon with the id of the black hole.
     */
    SearchResult findHorizon(
      const Region&        region,
      const BlackHole&     blackHole,
      const SearchOptions& options,
      PreviousSurfaces&    previous
    );

    /**
     * Find the individual horizons of all black holes plus common horizons
     *
     * Runs the finder's N-hole workflow
     * (exahype2::ccz4::ahf::FindApparentHorizons with
     * AHCommonHorizonSearchOptions). The finder plans the common candidates
     * from the individual results; with tryCommonAlways, it also looks for a
     * common horizon of all black holes in any case. A horizon starts from its
     * previous surface if there is one. This includes the common horizons, so a
     * merged black hole with the id of the former common horizon starts from
     * that surface.
     */
    SearchResult findHorizons(
      const Region&                 region,
      const std::vector<BlackHole>& blackHoles,
      const SearchOptions&          options,
      bool                          tryCommonAlways,
      PreviousSurfaces&             previous
    );

    /**
     * How far a surface (centre, largest radius) stays away from the edge of
     * the region, minus the support radius of the interpolation. Negative: the
     * finder needed data which the region does not hold.
     */
    double dataMargin(
      const Region& region,
      const Point&  centre,
      double        maxRadius,
      double        support
    );

    /**
     * Does a single black hole's search need data beyond the region? Yes if
     * the horizon comes closer to the edge of the data than minMargin, or if
     * the search failed because the surface left the region.
     *
     * @param margin dataMargin() of the horizon
     */
    bool needsMoreData(
      const SearchResult& result,
      double              margin,
      double              minMargin
    );

    /**
     * Half width of a box around boxCentre which holds the horizon with room
     * to spare: its distance from boxCentre plus 1.3 times its largest radius
     * plus the support of the interpolation plus how far the black hole moves
     * until the next collection plus minMargin
     */
    double halfWidthFor(
      const Horizon& horizon,
      const Point&   boxCentre,
      double         support,
      double         motion,
      double         minMargin
    );
  } // namespace horizons
} // namespace exagrype
