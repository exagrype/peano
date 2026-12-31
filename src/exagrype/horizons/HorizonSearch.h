// This file is part of the ExaGRyPE project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#pragma once

#include "exagrype/ahf/ah-finder-result.h"
#include "exagrype/ahf/ah-search.h"
#include "exagrype/ahf/common-horizon-search.h"
#include "Punctures.h"

#include <cmath>
#include <cstddef>
#include <map>
#include <optional>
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
      bool        common = false;
      /**
       * The finder converged on a surface and, for a common horizon, did not
       * reject it. Only a found horizon is the starting point of the next
       * search and counts for the size of the box.
       */
      bool found      = false;
      int  attempt    = -1;
      int  attempts   = 0;
      int  iterations = 0;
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
      /**
       * findHorizon(): an attempt whose initial surface lay inside the data
       * failed because its surface, with the interpolation support, left the
       * data, see ranOutOfData()
       */
      bool leftData = false;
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
     * Interpolation of the finder: radius-weighted polynomials whose support
     * is supportInVolumes times the smallest volume of the region
     */
    ::exahype2::ccz4::ahf::CartesianToSurfaceOptions interpolationOptions(
      const Region&        region,
      const SearchOptions& options
    );

    /**
     * Options of findHorizon()
     *
     * Attempts, in this order: the previous surface moved to the new
     * puncture, the previous surface unchanged, then coordinate spheres
     * around the puncture of 0.5, 0.8, 0.35 and 1.0 times the mass.
     *
     * A sphere must not converge to a surface with less than three quarters
     * of the area of the previous surface, else the next attempt runs. Such a
     * surface lies inside the horizon, e.g. of a heavy black hole shortly
     * before the merger with a light one, where the search from the previous
     * surface fails. Its area keeps shrinking, and as the next starting
     * surface it would replace the horizon until the merger. The surfaces
     * from the previous one may lose area, as the horizon of a black hole the
     * grid does not resolve does.
     */
    ::exahype2::ccz4::ahf::AHSearchOptions makeSearchOptions(
      const BlackHole&                                 blackHole,
      const SearchOptions&                             options,
      const ::exahype2::ccz4::ahf::CartesianToSurfaceOptions& interpolation,
      const PreviousSurfaces&                          previous
    );

    /**
     * Options of the N-hole workflow of findHorizons()
     *
     * Each black hole starts from its previous surface, if any, then from
     * coordinate spheres of 0.4, 0.25, 0.6 and 1.0 times its mass, which must
     * keep three quarters of the area of the previous surface as in
     * makeSearchOptions(). The common
     * horizons are validated as by the finder's postprocessing
     * (exahype2::ccz4::ahf::MakePostprocessCatalogueOptions): without an
     * absolute bound on the expansion at the collocation points, which on
     * grid data reaches 1e-4 to 1e-2 on correct horizons, and with the bound
     * on the spectral residual scaled as the solver's tolerance, i.e.
     * tolerance divided by the smallest mass.
     *
     * The finder plans a common search from two individual horizons it
     * found close together. Black holes whose punctures are as close, with
     * the largest radius of the previous individual surface or zero without
     * one, are also asked for as a pair. So the finder searches their
     * common horizon from the punctures if it misses an individual horizon,
     * e.g. of a light black hole the grid does not resolve.
     *
     * An individual surface must not reach a point on the way to another
     * puncture which depends on the two masses, else the next attempt runs,
     * see exahype2::ccz4::ahf::MakeIndividualHorizonTargets(). This rejects
     * surfaces which pass next to the other puncture, where the data are not
     * resolved. Their area, and hence their irreducible mass, is far too
     * large. The mass cannot tell them apart, as close to the other puncture
     * a real individual horizon can also have more irreducible mass than the
     * binary.
     */
    ::exahype2::ccz4::ahf::AHCommonHorizonSearchOptions makeCommonSearchOptions(
      const std::vector<BlackHole>&                    blackHoles,
      const SearchOptions&                             options,
      bool                                             tryCommonAlways,
      const ::exahype2::ccz4::ahf::CartesianToSurfaceOptions& interpolation,
      const PreviousSurfaces&                          previous
    );

    /**
     * Did an attempt run out of data?
     *
     * Yes if an attempt started, i.e. its initial surface could be
     * evaluated, and a Newton step then took the surface out of the data:
     * none of the trial surfaces of the line search could be evaluated
     * (SpectralNewtonStop::NoEvaluableTrialSurface). Attempts whose initial
     * surface already lay outside the data or could not be evaluated do not
     * count: a box smaller than the largest starting sphere says nothing
     * about the horizon.
     */
    bool ranOutOfData(const ::exahype2::ccz4::ahf::AHSearchResult& search);

    /**
     * How a common horizon of the finder's catalogue enters the output and
     * the next searches
     *
     * The horizon has the id commonHorizonId() of the entry's members. It
     * carries the surface and the validation in any case, but
     * it is found only if the search converged and the finder did not reject
     * the surface. A rejected surface, e.g. one of the individual horizons,
     * would else count for the size of the box, and after a merger it would
     * be the first starting surface of the merged black hole, which has the
     * id of the common horizon.
     */
    Horizon commonHorizon(
      const ::exahype2::ccz4::ahf::AHCommonHorizonCatalogueEntry& entry
    );

    /**
     * Id of the common horizon of black holes, built from their punctures
     *
     * A merged black hole has the id of its punctures' common horizon, e.g.
     * common[bh0+bh1], see blackHolesOfGroups(). Its common horizon with bh2
     * is common[bh0+bh1+bh2], the id the black hole gets once bh2 merges too,
     * so that it starts from this surface. The finder would name it
     * common[bh2+common[bh0+bh1]].
     */
    std::string commonHorizonId(const std::vector<std::string>& blackHoleIds);

    /** Store a found horizon as starting point of the next search */
    void recordHorizon(
      const Horizon&                               horizon,
      const ::exahype2::ccz4::ahf::AHFinderResult& surface,
      PreviousSurfaces&                            previous
    );

    /**
     * Does a common horizon found from the previous common surface replace
     * the one the finder planned?
     *
     * The apparent horizon is the outermost marginally trapped surface.
     * From the starting spheres the finder plans, its Newton solve can
     * converge to an inner one, which passes the validation as well. Hence
     * the surface from the previous common horizon wins unless the finder
     * rejects it or the planned surface is valid and lies further out.
     *
     * Further out means a larger mean coordinate radius: both surfaces are
     * star-shaped about the centre of mass of the punctures, so the one
     * which encloses the other has the larger mean radius. The area does not
     * decide: an inner marginally trapped surface can have a larger area than
     * the apparent horizon, as after a merger.
     *
     * @param radiusFromPrevious meanCoordinateRadius of the surface from the
     *   previous common horizon, NaN if that search did not converge.
     * @param planned Validation status and mean coordinate radius of the
     *   planned surface, nothing if the finder did not plan or reconstruct
     *   one.
     */
    bool replacesPlannedCommonHorizon(
      ::exahype2::ccz4::ahf::AHCommonHorizonValidationStatus fromPrevious,
      double                                                 radiusFromPrevious,
      std::optional<::exahype2::ccz4::ahf::AHCommonHorizonValidationStatus>
             planned,
      double radiusPlanned
    );

    /**
     * Find the horizon of one black hole in the region, see
     * makeSearchOptions()
     *
     * The first attempt which converges wins and becomes the previous surface
     * of the next search.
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
     * makeCommonSearchOptions()). The finder plans the common candidates
     * from the individual results; with tryCommonAlways, it also looks for a
     * common horizon of all black holes in any case.
     *
     * If there is a common horizon of all black holes from an earlier search,
     * it is searched for once more from that surface, moved to the centre of
     * mass of the punctures, see replacesPlannedCommonHorizon(). So a common
     * horizon, once found, is followed even if the finder does not plan it or
     * converges to an inner surface. A merged black hole has the id of the
     * former common horizon and hence starts from that surface.
     *
     * The finder's first common attempt starts from the smallest sphere
     * around the punctures and may converge to an inner common surface, with
     * a larger area than the horizon. So a common surface which does not come
     * from the previous one is searched for again from a sphere of 1.5
     * times its largest radius, and from one of 2 times if the first does
     * not converge further out. This repeats up to three times, as long as
     * it finds a valid surface further out. The apparent horizon is the
     * outermost one. Right after the merger the common surface splits into
     * an outer one, whose area grows, and an inner one, whose area shrinks. A
     * surface from the previous one which lost area is the inner one, so the
     * search also looks outside it in the same way.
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
     *
     * @param centre The reference point of the surface, Horizon::centre, from
     *   which its radii are measured.
     */
    double dataMargin(
      const Region& region,
      const Point&  centre,
      double        maxRadius,
      double        support
    );

    /**
     * dataMargin() of a found horizon, from its reference point
     * Horizon::centre, from which its radii are measured. If the previous
     * surface won unmoved, that is where the puncture was at the last
     * search, not where it is now. NaN if the horizon was not found.
     */
    double horizonDataMargin(
      const Region&  region,
      const Horizon& horizon,
      double         support
    );

    /**
     * Does a single black hole's search need data beyond the region? Yes if
     * the horizon comes closer to the edge of the data than minMargin, or if
     * the search failed because the surface left the region
     * (SearchResult::leftData).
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

    /**
     * Half width which a collection asks for (auto size)
     *
     * Every found horizon has to fit into the box around boxCentre, the
     * centre of the next collection, see halfWidthFor(). If a black hole has
     * no horizon, neither its own nor a common horizon around all of its
     * punctures, the box grows by 25% at least.
     *
     * @param boxCentre Where the box will be at the next collection, i.e.
     *   after follow moved it. Without follow, it stays where it is, and a
     *   horizon that drifts away from the centre needs a larger box.
     */
    double requestedHalfWidth(
      const std::vector<Horizon>&   horizons,
      const std::vector<BlackHole>& blackHoles,
      const Point&                  boxCentre,
      double                        halfWidth,
      double                        support,
      double                        motion,
      double                        minMargin
    );

    /**
     * Can the tracker use the region? It has to hold patches of a finite,
     * positive volume size. A collection whose box missed the mesh holds
     * none, and then smallestVolume() is infinite.
     */
    bool usableRegion(const Region& region);

    /**
     * Follow several punctures into a new region
     *
     * Each puncture is the minimum of phi within half the distance to the
     * closest other puncture, at least two volumes, of its last position
     * (locatePuncture()).
     *
     * On an orbit, a puncture may move further than that between two
     * collections. Extrapolating along its velocity does not help there:
     * after a step of angle a on a circle of radius r, the extrapolation is
     * 2r(1 - cos a) off and the last position 2r sin(a/2), so both fail from
     * the same step on, and the first collection has no velocity yet. A
     * puncture which is not within its window hence takes the closest local
     * minimum of phi (minimaOfPhi()) which no other puncture holds and
     * which is lower than phi at its last position. If several are lost,
     * the closest pair of puncture and minimum goes first.
     *
     * A puncture keeps its last position if there is no data there, or if
     * there is no such minimum, e.g. a light black hole which the mesh does
     * not resolve next to a heavy one.
     */
    std::vector<Point> trackPunctures(
      const Region&             region,
      const std::vector<Point>& positions
    );

    /**
     * One black hole per group of punctures, see mergeCloseGroups()
     *
     * Its position is the centre of its punctures and its mass their sum. A
     * single puncture i has the id bh<i>, a group of several the id of their
     * common horizon, e.g. common[bh0+bh1], so a merged black hole starts
     * from the surface of that common horizon.
     */
    std::vector<BlackHole> blackHolesOfGroups(
      const std::vector<std::vector<int>>& groups,
      const std::vector<Point>&            positions,
      const std::vector<double>&           masses
    );

    /**
     * Merge the groups of punctures closer than two volumes
     *
     * Each group is one black hole; its first puncture stands for it. Groups
     * which merged stay merged. Nothing merges if volume is not finite and
     * positive, see usableRegion().
     *
     * @return Whether two groups merged.
     */
    bool mergeCloseGroups(
      std::vector<std::vector<int>>& groups,
      const std::vector<Point>&      positions,
      double                         volume
    );
  } // namespace horizons
} // namespace exagrype
