// This file is part of the ExaHyPE2 project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#pragma once


#include <vector>
#include <list>

#include "tarch/multicore/BooleanSemaphore.h"
#include "peano4/grid/GridControlEvent.h"

namespace exahype2 {
  enum class RefinementCommand {
    Keep, Refine, Erase
  };

  /**
   * The default is coarsen as this is the lowest priority command.
   */
  RefinementCommand getDefaultRefinementCommand();

  class RefinementControl;
  class RefinementControlService;
}


/**
 * If one of the flags says refine, then refine. If one of the two flags says keep and
 * noone says refine, return keep. Coarsen if and only if both say coarsen.
 */
exahype2::RefinementCommand operator&&( exahype2::RefinementCommand lhs, exahype2::RefinementCommand rhs);

std::string toString( exahype2::RefinementCommand value );

/**
 * Manage refine/erase requests within ExaHyPE 2
 *
 * This class is a very simple container which collects a point set of
 * refinement and coarsening commands. It then constructs bounding boxes for
 * each command and returns the bounding boxes to Peano 4.
 *
 * Note: Peano will internally decide to merge many many bounding boxes into
 * fewer, larger ones.
 *
 * @see @ref peano4::grid::merge()
 *
 *
 * ## Refinement process/workflow
 *
 * We have a two stage refinement process in ExaHyPE. We first run through 
 * ExaHyPE-specific phases which construct the refinement and erase 
 * instructions. Once completed, consolidated and synchronised among all ranks,
 * these are then passed on to Peano. This all happens after the refinement
 * sweep from ExaHyPE's point of view.
 *
 * Peano then itself needs an additional two sweeps to actually do the 
 * refinement: First, it triggers the mesh alteration, and then it implements
 * the actual mesh change. This is explained in @ref page_peano_amr.
 * 
 * The present discussion is all about the first phase, where the actual
 * mesh modification is built up. How it is implemented is then subject to 
 * @ref page_peano_amr. To assemble the mesh construction, this class is 
 * basically a container, which we can befill via
 * @ref exahype2::RefinementControl::addCommand() which eventually builds up
 * information in @ref exahype2::RefinementControlService.
 *
 *
 * ## Multithreading
 *
 * As we use the class within a multithreaded environment, Peano 4 creates an observer object per
 * spacetree through a clone from observer no -1 (per rank, so this observer
 * is not really an observer. It is rather an observer prototype) and then
 * asks this observer how to refine. So we design the following pattern:
 *
 * - When an observer is created, it creates its own local refinement control.
 * - We hand out refine/erase commands from the global one as this is our
 *   globally valid repository.
 * - We accumulate the refine/erase instructions locally. So we clear() our
 *   local copy when we start to run through the grid and then pipe all
 *   commands into this local object.
 * - When we are done, we merge the local copy back.
 *
 * 
 * @anchor exahype2_refinement_region
 * ## Adoption/fine-tuning of refined areas
 *
 * The mesh which you get is usually bigger than the area for which your
 * criterion asks, and its shape can differ, too. A refinement region is built
 * up in the following steps:
 *
 * 1. The criterion is evaluated point-wise, but the request is made per cell:
 *    If any volume of a patch wants to refine, the whole cell asks for it
 *    (@ref exahype2.api.blockstructured.DynamicMeshRefinement.DynamicMeshRefinement "DynamicMeshRefinement").
 * 2. addCommand() turns the request into an event spanning exactly this cell.
 *    It asks for a third of the cell's size.
 * 3. @ref peano4::grid::merge() fuses the events of neighbouring cells.
 * 4. @ref peano4::grid::postprocessMergedRefinementBoxes() changes the size of
 *    the boxes: An isolated request, i.e. a single cell which touches no other
 *    box, grows by 5% of the cell size per face. So does every box which
 *    touches the domain boundary. All other boxes shrink by 1% per face.
 * 5. @ref peano4::grid::Spacetree::evaluateGridControlEvents() takes every cell
 *    which overlaps or touches a box (@ref peano4::grid::overlaps() works with
 *    closed intervals) and is at least as big as the event asks for, and marks
 *    all of its @f$ 2^d @f$ vertices.
 * 6. A cell is refined as soon as one of its vertices is marked
 *    (@ref peano4::grid::isSpacetreeNodeRefined()).
 *
 * @image html RefinementControl_footprint.png "Footprint of one isolated request (top) and of a cluster of 3x3 requests (bottom) in 2d."
 *
 * An isolated request hence refines a block of @f$ 5^d @f$ cells: Its box
 * overlaps the neighbours, and the vertex rule adds another layer around
 * them. A cluster of requests grows by one layer of cells only.
 *
 * The consequence is that the refined area has the shape of your criterion
 * only if this shape spans many cells of the level which is refined. If it
 * fits into one cell, you get a cube. In the single black hole benchmark
 * (benchmarks/exagrype/single-black-hole), the criterion refines within a
 * radius of 1 around the puncture, while the cells are 6.37 wide on the
 * coarsest and 2.12 wide on the next level. On both levels, only the central
 * cell asks:
 *
 * @image html RefinementControl_single_black_hole.png "Lapse in the plane x=0 for two levels of adaptive mesh refinement (screenshot of the ParaView rendering with annotations). The level 1 frame coincides with the border of the picture."
 *
 * To change the region, change which cells ask. Scaling the box of an event
 * is not an option, as step 4 determines its final size. Both pictures are
 * produced by RefinementControl_illustrations.py next to this header. See
 * also @ref page_peano_amr and @ref page_exahype_amr.
 *
 */
class exahype2::RefinementControl {
  public:
    typedef std::list< std::pair<peano4::grid::GridControlEvent,int> >  NewEvents;

    /**
     * Erase request of one cell which knows its parent
     *
     * Peano erases the children of a cell only if they all ask for it.
     * Erase requests which know their parent are therefore collected
     * separately. The service keeps them only if all 3^d children of a
     * parent have asked to be erased within the same mesh sweep
     * (@see RefinementControlService::finishStep()).
     */
    struct SiblingEraseEvent {
      peano4::grid::GridControlEvent        event;
      int                                   lifetime;
      tarch::la::Vector<Dimensions,double>  parentCentre;
      tarch::la::Vector<Dimensions,double>  parentH;
      /**
       * Position of the requesting cell within its parent, linearised
       */
      int                                   positionWithinParent;
    };

    typedef std::list< SiblingEraseEvent >  NewSiblingEraseEvents;

    friend class RefinementControlService;

    /**
     * @param tolerance Relative tolerance for the target mesh size of
     *   refinement events and for the box around erase events. By
     *   default we use one percent. Refinement events carry the
     *   unscaled box of the cell and its size (triggeringCellSize):
     *   peano4::grid::merge() and
     *   peano4::grid::postprocessMergedRefinementBoxes() handle the
     *   floating point robustness and the final size of the boxes.
     */
    RefinementControl(double tolerance = 0.01);
    virtual ~RefinementControl();

    /**
     * Clears the new events, including the sibling erase events
     *
     * Has no affect for the committed events. This routine should only ever be
     * called by the action sets on their local refinement control assembly.
     * The global one is persistent and should not be cleared by the user, as
     * you would loose all those events that should remain alive. Thererfore,
     * there's no clear for the service.
     */
    void clear();


    /**
     * Add a new command.
     *
     * Depending on the context, we add a new refinement instruction
     * interpreting x and h. If you refine, I divide h by three.
     * 
     * ## Lifetime of a refinement event
     *
     * If a refinement event is triggered, we keep it alive for a while. This
     * avoids oscillations (refinement events always overwrite coarsening) and
     * it helps ranks to catch up - a code might not be able to refine
     * immediately as it implements a Runge-Kutta scheme, e.g. In this case, we
     * keep the event alive and then realise it once the code is ready to do
     * so.
     *
     * @param x Centre of the cell for which this command is triggered. This is
     *   typically marker.x().
     * @param h Size of this cell. Typically marker.h().
     * @param lifetime Has to be greater equal 1.
     */
    void addCommand(
      const tarch::la::Vector<Dimensions,double>&  x,
      const tarch::la::Vector<Dimensions,double>&  h,
      exahype2::RefinementCommand                  command,
      int                                          lifetime
    );

    /**
     * Add a new command of a cell which knows its position within its parent
     *
     * Refine and keep commands are handled the same way as by the other
     * addCommand(). An erase command is collected as SiblingEraseEvent
     * instead: The refinement service keeps it only if all 3^d children of
     * the cell's parent have asked to be erased within the same mesh sweep,
     * and drops it otherwise. Peano could not realise an incomplete set of
     * erase requests anyway, and such requests would only trigger mesh
     * sweeps which do not change the mesh.
     *
     * @param relativePositionWithinFatherCell Position of the cell within its
     *   parent, typically marker.getRelativePositionWithinFatherCell(). Each
     *   entry is 0, 1 or 2.
     */
    void addCommand(
      const tarch::la::Vector<Dimensions,double>&  x,
      const tarch::la::Vector<Dimensions,double>&  h,
      exahype2::RefinementCommand                  command,
      int                                          lifetime,
      const tarch::la::Vector<Dimensions,int>&     relativePositionWithinFatherCell
    );

    std::string toString() const;

  private:
    static tarch::logging::Log  _log;

    static tarch::multicore::BooleanSemaphore  _semaphore;

    /**
     * We blow up the region around refinement criterion slightly.
     */
    const double _Tolerance;
    
    /**
     * Container to accumulate new events. This is a list as we may assume
     * that a lot of inserts are done per iteration.
     */
    NewEvents    _newEvents;

    /**
     * Erase requests of cells which know their parent, @see SiblingEraseEvent
     */
    NewSiblingEraseEvents _newSiblingEraseEvents;

    /**
     * Construct the grid control event which erases the cell with centre x
     * and size h
     */
    peano4::grid::GridControlEvent createEraseEvent(
      const tarch::la::Vector<Dimensions,double>&  x,
      const tarch::la::Vector<Dimensions,double>&  h
    ) const;

};

