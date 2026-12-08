// This file is part of the Peano project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#pragma once

#include <string>

namespace tarch {
  namespace plotter {
    /**
     * File name of one snapshot of a plotter
     *
     * Returns base-counter, i.e. one file per snapshot. If more than one rank
     * exists, the name ends with -rank-r, so every rank writes a file of its
     * own and the ranks never write into the same file. The meta file (index
     * file) which binds the snapshots and ranks together keeps the plain base
     * name.
     *
     * All plotters of the toolboxes construct their snapshot names through this
     * routine rather than through C++ which the Python API pastes into each
     * plotter: The naming is a convention the postprocessing tools rely on, so
     * there is one place which defines it.
     *
     * @param base Name of the output, without counter, rank or extension.
     * @param counter Number of the snapshot, i.e. how often the plotter has
     *   written before.
     * @return File name without extension, which the writer adds.
     */
    std::string snapshotFileName(const std::string& base, int counter);
  } // namespace plotter
} // namespace tarch
