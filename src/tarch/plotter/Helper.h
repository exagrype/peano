// This file is part of the Peano project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#pragma once

#include <string>

namespace tarch {
  namespace plotter {
    /**
     * Ensure that the directory of an output file exists
     *
     * Every plotter passes the names of the files it writes through this routine
     * before it opens them. Output paths are relative to the current directory,
     * and the code might be run from another directory than the one the paths
     * have been chosen for. The routine works through three cases:
     *
     * 1. The directory of the file exists relative to the current directory, or
     *    the file name holds no directory: the name is returned unaltered.
     * 2. The directory does not exist, but we are already within it or within
     *    its leading part, i.e. the path of the current directory ends with the
     *    first entries of the directory: the routine writes a warning and drops
     *    these entries. Within getting-started, getting-started/out becomes out,
     *    and getting-started/illustrations/out becomes illustrations/out. A remaining
     *    directory is handled like in the other two cases.
     * 3. Otherwise, the routine creates the directory, including its parents,
     *    and returns the name unaltered. If this fails, it writes an error and
     *    the plotter subsequently fails to open the file. Another rank or thread
     *    might create the directory at the same time, so we check whether the
     *    directory exists rather than whether our creation has succeeded.
     *
     * Subdirectories have to be covered by case 2: A plotter which creates
     * getting-started/illustrations from within getting-started also creates a nested
     * getting-started, and all later outputs would end up in there, as their
     * directory then exists (case 1).
     *
     * The routine leaves a name without directory or with an existing directory
     * as it is, i.e. you may apply it several times to the same name.
     *
     * @param fileName File to be written, with or without extension.
     * @return Name under which the plotter has to write the file. Use it for all
     *   accesses to this file, including references from index files.
     */
    std::string prepareOutputFile(const std::string& fileName);

    /**
     * Name under which an index (meta) file refers to another file
     *
     * Readers resolve such a reference relative to the directory of the index
     * file, not relative to the current directory, so that the outputs can be
     * moved or read from anywhere.
     *
     * @param fileName File to refer to, relative to the current directory or
     *   absolute.
     * @param indexFileName Index file which holds the reference, relative to the
     *   current directory or absolute.
     * @return Path of fileName relative to the directory of indexFileName.
     */
    std::string nameRelativeToIndexFile(const std::string& fileName, const std::string& indexFileName);
  } // namespace plotter
} // namespace tarch
