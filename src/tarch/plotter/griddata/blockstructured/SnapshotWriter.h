// This file is part of the Peano project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#pragma once

#include <string>

namespace tarch {
  namespace plotter {
    namespace griddata {
      namespace blockstructured {
        /**
         * Create the writer of one snapshot of a block-structured plotter
         *
         * The snapshot's file name follows from
         * tarch::plotter::snapshotFileName(), and baseName is also the name of
         * the index file which binds the snapshots together.
         *
         * @tparam Writer PeanoTextPatchFileWriter or PeanoBinaryPatchFileWriter.
         * @param dimensions Spatial dimensions of the data.
         * @param baseName   Name of the output, without counter, rank or
         *   extension.
         * @param counter    Number of the snapshot.
         * @return Writer which the caller releases via closeSnapshotWriter().
         */
        template <class Writer>
        Writer* createSnapshotWriter(
          int                            dimensions,
          const std::string&             baseName,
          int                            counter,
          typename Writer::IndexFileMode indexFileMode,
          double                         timeStamp,
          int                            precision = 6
        );


        /**
         * Finish a snapshot
         *
         * Closes the data writer, writes the file, deletes both objects and
         * sets the two pointers to nullptr.
         */
        template <class Writer, class DataWriter>
        void closeSnapshotWriter(Writer*& writer, DataWriter*& dataWriter);
      } // namespace blockstructured
    } // namespace griddata
  } // namespace plotter
} // namespace tarch

#include "tarch/plotter/griddata/blockstructured/SnapshotWriter.cpph"
