// This file is part of the ExaHyPE2 project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#pragma once


namespace exahype2 {
  /**
   * Write one set of values per volume into an interleaved AoS array
   *
   * The compute kernels work on one array which holds the unknowns of a volume
   * followed by the entries of all sets of auxiliary variables, whereas Peano
   * stores each set in an array of its own. This routine assembles such a
   * kernel array set by set.
   *
   * @param numberOfVolumes Volumes in both arrays.
   * @param size Values per volume of the set.
   * @param set Array of numberOfVolumes*size values.
   * @param stride Values per volume of the interleaved array.
   * @param offset Position of the set within a volume of the interleaved array.
   * @param interleaved Array of numberOfVolumes*stride values.
   */
  template <typename Source, typename Destination>
  void interleaveValues(
    int           numberOfVolumes,
    int           size,
    const Source* set,
    int           stride,
    int           offset,
    Destination*  interleaved
  );


  /**
   * Counterpart of interleaveValues(): Copy one set of values back out of an
   * interleaved AoS array
   */
  template <typename Source, typename Destination>
  void extractValues(int numberOfVolumes, int size, const Source* interleaved, int stride, int offset, Destination* set);
} // namespace exahype2

#include "Interleave.cpph"
