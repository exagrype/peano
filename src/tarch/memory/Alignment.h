// This file is part of the Peano project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#pragma once

#include "tarch/compiler/CompilerSpecificSettings.h"

#include <cstddef>

namespace tarch {
  namespace memory {
    /**
     * The alignment of the managers of main memory: AlignmentOnHeap, or zero,
     * i.e. no alignment, if that macro is not defined.
     */
    #if defined(AlignmentOnHeap)
    constexpr std::size_t DefaultAlignment = AlignmentOnHeap;
    #else
    constexpr std::size_t DefaultAlignment = 0;
    #endif
  } // namespace memory
} // namespace tarch
