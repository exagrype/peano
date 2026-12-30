// This file is part of the Peano project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#pragma once

#include "tarch/accelerator/Device.h"
#include "tarch/memory/AllocationMode.h"
#include "tarch/memory/MemoryLocation.h"

#include <cstddef>

namespace tarch {
  /**

   @namespace tarch::memory

   Memory allocation in Peano: who asks whom for memory, and where it comes
   from.


   # The big picture

   ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
      compute kernels        data management           GPU code
            |                       |                       |
            +-----------------------+-----------------------+
                                    |
                     tarch::allocateMemory() / freeMemory()
                            Recycle unless you say Native
                                    |  a thin layer
                                    v
            +-------------------------------------------------------+
            |        MemoryManager (singleton, dispatcher)          |
            |   picks a manager through (location, AllocationMode)  |
            +-------------------------------------------------------+
   ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

   All code allocates and releases through the two routines of namespace tarch,
   GPU code, too. Only copies between host and accelerators go to
   MemoryManager::copyData() straightaway.

   A request is described by two things:

   - the tarch::MemoryLocation: an int which is -1
     (tarch::accelerator::Device::HostDevice) for the host and counts the
     accelerators from 0;
   - the AllocationMode: Native (pass the request on to the system) or Recycle
     (draw from a pool).

   tarch::allocateMemory() defaults to the host and to Recycle. MemoryManager
   has no defaults.


   # Four drawers

   The singleton holds no memory. It owns up to four managers, one per
   combination, like a cabinet with four drawers:

   ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
                       Native                      Recycle
               +---------------------------+---------------------------+
     host      | NativeMemoryManager       | PMRMemoryManager          |
     (-1)      | new[] / delete[]          | std::pmr pool             |
               +---------------------------+---------------------------+
     device    | GPUNativeMemoryManager    | GPUMemoryManager          |
     (0,1,...) | omp_target_alloc() or     | free lists; pages from    |
               | sycl::malloc_device()     | GPUNativeMemoryManager    |
               +---------------------------+---------------------------+
   ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

   Without GPU offloading, the bottom row does not exist. The classes of the
   bottom row live in tarch::accelerator.


   # Classes

   @dot
   digraph MemoryClasses {
     rankdir=BT;
     node [shape=box, fontsize=10];
     edge [fontsize=9];
     interface [label="AbstractMemoryManager", style=bold];
     native    [label="NativeMemoryManager"];
     pmr       [label="PMRMemoryManager"];
     manual    [label="ManualPooledMemoryManager"];
     gpunative [label="GPUNativeMemoryManager"];
     gpu       [label="GPUMemoryManager"];
     pool      [label="GPUMemoryManager::DevicePool"];
     facade    [label="MemoryManager\n(singleton)", style=bold];
     native    -> interface;
     pmr       -> interface;
     manual    -> interface;
     gpunative -> interface;
     gpu       -> interface;
     pool      -> manual;
     gpu       -> pool      [style=dashed, label="holds", constraint=false];
     pool      -> gpunative [style=dashed, label="gets pages from", constraint=false];
     facade    -> interface [style=dashed, label="owns four"];
   }
   @enddot

   All managers but MemoryManager implement AbstractMemoryManager, and each
   behaves in one way only. ManualPooledMemoryManager is not one of the four
   defaults: it is the bookkeeping behind the device pool, and it can replace
   the host pool (MemoryManager::resetMemoryManager()), e.g. to compare the
   footprints.


   # The path of a request

   @dot
   digraph MemoryRequest {
     rankdir=LR;
     node [shape=box, fontsize=10];
     edge [fontsize=9];
     caller   [label="allocateMemory()\nfreeMemory()"];
     facade   [label="MemoryManager"];
     location [label="location?", shape=diamond];
     hostmode [label="mode?", shape=diamond];
     devmode  [label="mode?", shape=diamond];
     native   [label="NativeMemoryManager"];
     pmr      [label="PMRMemoryManager"];
     gnative  [label="GPUNativeMemoryManager"];
     gpu      [label="GPUMemoryManager"];
     caller -> facade;
     facade -> location;
     location -> hostmode [label="-1"];
     location -> devmode  [label=">=0"];
     hostmode -> native  [label="Native"];
     hostmode -> pmr     [label="Recycle"];
     devmode  -> gnative [label="Native"];
     devmode  -> gpu     [label="Recycle"];
   }
   @enddot

   A block goes back the way it came: pass the location and the mode of its
   allocation to freeMemory() or MemoryManager::free(). Nobody checks this for
   you in release builds.


   # How the pools recycle

   free() of a pooled block does not return it to the system. The block waits
   for the next request of its size:

   ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    allocate(800)        free(a)                   allocate(800)

     system              pool                       pool
       |                   |                          |
       v                   v                          v
     [ a ]  in use       [ a ]  free, size 800      [ a ]  in use again
                                                    no call to the system
   ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

   PMRMemoryManager has to know the size of a block when it gets it back, so it
   puts a small header in front of it. The header is as big as the alignment:

   ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
     +----------------+--------------------------------------+
     | marker | size  |  data, padded to the alignment       |
     +----------------+--------------------------------------+
     ^                ^
     aligned          the pointer which you get, aligned, too
   ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

   ManualPooledMemoryManager cannot write into device memory, so it keeps its
   books on the side: per location, a map of free pages per size and a map of
   the pages in use.


   # Alignment

   The managers of the host align each block to AlignmentOnHeap. Each compiler
   header in tarch/compiler sets its own value, currently 64 bytes everywhere. Pass another power of two to their constructors if
   you need it. Translate libraries and application with -DnoAlignmentOnHeap to
   disable any alignment. On the devices, the alignment is up to OpenMP or
   SYCL.


   # Compile flags

   | flag                                 | effect                                             |
   |--------------------------------------|----------------------------------------------------|
   | -DAlignmentOnHeap=n                  | align data to n bytes (default: per compiler, 64)  |
   | -DnoAlignmentOnHeap                  | no alignment                                       |
   | -DUseManualPooledMemoryManagerForHost | ManualPooledMemoryManager pools for the host instead of PMRMemoryManager |

   Neither flag is an option of configure or CMake: pass them through the
   compiler flags.


   # Who uses what

   | caller                                  | mode                            |
   |-----------------------------------------|---------------------------------|
   | generated data classes of cells, faces  | Recycle, stated                 |
   | exahype2::CellData, exchange buffers    | Recycle                         |
   | temporaries of dslhype(2) host kernels  | Recycle, stated                 |
   | hand-written compute kernels            | Recycle, through the default    |
   | GPU code                                | Recycle, through the default    |

   Why we pool and what we have measured is recorded in the architecture
   decision records in src/tarch/memory/adrs.

   */
  namespace memory {}

  namespace internal {
    void* allocateRawData(std::size_t size, MemoryLocation location, memory::AllocationMode mode);
  } // namespace internal

  /**
   * Allocate memory on the host or on an accelerator
   *
   * A thin layer around tarch::memory::MemoryManager, which picks the manager
   * through location and mode. By default, the data is drawn from a memory
   * pool (memory::AllocationMode::Recycle). Pass memory::AllocationMode::Native
   * to get it from the system.
   *
   * The data has to be released through freeMemory() with the same location
   * and mode.
   *
   * @param count Number of elements to allocate memory for.
   * @param location Host (default) or number of an accelerator.
   * @param mode memory::AllocationMode::Recycle (default) or Native.
   */
  template <class T = double>
  T* allocateMemory(
    std::size_t            count,
    MemoryLocation         location = accelerator::Device::HostDevice,
    memory::AllocationMode mode     = memory::AllocationMode::Recycle
  ) {
    return reinterpret_cast<T*>(internal::allocateRawData(count * sizeof(T), location, mode));
  }

  /**
   * Counterpart of allocateMemory(). Passing in a nullptr is fine, which is
   * important as we use the routine within smart pointers.
   */
  void freeMemory(
    void*                  data,
    MemoryLocation         location = accelerator::Device::HostDevice,
    memory::AllocationMode mode     = memory::AllocationMode::Recycle
  );

  /**
   * @return The smallest multiple of alignment which is not smaller than size.
   */
  std::size_t padSizeToAlignment(std::size_t size, std::size_t alignment);
} // namespace tarch
