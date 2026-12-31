# ADR 0002: Native data management pools its arrays, compute kernels decide themselves

Status: accepted. ADR 0004 changes the default of `tarch::allocateMemory()` to
`Recycle`.
Date: 2026-12-01

## Context

`tarch::memory::MemoryManager` (ADR 0001) lowers the memory footprint if the arrays
of cell and face data come from it. For the temporaries of compute kernels, no single
answer exists: whether pooling pays off depends on the task graph (ADR 0001).

## Decision

The rules below cover the native C++ code of Peano and its extensions such as
ExaHyPE, and the C++ which the Python API generates for the data management.

1. **Data management** means the code which creates, copies, moves and destroys the
   data of grid entities: the generated data classes, the containers which the
   generated observers instantiate, the stacks and the data exchange. If it allocates
   an array of plain data at run time, it picks the pool:

       tarch::allocateMemory<T>(count,
         tarch::accelerator::Device::HostDevice, tarch::memory::AllocationMode::Recycle);
       tarch::freeMemory(pointer,
         tarch::accelerator::Device::HostDevice, tarch::memory::AllocationMode::Recycle);

2. **Compute kernels** (patch and DG kernels, Riemann solvers, reconstruction,
   interpolation and restriction, linear algebra, and what the DSLs generate for them)
   decide themselves how they handle their memory: the stack, scratch memory,
   `new[]`, `tarch::allocateMemory()` without a mode, or the pool if measurements
   justify it. We do not change them along with the data management.

The generators of host kernels (dslhype, dslhype2) have decided to pool their
temporaries (ADR 0001).

The default of `tarch::allocateMemory()` is `AllocationMode::Native`, i.e. nothing
ends up in the pool without saying so.

The first rule does not cover element types which need a constructor or destructor
(`tarch::allocateMemory()` returns raw memory), single objects, standard containers,
memory of third-party libraries, one-off setup code, and device memory.

Code calls the two `tarch` routines or, e.g. for `copyData()`, the `MemoryManager`
singleton. Both cover all memory locations and backends (ADR 0004).

We apply the rules to new code and to code which we change for another reason. Which
allocations use the pool today is listed in ADR 0001.

## Consequences

- A pointer is released with the mode of its allocation. The class which allocates
  pooled data also releases it. We do not hand over the ownership of pooled data to
  code which releases it in another way (ADR 0001 on how far this is detected).
- The pool keeps blocks by their exact size. Arrays whose size changes from call to
  call let the pool grow. Check such code, e.g. with
  `MemoryManager::getAllocatedMemory()`.
- Kernels can be tuned independently of Peano. The flip side: nothing forces them to
  handle memory well, and whoever changes a task graph has to check them again.
