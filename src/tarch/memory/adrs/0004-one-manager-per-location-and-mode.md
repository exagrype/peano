# ADR 0004: One memory manager per location and allocation mode

Status: proposed
Date: 2026-12-30

## Context

There were two ways to the memory: `tarch::allocateMemory()` called
`std::aligned_alloc()` itself and used the `MemoryManager` for pooled data only,
while the managers served `AllocationMode::Native` with routines of their own. A
`MemoryLocation` (heap or shared memory) had no effect, next to a device number
which `allocateMemory()` ignored.

## Decision

- `tarch::allocateMemory()` and `freeMemory()` are a thin layer around
  `MemoryManager`. All code allocates through them, GPU code, too. Only
  `copyData()` is called on `MemoryManager`.
- The two routines default to `Recycle`. `MemoryManager` has no defaults, i.e.
  each request to it states location and mode.
- `tarch::MemoryLocation` is an `int`: -1 is the host, numbers from 0 are the
  accelerators. It replaces the enumeration and the device type, for SYCL too.
- A manager behaves in one way only, i.e. `AbstractMemoryManager` has no mode.
  `MemoryManager` takes the mode and owns one manager per location and mode:

  |        | Native                   | Recycle            |
  |--------|--------------------------|--------------------|
  | host   | `NativeMemoryManager`    | `PMRMemoryManager` |
  | device | `GPUNativeMemoryManager` | `GPUMemoryManager` |

- `MemoryManager` is no `AbstractMemoryManager` anymore.
- The managers of main memory align their blocks to `AlignmentOnHeap`. Each
  compiler header in `tarch/compiler` sets its own value, for the time being 64
  everywhere. `noAlignmentOnHeap` leaves it undefined, which disables any
  alignment.
- The compile flag `UseManualPooledMemoryManagerForHost` (off by default) makes
  `ManualPooledMemoryManager` the pool of the host instead of
  `PMRMemoryManager`.
- The singleton is constructed in front of all other static objects
  (`init_priority`), as static objects may now allocate memory through it.

## Consequences

- Compilers which aligned to 16 bytes now align to 64, i.e. pooled blocks and
  the generated data classes can be bigger.
- Hand-written compute kernels pass no mode, i.e. their temporaries now come
  from the pool. This replaces ADR 0001 (decision 2 and 3) and ADR 0002 (the
  default is `Native`). Kernels still decide themselves: they may pass `Native`.
  We have not measured the run time or footprint with pooled hand-written
  kernels.
- `Native` memory of the host comes from the aligned `new[]`, not from
  `std::aligned_alloc()`. Releasing it with `std::free()` or `delete[]` is wrong.
  ADR 0001 names two places which mixed the routines; both are fixed.
- The requirement of ADR 0001 that `Native` stays behind the system's allocator
  is obsolete.
- `allocateMemory()` with a device number now returns device memory. It returned
  host memory before. No caller in the repository relied on this, but
  `exahype2::CellData` had to say explicitly that its arrays are on the host.
- Releasing a pooled device block as `Native` is not reported in debug builds
  anymore, as no manager knows both.
- Native requests pay for two virtual calls. We have not measured this.
- The pooling of the arrays, of which ADR 0001 reports the gains, is unchanged.
