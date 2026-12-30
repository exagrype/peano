# ADR 0003: An interface for memory managers, with a standard pool for main memory

Status: proposed. ADR 0004 replaces the interface and the class table below; the
standard pool and the measurements stand.
Date: 2026-12-23

## Context

`tarch::memory::MemoryManager` kept free lists of its own behind a single lock
(ADR 0001), and `GPUMemoryManager` was its subclass. The C++ standard library
offers a pool for main memory.

## Decision

All managers implement `AbstractMemoryManager`, which has routines with and
without a device argument:

| class                       | role                                                                   |
|-----------------------------|------------------------------------------------------------------------|
| `MemoryManager`             | what most code uses; delegates by device to the next two               |
| `PMRMemoryManager`          | main memory, `std::pmr::synchronized_pool_resource`                    |
| `GPUMemoryManager`          | device memory; holds a `ManualPooledMemoryManager` for the bookkeeping |
| `ManualPooledMemoryManager` | the former free lists; baseline for measurements                       |

- `MemoryManager` is the only singleton. It owns one manager for the host and one
  for the devices.
- `resetMemoryManager()` replaces either of them, e.g. to return to
  `ManualPooledMemoryManager`.
- Code calls `MemoryManager` only, for devices, too. `copyData()` is part of the
  interface and a plain `memcpy` in the managers of main memory.
- `GPUMemoryManager` cannot use the standard pool: that writes its bookkeeping
  into the memory which it manages, which fails for device memory.
- The standard pool needs the size of a block to release it. A header of
  `AlignmentOnHeap` bytes in front of each block holds it.
- With SYCL, there is no device number of the host, i.e. host memory is served by
  the routines without a device only.
- A manager which serves one side only fails in the routines of the other one.

## Measurements

Stand-alone benchmark, not an application: each thread allocates 256 blocks of
24,000, 160,000 and 800,000 bytes, then frees its own ones or those of another
thread; 200 rounds. icpx 2024.2 with `-xHost -O3`, libstdc++ of GCC 15, median of
5 runs. Time per allocation plus free, and memory held at the end.

| threads | freed by     | ManualPooledMemoryManager | PMRMemoryManager   |
|---------|--------------|---------------------------|--------------------|
| 2       | same thread  | 0.66 us,   159 MiB        | 0.27 us,   456 MiB |
| 2       | other thread | 0.64 us,   159 MiB        | 0.51 us,   456 MiB |
| 8       | same thread  | 0.92 us,   638 MiB        | 0.28 us,  1826 MiB |
| 8       | other thread | 0.94 us,   638 MiB        | 0.62 us,  1826 MiB |

With `max_blocks_per_chunk` of 4 or 16 instead of the default, 8 threads need
some 1400 MiB (one run each). We have not adopted this.

## Consequences

- The pool is faster in this benchmark, but it holds 2.9 times the memory.
  ADR 0001 has introduced a pool to lower the footprint, i.e. this decision
  must not be accepted before an application (the single black hole of ADR 0001)
  shows that footprint and run time are acceptable.
- The footprint is probably due to the coarse block sizes (the header pushes a
  block whose size is a power of two into the next class) and to the pools per
  thread. We have not separated these effects.
- The sum which `MemoryManager::getAllocatedMemory()` returns covers host and
  devices.
- Blocks of more than 4 MiB are not recycled.
- `clear()` releases memory only if no block is in use, and it is not
  thread-safe anymore.
- The counters of the bytes in use are atomics shared by all threads. On gi001,
  they cost about 4% of the step time of the single black hole on 16 and about
  10% on 32 threads (two runs each, one at 32 threads for the variant without
  counters). We therefore keep them only in builds with `PeanoDebug>=1` or
  `TrackStatistics` (macro `MemoryUsageStatistics`). Elsewhere,
  `getUsedMemory()` is not declared and `clear()` does nothing.
- The behaviour depends on the standard library. We have looked at GCC's only.
