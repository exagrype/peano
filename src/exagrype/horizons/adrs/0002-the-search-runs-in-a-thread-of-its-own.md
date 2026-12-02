# ADR 0002: The asynchronous horizon search runs in a thread of its own

Status: proposed
Date: 2026-12-01

## Context

A search of the finder takes a few seconds with `lMax` 6 and about 50 s with `lMax` 12 on
the region of the single black hole benchmark. During a blocking search, all ranks wait at
the end of the plot sweep. The search only needs the collected region, which is a copy, so
the simulation could go on meanwhile.

Peano runs its work through `tarch::multicore` tasks, and the code waits for its tasks at
the end of each sweep. A horizon search as such a task would either block the next sweep or
occupy one of the workers of the pool for the whole search.

## Decision

- With `CollectRegion(async_search=True)`, `HorizonTracker` runs the search of the global
  master in a `std::thread`. It is the only thread outside of `tarch::multicore` in
  ExaGRyPE.
- At most one search runs at a time. A collection first waits for the previous search, so
  the searches run in order and each one starts from the surfaces of the previous one, as
  in the blocking mode. The search works on its own copy of the region and never calls
  MPI. It only touches the shared state through `RegionBuffer::requestHalfWidth()`, which
  takes effect between two sweeps.
- The destructor of the `HorizonTracker` singleton waits for the last search when the
  program ends.

## Consequences

- Measured on one cluster node with two 16-core Intel Xeon processors, the simulation
  stopped for 0.2 s in total with the asynchronous search, against 46 to 793 s with the
  blocking one. The run times went down by 2 to 7 % with `lMax` 6 and by 42 % with `lMax`
  12 (1029 s instead of 1783 s, four ranks with eight threads each). The horizons were
  identical in both modes and with 1, 2, 4 and 8 ranks.
- The search shares the cores with the simulation, so it takes a little longer than a
  blocking one.
- An asynchronous search resizes the box one collection later than a blocking one, and it
  cannot trigger a retry (ADR 0003).
