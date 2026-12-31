# ADR 0003: A retry keeps the collector active for one more time step

Status: proposed
Date: 2026-12-01

## Context

If the box is too small, the finder needs data beyond the collected region: the horizon
comes closer to the edge of the data than the interpolation support, or the Newton
iteration moves the surface out of the data. With a fixed interval between collections, the
next attempt comes one interval later, with a box that may still be too small.

`exahype2::runSimulation()` never runs two plot phases in a row: after a plot phase, it runs
at least one time step. A plotter is active as long as its `is<Name>Active()` holds, and
`finish<Name>()` moves it on to the next output time.

## Decision

- With `CollectRegion(retry=True)` (single black hole, blocking search), a search which
  needs more data grows the box right away: to the size the horizon needs if it was found,
  by 50 % otherwise, at most `max_half_width`. The tracker then sets
  `RegionBuffer::requestRetry()`.
- The collector skips `finish<Name>()` while a retry is requested. The plotter stays
  active, so the main loop runs one time step and then the plot phase once more, which
  collects the larger box. At most `max_retries` retries follow each other.
- A retry keeps the velocity of the puncture: over one time step, the noise of the position
  fit dominates the difference of the positions.

## Consequences

- The retry does not need any change of `exahype2::runSimulation()`.
- The retried collection is one time step later than the requested output time. Its line
  in the output file carries the retry number.
- An asynchronous search ends after the time step has started, so it cannot ask for a
  retry. `CollectRegion` refuses this combination.
