---
name: peano:cpp-outsourcing-audit
description: Audit the Python APIs under src/ (exahype2.api, peano4.api incl. toolbox, toolbox/*/api, exagrype.api) for C++ logic that is emitted as string/Jinja templates but could live in plain C++ functions or templates which the Python then only calls, like exagrype/api/CCZ4Solver.py delegating to exagrype/ccz4/Kernels.h. Use when the user asks which generated C++ could be outsourced into the C++ libraries, asks for a code-generation audit, or after a major change, when the SessionEnd hook of a background job starts it.
allowed-tools: [Bash, Read, Grep, Glob]
---

# C++ outsourcing audit

Peano's Python APIs generate C++. Some of that generation is genuine (it
depends on which solvers, PDE terms, data or steps exist), but much of it is
fixed logic pasted into strings where only a name or a constant varies. Such
logic belongs in the C++ libraries as a function or template, so the Python
emits a one-line call. The reference pattern is `src/exagrype/api/CCZ4Solver.py`:
the PDE terms are one-line calls into `exagrype::ccz4::*` from
`src/exagrype/ccz4/Kernels.h`.

This is a read-only analysis. Never edit source files as part of it.

## Scope

- In: `src/exahype2/api`, `src/peano4/api` (including `toolbox/`),
  `src/toolbox/*/api`, `src/exagrype/api`.
- Out: the legacy `python/` tree and `mghype` (never propose changes there),
  and generated output (`repositories/`, `observers/`, `vertexdata/`,
  `celldata/`, `globaldata/` of tests/tutorials).

## Steps

1. Census. From the repository root run
   ```
   find src/exahype2/api src/exagrype/api src/peano4/api src/toolbox/*/api -name "*.py" \
     | xargs python3 .claude/skills/cpp-outsourcing-audit/embedded_cpp_census.py | tail -40
   ```
   It lists the files with the most C++ inside Python strings. It also counts
   docstrings that quote C++, so read each hotspot before judging it.
2. Duplicates. Diff sibling action sets across schemes, e.g.
   `src/exahype2/api/fv/actionsets/X.py` against
   `src/exahype2/api/rkfd4/actionsets/X.py`, and look for templates which
   appear in several files (grep for a distinctive line of C++).
3. Before proposing a new function, check whether the C++ side already has
   one (e.g. `src/exahype2/fv/BoundaryConditions.h`, `src/exahype2/fv/PatchUtils.h`,
   `src/exahype2/fd/`, `src/toolbox/particles/`, `src/tarch/mpi/`).
4. Classify every candidate:
   - **Outsource**: fixed control flow; only types, names or constants
     vary. Types become template parameters, names become arguments,
     differing extra arguments become a variadic pack, user code becomes a
     functor.
   - **Keep in Python**: DSLHyPE kernels (`FD4Kernels.py`, the Rusanov
     kernels, `rungekutta/LinearCombination.py`), which are DSL on purpose so
     they can be retargeted; code whose shape depends on the registered PDE
     terms, solvers, steps or data (kernel-call builders, solver class
     declarations, solver repository, task-graph wiring, Makefile).
   - **Python-side duplication**: identical Python generator code in several
     classes. Report it separately; the fix is a shared Python helper, not C++.
5. Print the report (see below) on the terminal.

## Report

Print the report as your final answer on the terminal. Do not write it
into a file. Contents, in this order:

1. One-paragraph outcome: number of candidates and biggest win.
2. Candidates ranked by value (high / medium). Per candidate: file and line
   (`path:line`), what the C++ does, proposed C++ function/template name and
   signature, and why it is safe to move.
3. Python-side duplications.
4. Deliberately kept in Python, one line each.
5. Suggested order of work.

Use plain language and short paragraphs. Do not invent line numbers: grep for them.
