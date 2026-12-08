# ADR 0003: dslhype2 replaces dslhype, which is deprecated

Status: accepted
Date: 2026-12-05

## Context

`exahype2.api` holds two DSLs which translate kernels written in Python into C++:

- `exahype2.api.dslhype` (since 2026-10-02): `Parser`, `SyntaxTree` and
  `translate_dslhype_function()` with `Target`.
- `exahype2.api.dslhype2` (since 2026-11-04, "DSLHyPE rework"): a rewrite with its own
  syntax tree, types and parser, printers for C++, OpenMP target offloading and MLIR, and
  the MLIR function bridges. All recent work went here: the position helpers such as
  `getVolumeCentre()`, MLIR function inlining, the Runge-Kutta Finite Differences.

The schemes move from the first to the second one by one. On 2026-12-05:

| User | DSL |
|---|---|
| `fv.RusanovWithExplicitEuler` | dslhype2 |
| `rkfd4.CentralDifferencesWithRungeKutta`, its kernels in `rkfd4.FD4Kernels` | dslhype2 |
| `fv.InitialConditionsKernel`, `rkfd4.InitialConditionsKernel` | dslhype2 |
| `fv.RusanovWithOptimisticExplicitEuler` | dslhype |
| `rungekutta.LinearCombination` | dslhype |
| tutorial `tutorials/exahype2/31_euler-with-gpus.ipynb` (`Target` only) | dslhype |

Nothing recorded which of the two is current. The names suggest that dslhype2 is a
variant next to dslhype, and the users of dslhype2 import it as
`import exahype2.api.dslhype2 as dslhype`, i.e. the code reads as if it used the old one.
Mixing the two has already broken code: `fv.InitialConditionsKernel` calls
`getVolumeCentre()`, which only dslhype2 knows, and the optimistic Finite Volumes, which
parse this kernel with dslhype, fail with `KeyError: 'getVolumeCentre'`.

## Decision

- **dslhype2 is the DSL of `exahype2.api`.** dslhype is deprecated.
- **New code uses dslhype2 only.** New kernels, constructs, printers and helpers go into
  dslhype2. dslhype gets no new features. It is changed only to keep its remaining
  users working until they move.
- **Kernel sources are written for dslhype2.** If a kernel which several schemes share
  needs a construct that dslhype lacks, the scheme which still uses dslhype moves to
  dslhype2. We do not teach dslhype the construct.
- **dslhype is retired step by step.** Whoever moves a user to dslhype2 removes the parts
  of dslhype which no user needs anymore in the same change. The remaining users use
  all three modules (`Parser`, `SyntaxTree`, `kernels`), so in practice most of
  the package goes with its last user.
- **dslhype2 takes the name back.** Once dslhype has no users, it is deleted and
  `dslhype2` is renamed to `dslhype`. The users which import
  `exahype2.api.dslhype2 as dslhype` then change their import line only.

## Consequences

- The optimistic Finite Volumes cannot generate code until they move to dslhype2. 27 unit
  tests fail for this reason (the `optimistic` variants in `tests/unit`).
- `rungekutta.LinearCombination` and tutorial 31 have to move before dslhype can go.
- Documentation still points at `exahype2.api.dslhype` where dslhype2 is meant, e.g. the
  comments on top of `rkfd4/FD4Kernels.py` and `fv/RusanovWithExplicitEuler.py` and rkfd4
  ADR 0003. They are corrected whenever these files are touched for another reason, and
  at the latest with the rename, after which the name is right again.
- Reviewers reject changes which add functionality to dslhype. Audits (such as
  `peano:cpp-outsourcing-audit`) do not propose changes to it, apart from its removal.
- Until the rename, two packages with nearly the same name exist. A reader who sees
  `dslhype.` in a scheme checks the import line to know which one it is.
