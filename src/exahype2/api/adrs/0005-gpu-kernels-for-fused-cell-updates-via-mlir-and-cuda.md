# ADR 0005: Fused cell updates run on Nvidia GPUs through MLIR, LLVM and the CUDA driver

Status: proposed
Date: 2027-01-01

## Context

Stateless tasks kernels (`peano4/api/taskgraph/adrs/0007`) process the batches which pay off on a
GPU. The Accelerator path of the MLIR kernels needs `dslhype-opt` and Polygeist, which are
not part of the repository, and the machine on which this was developed has neither the
CUDA toolkit nor an OpenMP or SYCL offloading compiler. It has an LLVM with the NVPTX
back-end and the CUDA driver.

## Decision

A `KernelFusion.StatelessTasks` configuration with `Target.Accelerator` and `OutputLanguage.MLIR` of
`fv.RusanovWithExplicitEuler` is realised by `exahype2.api.dslhype2.cuda` when the code is
generated:

- The serial MLIR kernel with flattened layout is lowered to LLVM IR.
- The PDE terms are compiled by clang for `nvptx64` against a shim header
  (`exahype2/cuda/device/DeviceShim.h`) and linked to the kernel, together with a launch
  routine which hands one patch to each thread. llc emits PTX.
- Temporaries, which the kernel allocates on the heap, are rewritten into the local memory
  of the thread, or into a global scratch buffer if they exceed 64 KiB.
- The generated code holds the PTX and hands it to `exahype2::cuda::PatchKernel`, which
  opens the CUDA driver at run time.

The user picks both kernels: the single task kernel (`KernelFusion.SingleTask`) and,
optionally, a stateless tasks kernel (`KernelFusion.StatelessTasks`), which processes all patches of a
set of fused tasks at once. Without a stateless tasks kernel, Peano loops over the tasks of a set,
and each one calls the single task kernel. The single task kernel also takes over, once per
task, for a set of one task (a launch costs far more than one host kernel), and for a set on
the host if the stateless tasks kernel needs a device.

The generic loop is the better choice for the CCZ4 equations on the CPU. For the single black
hole (Finite Volumes, 3d patches of 6^3, 19683 cells, no AMR, release, 8 threads,
i9-10885H with 16 MB of shared last-level cache), a time step with stateless tasks kernels for sets
of 16 patches took 10 to 14 s, against 5 to 8 s without fusion. The generated C++ kernel
completes each operation for all patches of a set before it starts the next one, and needs
1.8 MB of temporaries per patch. The same build with one kernel call per patch took 5 to 6 s,
had 4.8 times fewer last-level cache misses and moved 2.3 to 2.9 times less data from and to
main memory (`perf stat`, two runs each). The Euler equations in 2d have small patches and
did not show this.

## Consequences

- PDE terms have to be stateless, and may use arithmetics, `std::sqrt`, `std::abs`,
  `std::min` and `std::max` only. The solver must not have auxiliary variables.
- The machine which generates the code needs the LLVM tools (`PEANO_LLVM_DIRECTORY`,
  default `/usr/lib/llvm-20/bin`). The generated code needs the CUDA driver only.
- One thread per patch leaves the inner loops serial, i.e. a batch has to hold as many
  patches as the GPU has threads before it is used well.
- The device number of the orchestration is the CUDA device number.
- Knobs: the number of tasks to fuse (orchestration), and at run time
  `PEANO_CUDA_THREADS_PER_BLOCK`; at generation time `PEANO_CUDA_ARCHITECTURE` (default
  `sm_75`) and `PEANO_CUDA_TEMPORARIES=global`.

## Measurements

Euler, Finite Volumes, 2d, patches of 9x9 volumes (the benchmark's default), 6561 cells,
laptop with RTX 2060 Max-Q and 8 cores; one host thread, time per patch:

| kernel | batch | us per patch |
|---|---|---|
| host, C++ | 1 or 256 | 5.1 |
| host, MLIR | 1 or 256 | 13.2 |
| GPU | 64 | 23 |
| GPU | 256 | 15 |
| GPU | 1024 | 6.4 |

A launch of one patch takes 1 ms. On this card, whose double precision performance is low,
the GPU is hence worth about one CPU core, and the eight cores are about ten times faster
than the GPU. Temporaries in local memory instead of global memory gain some 10 percent
(8 host threads). Not measured: 3d throughput, other cards, MPI.

Whole time steps do not get faster yet. With 8 host threads, 6561 cells and batches of 64 to
1024, a first series took 0.41 to 0.43 s per time step with CPU or GPU updates, with and
without fusion. In two repetitions, the GPU was slower (0.55 to 0.67 s against 0.43 s for the
CPU with fusion). The timings on this laptop scatter a lot.
