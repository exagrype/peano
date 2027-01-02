from enum import Enum
from dataclasses import dataclass

"""!

Target specifies the final architecture that will be used.
TODO: This file will later include variants to control which MLIR passes are used, and which backends

"""
class Target(Enum):
    Serial = 0
    Multicore = 1
    Accelerator = 2

class OutputLanguage(Enum):
    CPP = 0
    MLIR = 1

class MemoryLayout(Enum):
    """!

    Layout of the 2D arrays which a generated kernel works on

    A 2D array (one entry per cell/patch, each holding the unknowns of that patch) is either
    nested, i.e. a 1D array of pointers to 1D arrays of doubles, or flattened, i.e. one 1D array
    of doubles. The layout decides this independently for two groups of arrays:
    the input and output patches of the kernel (`QIn` and `QOut` in the cell data), and the
    temporaries which the kernel creates itself. All variants are arrays of structures (AoS).

    | Variant | `QIn`, `QOut` | Temporaries | Cell data container (C++ / MLIR) | Kernel namespace suffix |
    |---------|---------------|-------------|----------------------------------|-------------------------|
    | `AoS_AllNested` | nested | nested | `exahype2::CellData` / `exahype2::MLIRCellDataNested` | `nested` |
    | `AoS_CellDataNested_TemporariesFlattened` | nested | flattened | `exahype2::CellData` / `exahype2::MLIRCellDataNested` | `cell_data_nested_temporaries_flattened` |
    | `AoS_CellDataFlattened_TemporariesNested` | flattened | nested | `exahype2::CellDataFlattened` / `exahype2::MLIRCellDataFlattened` | `cell_data_flattened_temporaries_nested` |
    | `AoS_AllFlattened` | flattened | flattened | `exahype2::CellDataFlattened` / `exahype2::MLIRCellDataFlattened` | `flattened` |

    **Remarks**

    - Flattened temporaries need fewer allocations, as one array replaces one array of pointers plus
      one allocation per entry. They also avoid indirect memory accesses. This combination is usually beneficial, and it also makes
      MoveMemRefAllocationsToStart and ReuseMemRefAllocations more effective. However, you pay a price:
      To eliminate nested data structures with indirect memory accesses, data has to be copied around prior to a kernel invocation.
    - Flattened `QIn` and `QOut` do not match the nested arrays which Peano's
      data management hands over. The cell update then copies the patches into the flattened
      container before the kernel runs (`UpdateCellWithDataMovement`), i.e. you pay additional transfers.
    - The accelerator target (`Target.Accelerator`) in C++ uses `exahype2::CopyCellDataGPU` as container
      whatever the layout; the layout still selects whether the arrays are nested or flattened.
    - The default of `construct_kernel_configuration_case()` is `AoS_CellDataNested_TemporariesFlattened`.
      The numerical schemes start with `AoS_AllNested` and use `AoS_AllFlattened` for the kernels of the initial conditions.

    """
    AoS_AllNested = 0
    AoS_CellDataFlattened_TemporariesNested = 1
    AoS_CellDataNested_TemporariesFlattened = 2
    AoS_AllFlattened = 3

@dataclass(frozen=True)
class IncludeMLIRFunctions:
    input_file: str

    def __str__(self):
        return f"include-mlir-functions{{mlir-file=\"{self.input_file.split(".")[0]}_clean.mlir\" filename-being-modified=\"$<\"}}"

@dataclass(frozen=True)
class InlineFunctions:
    def __str__(self):
        return "inline"

@dataclass(frozen=True)
class MoveMemRefAllocationsToStart:
    def __str__(self):
        return "move-memref-allocations-to-start"
    
@dataclass(frozen=True)
class ReuseMemRefAllocations:
    max_allocation_size: int
    def __str__(self):
        return f"reuse-memref-allocations{{max-allocation-size={self.max_allocation_size}}}"

# This pass is never enabled directly by the user, it exists to facilitate
# other passes
@dataclass(frozen=True)
class LowerAffineToScf:
    def __str__(self):
        return "lower-affine"

MLIRPass = IncludeMLIRFunctions \
         | InlineFunctions \
         | MoveMemRefAllocationsToStart \
         | LowerAffineToScf \
         | ReuseMemRefAllocations

class KernelFusion(Enum):
    """!

    What a kernel of a configuration processes

    - SingleTask: The kernel processes the data of one task. This task might
      have side effects.
    - StatelessTasks: The kernel processes all tasks, i.e. a whole set of
      them in one call. It is optional.
      Without it, Peano loops over the tasks of a set, and each one calls the
      SingleTask kernel.

    The key says nothing about the target or the output language of a kernel,
    i.e. whether it runs on the CPU or a GPU and whether it is generated
    through MLIR.
    
    The key also says nothing about to which degree task fusion is actually 
    employed. This is, you might want to write a kernel for StatelessTasks
    which executes the tasks one by one on the host if the number of tasks is
    relatively small and only offloads big chunks to the GPU. This all 
    aligns with @ref documentation_tarch_task_fusion_strategies. 

    """

    SingleTask = 0
    StatelessTasks = 1

# A configuration specified, in order, the type of target device, whether the kernel should
# use the stateless variant if possible, the output language, the memory layout, and a list
# of passes that should be enabled. This final option is ignored if the output language is not
# MLIR.
KernelConfiguration = dict[KernelFusion, tuple[Target, bool, OutputLanguage, MemoryLayout, list[MLIRPass]]]
# This function is convenient when a configuration case is close to the defaults
def construct_kernel_configuration_case(target: Target = Target.Serial, stateless: bool = False, output_language: OutputLanguage = OutputLanguage.CPP, memory_layout: MemoryLayout = MemoryLayout.AoS_CellDataNested_TemporariesFlattened, mlir_passes: list[MLIRPass] = []):
    return (target, stateless, output_language, memory_layout, mlir_passes)