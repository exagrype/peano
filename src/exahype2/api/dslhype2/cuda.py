# This file is part of the ExaHyPE2 project. For conditions of distribution and
# use, please see the copyright notice at www.peano-framework.org
"""!

Compile a DSLHyPE kernel over many patches for Nvidia GPUs

The kernel takes the MLIR route: DSLHyPE emits the kernel with a flattened
memory layout, mlir-opt and mlir-translate turn it into LLVM IR, clang compiles
the PDE terms of the solver and a launch routine for the same device, and llc
emits PTX for the linked module. The PTX is embedded into a C++ file of the
generated code, which hands it to the CUDA driver at run time
(@ref exahype2::cuda::PatchKernel). Neither the CUDA toolkit nor an offloading
compiler is required, but the LLVM tools including the NVPTX back-end have to
be installed on the machine which generates the code.

The launch routine maps each patch onto one GPU thread.

"""

import os
import re
import shutil
import subprocess
import tempfile

import exahype2.api.dslhype2 as dslhype
from exahype2.api import MemoryLayout, OutputLanguage, Target

_DEFAULT_LLVM_DIRECTORY = "/usr/lib/llvm-20/bin"
"""! Where the LLVM tools are searched for if PEANO_LLVM_DIRECTORY is not set"""

_GPU_ARCHITECTURE = "sm_75"
"""! Default target, overwritten by the environment variable PEANO_CUDA_ARCHITECTURE"""

_SCRATCH_MARKER = "PEANO_SCRATCH"

_ENTRY_NAME = "peanoBatchKernel"

_MAXIMUM_LOCAL_MEMORY = 64 * 1024
"""!
Bytes per thread. The driver reserves the local memory for all threads which
the GPU can hold at the same time, i.e. a multiple of this on the whole card.
"""


def _tool(name: str) -> str:
    directory = os.environ.get("PEANO_LLVM_DIRECTORY", _DEFAULT_LLVM_DIRECTORY)
    for candidate in [os.path.join(directory, name), shutil.which(name)]:
        if candidate and os.path.exists(candidate):
            return candidate
    raise Exception(
        f"GPU code generation needs the LLVM tool {name}. Install LLVM with the "
        "NVPTX back-end and set PEANO_LLVM_DIRECTORY to its bin directory"
    )


def _run(command: list, **kwargs) -> str:
    result = subprocess.run(command, capture_output=True, text=True, **kwargs)
    if result.returncode != 0:
        raise Exception(
            f"GPU code generation failed: {' '.join(command)}\n{result.stderr[-4000:]}"
        )
    return result.stdout


def _device_source(
    solver, dimensions: int, bridges: str, kernel_symbol: str, pde_terms: list
) -> str:
    """!
    C++ code which is compiled for the device and linked to the MLIR kernel
    """
    namespace = solver.numerical_scheme.kernel_namespace
    # Memory which the kernel hands to a bridge has to be visible to the optimiser
    bridges = re.sub(
        r"^void ", "__attribute__((always_inline)) void ", bridges, flags=re.M
    )
    # MLIR passes integers of type index with 64 bits, which the host ABI forgives
    # but which the optimiser of the device code does not
    bridges = re.sub(
        r"\bint (normal|numberOfGridCellsPerPatchPerAxis)\b",
        r"std::int64_t \1",
        bridges,
    )
    methods = {}
    for term in pde_terms:
        if term.stateless and term.NAME in (
            "flux",
            "maxEigenvalue",
            "nonconservativeProduct",
            "volumetricSource",
        ):
            methods[term.NAME] = f"""
    static void {term.NAME}({term.SIGNATURE}, ::exahype2::Solver::Offloadable) {{
{term.implementation}
    }}
"""
    return f"""#include "DeviceShim.h"

namespace {"::".join(namespace)} {{
  struct Abstract{solver.name} {{
    static constexpr int NumberOfUnknowns = {solver.unknowns};
    static constexpr int NumberOfAuxiliaryVariables = {solver.number_of_auxiliary_variables};
{"".join(methods.values())}
  }};
}}

{bridges}

struct MemRef1D {{
  double* allocated;
  double* aligned;
  long    offset;
  long    sizes[1];
  long    strides[1];
}};

struct MemRef2D {{
  double* allocated;
  double* aligned;
  long    offset;
  long    sizes[2];
  long    strides[2];
}};

// Layout of ::exahype2::MLIRCellDataFlattened
struct PatchData {{
  MemRef2D QIn;
  MemRef2D QOut;
  MemRef2D cellCentre;
  MemRef2D cellSize;
  MemRef1D t;
  MemRef1D dt;
  MemRef1D maxEigenvalue;
  long     numberOfCells;
}};

extern "C" void {kernel_symbol}(void* patchData);

static inline MemRef1D view(double* data) {{
  return {{data, data, 0, {{1}}, {{1}}}};
}}

static inline MemRef2D view(double* data, long stride) {{
  return {{data, data, 0, {{1, stride}}, {{stride, 1}}}};
}}

extern "C" __attribute__((nvptx_kernel)) void {_ENTRY_NAME}(
  double* QIn, double* QOut, double* cellCentre, double* cellSize, double* t, double* dt, double* maxEigenvalue,
  char* scratch, long inputStride, long outputStride, long scratchPerCell, long numberOfCells
) {{
  const long cell = static_cast<long>(__nvvm_read_ptx_sreg_ctaid_x()) * __nvvm_read_ptx_sreg_ntid_x()
    + __nvvm_read_ptx_sreg_tid_x();
  if (cell < numberOfCells) {{
    // The marker tells the code generator where the scratch memory of the thread starts
    asm volatile("// {_SCRATCH_MARKER} %0" :: "l"(scratch + cell * scratchPerCell));
    PatchData patchData;
    patchData.QIn           = view(QIn + cell * inputStride, inputStride);
    patchData.QOut          = view(QOut + cell * outputStride, outputStride);
    patchData.cellCentre    = view(cellCentre + cell * Dimensions, Dimensions);
    patchData.cellSize      = view(cellSize + cell * Dimensions, Dimensions);
    patchData.t             = view(t + cell);
    patchData.dt            = view(dt + cell);
    patchData.maxEigenvalue = view(maxEigenvalue + cell);
    patchData.numberOfCells = 1;
    {kernel_symbol}(&patchData);
  }}
}}
"""


def _replace_heap_allocations(ir: str) -> tuple:
    """!

    Give the temporaries of the kernel a place in device memory

    The kernel allocates its temporaries on the heap. Once it is inlined into
    the launch routine, the sizes are constants, and each thread processes one
    patch only. We hence replace each allocation and remove the frees. By
    default, the temporaries go into the local memory of the thread, which the
    hardware interleaves between the threads of a warp, i.e. their accesses
    coalesce. If they are bigger than the limit for local memory, or if the
    environment variable PEANO_CUDA_TEMPORARIES is set to global, they are
    placed in the thread's chunk of a scratch buffer in global memory.

    ## Returns:

    The new LLVM IR, the number of bytes of scratch memory per patch and the
    number of bytes of local memory per thread.

    """
    allocation_pattern = (
        r"\s*(%[\w.]+) = [^@]*\bcall [^@]*ptr @malloc\(i64 (?:noundef )?(\d+)\)"
    )
    sizes = [
        (int(match.group(2)) + 15) // 16 * 16
        for match in re.finditer("^" + allocation_pattern, ir, re.M)
    ]
    use_local_memory = (
        sum(sizes) <= _MAXIMUM_LOCAL_MEMORY
        and os.environ.get("PEANO_CUDA_TEMPORARIES", "local") != "global"
    )
    marker = re.search(
        r'call void asm sideeffect "// '
        + _SCRATCH_MARKER
        + r' \$0", "l"\(ptr (?:noundef )?(%[\w.]+)\)',
        ir,
    )

    offset = 0
    lines = []
    declarations = []
    for line in ir.split("\n"):
        allocation = re.match(allocation_pattern, line)
        if allocation:
            size = (int(allocation.group(2)) + 15) // 16 * 16
            if use_local_memory:
                # Allocas have to be in the entry block to be of static size
                name = f"%peano.temporary{len(declarations)}"
                declarations.append(f"  {name} = alloca [{size} x i8], align 16")
                lines.append(
                    f"  {allocation.group(1)} = getelementptr i8, ptr {name}, i64 0"
                )
            else:
                assert (
                    marker
                ), "GPU code generation: kernel allocates memory without scratch"
                lines.append(
                    f"  {allocation.group(1)} = getelementptr i8, ptr {marker.group(1)}, i64 {offset}"
                )
                offset += size
        elif not re.match(r"\s*(?:\w+ )*call void @free\(", line):
            lines.append(line)

    if declarations:
        entry = next(
            i
            for i, line in enumerate(lines)
            if line.startswith("define ") and f"@{_ENTRY_NAME}(" in line
        )
        # Behind the label of the entry block, if it has one
        position = entry + 2 if lines[entry + 1].endswith(":") else entry + 1
        lines[position:position] = declarations

    result = "\n".join(lines)
    assert not re.search(r"call [^\n]*@(malloc|free)\(", result), (
        "GPU code generation: the kernel allocates memory whose size is not known "
        "at compile time"
    )
    return result, offset, sum(sizes) if use_local_memory else 0


def _compile_to_ptx(workdir: str, mlir_file: str, device_source: str, dimensions: int):
    """!
    ## Returns:

    PTX, number of bytes of scratch memory per patch and number of bytes of
    local memory per thread.
    """
    architecture = os.environ.get("PEANO_CUDA_ARCHITECTURE", _GPU_ARCHITECTURE)
    shim_directory = os.path.join(
        os.path.dirname(os.path.realpath(__file__)), "..", "..", "cuda", "device"
    )
    source_file = os.path.join(workdir, "device.cpp")
    with open(source_file, "w") as file:
        file.write(device_source)

    pipeline = dslhype.construct_mlir_pipeline(Target.Serial, [])
    pipeline = pipeline.replace("mlir-opt", _tool("mlir-opt"), 1).replace(
        "$<", mlir_file
    )
    kernel_ir = _run(
        [
            "bash",
            "-c",
            f"set -o pipefail; {pipeline} | {_tool('mlir-translate')} --mlir-to-llvmir",
        ]
    )
    kernel_file = os.path.join(workdir, "kernel.ll")
    with open(kernel_file, "w") as file:
        # The target comes from the device code. The kernel has to be inlined into
        # the launch routine, as the sizes of its temporaries are only constants there
        kernel_ir = "\n".join(
            line for line in kernel_ir.split("\n") if not line.startswith("target ")
        )
        file.write(
            re.sub(
                r"^(define [^{]*?)( ?\{)$", r"\1 alwaysinline\2", kernel_ir, flags=re.M
            )
        )

    device_file = os.path.join(workdir, "device.bc")
    _run(
        [
            _tool("clang++"),
            "--target=nvptx64-nvidia-cuda",
            f"-march={architecture}",
            "-nocudalib",
            "-nocudainc",
            "-nostdlibinc",
            "-std=c++17",
            "-O2",
            "-ffp-contract=on",
            "-fno-exceptions",
            "-fno-rtti",
            f"-DDimensions={dimensions}",
            f"-I{shim_directory}",
            "-emit-llvm",
            "-c",
            source_file,
            "-o",
            device_file,
        ]
    )

    linked_file = os.path.join(workdir, "linked.bc")
    _run([_tool("llvm-link"), device_file, kernel_file, "-o", linked_file])
    optimised_file = os.path.join(workdir, "optimised.ll")
    _run(
        [
            _tool("opt"),
            "-passes=internalize,default<O3>",
            f"-internalize-public-api-list={_ENTRY_NAME}",
            "-inline-threshold=1000000",
            "-S",
            linked_file,
            "-o",
            optimised_file,
        ]
    )
    with open(optimised_file) as file:
        ir, scratch_per_cell, local_memory = _replace_heap_allocations(file.read())
    final_file = os.path.join(workdir, "final.ll")
    with open(final_file, "w") as file:
        file.write(ir)
    ptx = _run(
        [
            _tool("llc"),
            "-march=nvptx64",
            f"-mcpu={architecture}",
            # stacksave and stackrestore of inlined routines need PTX 7.3
            "-mattr=+ptx78",
            "-O3",
            final_file,
            "-o",
            "-",
        ]
    )
    undefined = re.findall(r"^\.extern \.func[^\n]*?(\w+)\s*$", ptx, re.M)
    assert not undefined, (
        f"GPU code generation: {undefined} are not available on the device. PDE terms "
        "can use arithmetics and std::sqrt, std::abs, std::min and std::max only"
    )
    return ptx, scratch_per_cell, local_memory


def cuda_function_name(function_name: str) -> str:
    """!

    Name of the C++ function which @ref generate_cuda_kernel() generates

    ## Arguments:

    @param function_name: str
      Name of the host kernel.

    """
    return f"{function_name}Cuda"


def generate_cuda_kernel(
    solver,
    function,
    dimensions: int,
    function_map: dict,
    external_variables: dict,
    output_file_name: str,
    function_name: str,
    output_directory: str,
) -> str:
    """!

    Generate a GPU kernel which processes a set of patches

    The kernel becomes the function `<cuda_function_name()>(patchData, inputStride,
    outputStride, device)` in the namespace `<kernel namespace>::cuda` of the
    solver. It has the declaration in `kernels/<output_file_name>.h`.

    ## Arguments:

    @param function:
      DSLHyPE function which takes an exahype2::CellData object.

    @param output_directory: str
      Directory the generated files are written into (below kernels/).

    ## Returns:

    Name of the C++ file, relative to output_directory, which has to be
    compiled.

    """
    memory_layout = MemoryLayout.AoS_AllFlattened
    cell_data_type = dslhype.construct_cell_data_type(
        dimensions, Target.Serial, OutputLanguage.MLIR, memory_layout
    )
    namespace = solver.numerical_scheme.kernel_namespace
    with tempfile.TemporaryDirectory() as workdir:
        dslhype.translate_dslhype_function(
            solver=solver,
            function=function,
            function_arguments=[
                dslhype.Argument(dslhype.Name("patchData"), cell_data_type)
            ],
            dimensions=dimensions,
            function_map=function_map,
            external_variables=external_variables,
            pde_terms=solver.pde_terms,
            output_file_name="kernel",
            target=Target.Serial,
            stateless=True,
            memory_layout=memory_layout,
            function_name=function_name,
            output_language=OutputLanguage.MLIR,
            output_directory=workdir,
            generate_timed_version=False,
        )
        dslhype.generate_mlir_function_call_bridges(
            solver=solver,
            function_map=function_map,
            pde_terms=solver.pde_terms,
            stateless=True,
            output_file_name="bridges",
            dimensions=dimensions,
            output_directory=workdir,
        )
        kernels = os.path.join(workdir, "kernels")
        with open(os.path.join(kernels, "bridges.cpp")) as file:
            bridges = file.read()
        kernel_symbol = f"{function_name}_stateless_{memory_layout.name.lower()}"
        ptx, scratch_per_cell, local_memory = _compile_to_ptx(
            workdir,
            os.path.join(kernels, f"kernel_{memory_layout.name.lower()}_serial.mlir"),
            _device_source(
                solver, dimensions, bridges, kernel_symbol, solver.pde_terms
            ),
            dimensions,
        )

    gpu_name = cuda_function_name(function_name)
    signature = (
        f"void {gpu_name}(::exahype2::CellData<double,double>& patchData, "
        "int inputStride, int outputStride, int device)"
    )
    cuda_namespace = "::".join(namespace + ["cuda"])
    kernels_directory = os.path.join(output_directory, "kernels")
    os.makedirs(kernels_directory, exist_ok=True)
    with open(os.path.join(kernels_directory, f"{output_file_name}.h"), "a") as file:
        file.write(f"\nnamespace {cuda_namespace} {{\n  {signature};\n}}\n")
    cpp_file = f"{output_file_name}_cuda.cpp"
    with open(os.path.join(kernels_directory, cpp_file), "w") as file:
        file.write(f"""#include "{output_file_name}.h"
#include "exahype2/cuda/PatchKernel.h"

namespace {{
  constexpr const char* PTX = R"PTX(
{ptx}
)PTX";
}}

{signature.replace(gpu_name, f"{cuda_namespace}::{gpu_name}")} {{
  static ::exahype2::cuda::PatchKernel kernel(PTX, "{_ENTRY_NAME}", {scratch_per_cell}, {local_memory});
  kernel.launch(patchData, inputStride, outputStride, device);
}}
""")
    return os.path.join("kernels", cpp_file)
