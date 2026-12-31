# This file is part of the Peano project. For conditions of distribution and
# use, please see the copyright notice at www.peano-framework.org
"""!

DSLHyPE kernels which copy data between a patch and the overlaps held on its faces

The kernels depend on the shape of the data only, i.e. on the number of values
per volume, the number of volumes per patch and axis, and the halo width. One
PatchKernel hence serves all action sets which work on data of this shape.
The action sets declare the kernels they call
(@ref peano4.api.solversteps.ActionSet.ActionSet.construct_kernels()).

The faces are handed over one by one, in the order of Peano's face
enumeration, i.e. first all faces with the normal pointing towards the origin
(x, y, z), then the opposite ones.

The reasons for this design are recorded in
src/toolbox/blockstructured/api/adrs/0001-one-kernel-per-patch-shape.md.

"""

import os

KERNEL_NAMESPACE = ["toolbox", "blockstructured", "generated"]
"""!
Namespace of the generated kernels
"""


def reconstructPatch2D(
    QWithHalo: "double*",
    oldQ: "double*",
    faceLeftData: "double*",
    faceBottomData: "double*",
    faceRightData: "double*",
    faceTopData: "double*",
) -> "void":
    output = DataBlock(
        [[0, NumberOfUnknowns], [-H, NV + H], [-H, NV + H], [0, 1]], "QWithHalo"
    )
    input = DataBlock([[0, NumberOfUnknowns], [0, NV], [0, NV], [0, 1]], "oldQ")

    # Copy centre across
    output[:, 0:NV, 0:NV] = input

    # Copy x faces into halo
    faceLeft = DataBlock(
        [[0, NumberOfUnknowns], [-H, H], [0, NV], [0, 1]], "faceLeftData"
    )
    faceRight = DataBlock(
        [[0, NumberOfUnknowns], [-H, H], [0, NV], [0, 1]], "faceRightData"
    )
    output[:, -H:0, 0:NV] = faceLeft[:, -H:0, 0:NV]
    output[:, NV : NV + H, 0:NV] = faceRight[:, 0:H, 0:NV]

    # Copy y faces into halo
    faceBottom = DataBlock(
        [[0, NumberOfUnknowns], [0, NV], [-H, H], [0, 1]], "faceBottomData"
    )
    faceTop = DataBlock(
        [[0, NumberOfUnknowns], [0, NV], [-H, H], [0, 1]], "faceTopData"
    )
    output[:, 0:NV, -H:0] = faceBottom[:, 0:NV, -H:0]
    output[:, 0:NV, NV : NV + H] = faceTop[:, 0:NV, 0:H]


def reconstructPatch3D(
    QWithHalo: "double*",
    oldQ: "double*",
    faceLeftData: "double*",
    faceBottomData: "double*",
    faceFrontData: "double*",
    faceRightData: "double*",
    faceTopData: "double*",
    faceBackData: "double*",
) -> "void":
    output = DataBlock(
        [[0, NumberOfUnknowns], [-H, NV + H], [-H, NV + H], [-H, NV + H], [0, 1]],
        "QWithHalo",
    )
    input = DataBlock(
        [[0, NumberOfUnknowns], [0, NV], [0, NV], [0, NV], [0, 1]], "oldQ"
    )

    # Copy centre across
    output[:, 0:NV, 0:NV, 0:NV] = input

    # Copy x faces into halo
    faceLeft = DataBlock(
        [[0, NumberOfUnknowns], [-H, H], [0, NV], [0, NV], [0, 1]], "faceLeftData"
    )
    faceRight = DataBlock(
        [[0, NumberOfUnknowns], [-H, H], [0, NV], [0, NV], [0, 1]], "faceRightData"
    )
    output[:, -H:0, 0:NV, 0:NV] = faceLeft[:, -H:0, 0:NV, 0:NV]
    output[:, NV : NV + H, 0:NV, 0:NV] = faceRight[:, 0:H, 0:NV, 0:NV]

    # Copy y faces into halo
    faceBottom = DataBlock(
        [[0, NumberOfUnknowns], [0, NV], [-H, H], [0, NV], [0, 1]], "faceBottomData"
    )
    faceTop = DataBlock(
        [[0, NumberOfUnknowns], [0, NV], [-H, H], [0, NV], [0, 1]], "faceTopData"
    )
    output[:, 0:NV, -H:0, 0:NV] = faceBottom[:, 0:NV, -H:0, 0:NV]
    output[:, 0:NV, NV : NV + H, 0:NV] = faceTop[:, 0:NV, 0:H, 0:NV]

    # Copy z faces into halo
    faceFront = DataBlock(
        [[0, NumberOfUnknowns], [0, NV], [0, NV], [-H, H], [0, 1]], "faceFrontData"
    )
    faceBack = DataBlock(
        [[0, NumberOfUnknowns], [0, NV], [0, NV], [-H, H], [0, 1]], "faceBackData"
    )
    output[:, 0:NV, 0:NV, -H:0] = faceFront[:, 0:NV, 0:NV, -H:0]
    output[:, 0:NV, 0:NV, NV : NV + H] = faceBack[:, 0:NV, 0:NV, 0:H]


def projectPatch2D(
    patchData: "double*",
    faceLeftData: "double*",
    faceBottomData: "double*",
    faceRightData: "double*",
    faceTopData: "double*",
) -> "void":
    input = DataBlock([[0, NumberOfUnknowns], [0, NV], [0, NV], [0, 1]], "patchData")

    # Each cell writes one half of each face only. The other half belongs to
    # the neighbouring cell.
    faceLeft = DataBlock(
        [[0, NumberOfUnknowns], [-H, H], [0, NV], [0, 1]], "faceLeftData"
    )
    faceRight = DataBlock(
        [[0, NumberOfUnknowns], [-H, H], [0, NV], [0, 1]], "faceRightData"
    )
    faceLeft[:, 0:H, 0:NV] = input[:, 0:H, 0:NV]
    faceRight[:, -H:0, 0:NV] = input[:, NV - H : NV, 0:NV]

    faceBottom = DataBlock(
        [[0, NumberOfUnknowns], [0, NV], [-H, H], [0, 1]], "faceBottomData"
    )
    faceTop = DataBlock(
        [[0, NumberOfUnknowns], [0, NV], [-H, H], [0, 1]], "faceTopData"
    )
    faceBottom[:, 0:NV, 0:H] = input[:, 0:NV, 0:H]
    faceTop[:, 0:NV, -H:0] = input[:, 0:NV, NV - H : NV]


def projectPatch3D(
    patchData: "double*",
    faceLeftData: "double*",
    faceBottomData: "double*",
    faceFrontData: "double*",
    faceRightData: "double*",
    faceTopData: "double*",
    faceBackData: "double*",
) -> "void":
    input = DataBlock(
        [[0, NumberOfUnknowns], [0, NV], [0, NV], [0, NV], [0, 1]], "patchData"
    )

    # Each cell writes one half of each face only. The other half belongs to
    # the neighbouring cell.
    faceLeft = DataBlock(
        [[0, NumberOfUnknowns], [-H, H], [0, NV], [0, NV], [0, 1]], "faceLeftData"
    )
    faceRight = DataBlock(
        [[0, NumberOfUnknowns], [-H, H], [0, NV], [0, NV], [0, 1]], "faceRightData"
    )
    faceLeft[:, 0:H, 0:NV, 0:NV] = input[:, 0:H, 0:NV, 0:NV]
    faceRight[:, -H:0, 0:NV, 0:NV] = input[:, NV - H : NV, 0:NV, 0:NV]

    faceBottom = DataBlock(
        [[0, NumberOfUnknowns], [0, NV], [-H, H], [0, NV], [0, 1]], "faceBottomData"
    )
    faceTop = DataBlock(
        [[0, NumberOfUnknowns], [0, NV], [-H, H], [0, NV], [0, 1]], "faceTopData"
    )
    faceBottom[:, 0:NV, 0:H, 0:NV] = input[:, 0:NV, 0:H, 0:NV]
    faceTop[:, 0:NV, -H:0, 0:NV] = input[:, 0:NV, NV - H : NV, 0:NV]

    faceFront = DataBlock(
        [[0, NumberOfUnknowns], [0, NV], [0, NV], [-H, H], [0, 1]], "faceFrontData"
    )
    faceBack = DataBlock(
        [[0, NumberOfUnknowns], [0, NV], [0, NV], [-H, H], [0, 1]], "faceBackData"
    )
    faceFront[:, 0:NV, 0:NV, 0:H] = input[:, 0:NV, 0:NV, 0:H]
    faceBack[:, 0:NV, 0:NV, -H:0] = input[:, 0:NV, 0:NV, NV - H : NV]


class PatchKernel(object):
    """!

    The kernel files of one operation for one patch shape

    The object is an artefact of peano4.api.output.Output, i.e. it writes its
    files when the project is generated. The files hold the 2d and the 3d
    version of the kernel, which the calls distinguish by their name.

    """

    RECONSTRUCT = "reconstructPatch"
    PROJECT = "projectPatch"

    def __init__(self, operation: str, unknowns: int, patch_size: int, halo: int):
        """!

        @param operation: str
          PatchKernel.RECONSTRUCT or PatchKernel.PROJECT.

        @param unknowns: int
          Number of values per volume.

        @param patch_size: int
          Number of volumes per patch and axis.

        @param halo: int
          Number of volume layers which a patch takes from each neighbour.

        """
        assert operation in (PatchKernel.RECONSTRUCT, PatchKernel.PROJECT)
        self.operation = operation
        self.unknowns = unknowns
        self.patch_size = patch_size
        self.halo = halo
        self.accelerator = False

    @property
    def name(self) -> str:
        return f"{self.operation}_{self.unknowns}_{self.patch_size}_{self.halo}"

    @property
    def header(self) -> str:
        """!
        Header which declares all versions of the kernel, relative to the
        project directory
        """
        return f"kernels/blockstructured_{self.name}.h"

    @property
    def implementation(self) -> str:
        return f"kernels/blockstructured_{self.name}.cpp"

    def function_name(self, dimensions: int) -> str:
        """!

        Name of the C++ function without namespace

        @param dimensions: int
          2 or 3.

        """
        return f"{self.name}_{dimensions}d"

    def call_name(self, dimensions: int) -> str:
        """!

        Fully qualified name of the C++ function

        @param dimensions: int
          2 or 3.

        """
        import exahype2.api.dslhype2 as dslhype
        from exahype2.api.KernelVariants import Target, OutputLanguage

        namespace = KERNEL_NAMESPACE + dslhype.generate_namespace(
            OutputLanguage.CPP,
            Target.Serial,
            dslhype_default_layout(),
        )
        return "::" + "::".join(namespace + [self.function_name(dimensions)])

    @staticmethod
    def register(output, kernel: "PatchKernel"):
        """!

        Add a kernel to the output of a project unless it is there already

        @param output: peano4.api.output.Output
          Output of the project which is being generated.

        @param kernel: PatchKernel
          The kernel an action set calls. If the action set needs the
          accelerator version, the flag is carried over to a kernel which
          has been registered before.

        """
        for artefact in output.artefacts:
            if isinstance(artefact, PatchKernel) and artefact.name == kernel.name:
                artefact.accelerator = artefact.accelerator or kernel.accelerator
                return
        output.add(kernel)
        output.makefile.add_h_file(kernel.header, generated=True)
        output.makefile.add_cpp_file(kernel.implementation, generated=True)

    def generate(self, overwrite, directory):
        """!

        Write the header and implementation file

        Called by peano4.api.output.Output.generate().

        @param overwrite: peano4.api.output.Overwrite
          Ignored: the kernels are always written.

        @param directory: str
          Directory into which the kernels/ subdirectory is written.

        """
        # Imported here: exahype2.api itself imports the blockstructured API
        import exahype2.api.dslhype2 as dslhype
        from exahype2.api.KernelVariants import Target

        os.makedirs(os.path.join(directory, "kernels"), exist_ok=True)

        # The translation appends to the files
        with open(os.path.join(directory, self.header), "w") as file:
            file.write('#pragma once\n#include "peano4/utils/Globals.h"\n')
        with open(os.path.join(directory, self.implementation), "w") as file:
            file.write(f'#include "{os.path.basename(self.header)}"\n')

        functions = {
            PatchKernel.RECONSTRUCT: {2: reconstructPatch2D, 3: reconstructPatch3D},
            PatchKernel.PROJECT: {2: projectPatch2D, 3: projectPatch3D},
        }[self.operation]

        external_variables = {
            dslhype.Argument(dslhype.Name("NV"), dslhype.TInteger()): self.patch_size,
            dslhype.Argument(dslhype.Name("H"), dslhype.TInteger()): self.halo,
            dslhype.Argument(
                dslhype.Name("NumberOfUnknowns"), dslhype.TInteger()
            ): self.unknowns,
        }

        targets = [Target.Serial] + ([Target.Accelerator] if self.accelerator else [])
        for dimensions, function in functions.items():
            arguments = function.__code__.co_varnames[: function.__code__.co_argcount]
            for target in targets:
                dslhype.translate_dslhype_function(
                    solver=None,
                    namespace=KERNEL_NAMESPACE,
                    function=function,
                    function_arguments=[
                        dslhype.Argument(
                            dslhype.Name(argument),
                            dslhype.TArray(dslhype.TFloat(), 2, flatten=True),
                        )
                        for argument in arguments
                    ],
                    dimensions=dimensions,
                    function_map={},
                    external_variables=external_variables,
                    pde_terms=[],
                    output_file_name=f"blockstructured_{self.name}",
                    target=target,
                    stateless=False,
                    function_name=self.function_name(dimensions),
                    memory_layout=dslhype_default_layout(),
                    output_directory=directory,
                    generate_timed_version=False,
                )


def dslhype_default_layout():
    """!
    Memory layout of the patch kernels. The kernels have no temporaries, so
    the choice only determines their namespace.
    """
    from exahype2.api.KernelVariants import MemoryLayout

    return MemoryLayout.AoS_CellDataNested_TemporariesFlattened
