"""!

Render the lapse and the shift of the domain clipped at x=0 with ParaView

The script is run with ParaView's batch interpreter, not with Python:

    pvbatch --force-offscreen-rendering clip.py snapshot.vtu cut

It reads one VTU snapshot of single-black-hole.py and writes the four pictures
cut-lapse-full.png, cut-lapse-zoom.png, cut-shiftMagnitude-full.png and
cut-shiftMagnitude-zoom.png.

"""

import math
import sys

from paraview.simple import *

# Half of the domain size of the variant profile, and of the zoomed window
HALF_WIDTHS = {"full": 86.0, "zoom": 16.0}
TITLES = {"lapse": "lapse", "shiftMagnitude": "|shift|"}
RESOLUTION = [1700, 1400]
# Rotation of the camera away from the x-axis in degrees. The zoomed pictures
# are not rotated, as they only show the plane x=0.
AZIMUTH = 30.0
ELEVATION = 20.0

source, output = sys.argv[1], sys.argv[2]
reader = XMLUnstructuredGridReader(FileName=[source])
reader.UpdatePipeline()

# All unknowns are the components of one cell data array
unknowns = [n for n in reader.CellData.keys() if n.startswith("Unknowns")][0]

lapse = Calculator(Input=reader)
lapse.AttributeType = "Cell Data"
lapse.ResultArrayName = "lapse"
lapse.Function = f'"{unknowns}_lapse"'

shift = Calculator(Input=lapse)
shift.AttributeType = "Cell Data"
shift.ResultArrayName = "shiftMagnitude"
shift.Function = (
    "sqrt(" + "+".join(f'"{unknowns}_shift[{i}]"^2' for i in range(3)) + ")"
)

# Drop the array with all unknowns, or the clip copies it and we run out of memory
fields = PassArrays(Input=shift)
fields.CellDataArrays = list(TITLES)

# Keep the half x<0 of the domain, so we look onto the plane x=0 and see the
# sides of the domain. x=0 is a face between two cells.
cut = Clip(Input=fields)
cut.ClipType = "Plane"
cut.ClipType.Origin = [0.0, 0.0, 0.0]
cut.ClipType.Normal = [1.0, 0.0, 0.0]
# Keep the part against the normal
cut.Invert = 1

cut.UpdatePipeline()

for field, title in TITLES.items():
    for extent, half_width in HALF_WIDTHS.items():
        view = CreateView("RenderView")
        view.ViewSize = RESOLUTION
        view.UseColorPaletteForBackground = 0
        view.Background = [1.0, 1.0, 1.0]
        view.OrientationAxesVisibility = 0

        display = Show(cut, view)
        display.SetRepresentationType("Surface With Edges")
        display.EdgeColor = [0.6, 0.6, 0.6]
        ColorBy(display, ("CELLS", field))
        # Shade the faces of the domain only weakly, such that their colours stay
        # close to the colour bar. No shading at all for the face-on pictures.
        display.Ambient = 0.5 if extent == "full" else 1.0
        display.Diffuse = 0.5 if extent == "full" else 0.0

        # The zoomed picture uses the colour range of the whole cut
        table = GetColorTransferFunction(field)
        table.RescaleTransferFunction(*cut.GetCellDataInformation()[field].GetRange())
        table.ApplyPreset("Viridis (matplotlib)", True)
        display.SetScalarBarVisibility(view, True)
        bar = GetScalarBar(table, view)
        bar.Title = title
        bar.ComponentTitle = ""
        bar.TitleColor = [0, 0, 0]
        bar.LabelColor = [0, 0, 0]
        bar.TitleFontSize = 40
        bar.LabelFontSize = 36
        bar.WindowLocation = "Any Location"
        bar.Position = [0.86, 0.25]
        bar.ScalarBarLength = 0.5
        bar.ScalarBarThickness = 30
        bar.Visibility = 1 if extent == "full" else 0

        # Orthonormal basis of the rotated camera: towards the camera, to the
        # right and upwards on the screen
        azimuth = math.radians(AZIMUTH if extent == "full" else 0.0)
        elevation = math.radians(ELEVATION if extent == "full" else 0.0)
        to_camera = [
            math.cos(elevation) * math.cos(azimuth),
            math.cos(elevation) * math.sin(azimuth),
            math.sin(elevation),
        ]
        right = [-math.sin(azimuth), math.cos(azimuth), 0.0]
        up = [
            -math.sin(elevation) * math.cos(azimuth),
            -math.sin(elevation) * math.sin(azimuth),
            math.cos(elevation),
        ]

        # The full picture is centred around the middle of the clipped domain,
        # the zoomed one around the black hole. For the full picture, we move the
        # camera to the right, such that the colour bar does not hide the domain.
        centre = [-half_width / 2.0 if extent == "full" else 0.0, 0.0, 0.0]
        scale = (1.35 if extent == "full" else 1.0) * half_width
        offset = scale * (RESOLUTION[0] - RESOLUTION[1]) / RESOLUTION[1]
        offset = offset if extent == "full" else 0.0
        focal_point = [c + offset * r for c, r in zip(centre, right)]
        view.CameraParallelProjection = 1
        view.CameraViewUp = up
        view.CameraPosition = [f + 1000.0 * d for f, d in zip(focal_point, to_camera)]
        view.CameraFocalPoint = focal_point
        view.CameraParallelScale = scale

        SaveScreenshot(
            f"{output}-{field}-{extent}.png", view, ImageResolution=RESOLUTION
        )
        Delete(view)
