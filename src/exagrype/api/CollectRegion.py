# This file is part of the ExaGRyPE project. For conditions of distribution and
# use, please see the copyright notice at www.peano-framework.org
import math
import numbers
import os
from typing import Sequence

import peano4.api
from exahype2.api.Quantities import resolve_quantities
from exahype2.api.Solver import Solver


def _finite(value) -> bool:
    """! Whether value is a finite real number (a bool is not)"""
    return (
        isinstance(value, numbers.Real)
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _integer(value) -> bool:
    """! Whether value is an integer (a bool is not)"""
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def _cpp(value) -> str:
    """! C++ literal of a Python value, nested sequences become braced lists"""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if math.isnan(value):
            raise ValueError("a NaN has no C++ literal")
        if math.isinf(value):
            return ("" if value > 0 else "-") + "std::numeric_limits<double>::infinity()"
        return repr(value)
    if isinstance(value, str):
        return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(value, dict):
        return "{" + ", ".join(f".{k} = {_cpp(v)}" for k, v in value.items()) + "}"
    return "{" + ", ".join(_cpp(v) for v in value) + "}"


class _CollectPatchesIntoRegionBuffer(peano4.api.solversteps.ActionSet):
    """!

    Copy the patches of all cells overlapping the region into
    exagrype::horizons::RegionBuffer, and run the horizon finder at the end of
    the sweep

    The guard asks the region at runtime (RegionBuffer::overlaps()), i.e. the
    region can move without regenerating the code. This is the difference to
    the plot filters of PlotAsVTKFile, which are baked into the generated
    guard.

    """

    def __init__(self, solver, quantities, plotter, configuration):
        super().__init__(descend_invocation_order=0, parallel=False)
        self._solver = solver
        self._quantities = quantities
        self._plotter = plotter
        self._configuration = configuration

    def get_constructor_body(self):
        return ""

    def get_destructor_body(self):
        return ""

    def get_body_of_createGridControlEventsForNextTraversal(self):
        return "  return std::vector< peano4::grid::GridControlEvent >();\n"

    def get_body_of_prepareTraversal(self):
        return f"""
  ::exagrype::horizons::RegionBuffer::getInstance().initialiseBox(
    {_cpp(self._plotter._centre)}, {_cpp(float(self._plotter._half_width))}
  );
"""

    def get_body_of_unprepareTraversal(self):
        members = ",\n".join(
            f"      .{name} = {_cpp(value)}" for name, value in self._configuration
        )
        return f"""
  if ({self._plotter.create_is_active_predicate()}) {{
    static const ::exagrype::horizons::HorizonTracker::Configuration configuration{{
{members}
    }};
    ::exagrype::horizons::HorizonTracker::getInstance().collect(
      repositories::getMinTimeStamp(), configuration
    );
  }}
  // A retry keeps the collector active, so it collects once more after the
  // next time step
  if (not ::exagrype::horizons::RegionBuffer::getInstance().retryRequested()) {{
    {self._plotter.create_finish_call()}
  }}
"""

    def get_body_of_operation(self, operation_name):
        if (
            operation_name
            != peano4.api.solversteps.ActionSet.OPERATION_TOUCH_CELL_FIRST_TIME
        ):
            return ""
        patch = self._solver._patch
        return f"""
  {{
    constexpr int n          = {patch.dim[0]};
    constexpr int unknowns   = {patch.no_of_unknowns};
    constexpr int selected[] = {_cpp(self._quantities)};
    constexpr int fields     = sizeof(selected) / sizeof(int);
    static_assert(
      fields == ::exahype2::ccz4::ahf::NumberOfCompactFields,
      "the collector copies the fields of the horizon finder"
    );
    ::exagrype::horizons::Patch patch;
    for (int d = 0; d < 3; d++) {{
      patch.offset[d] = marker.x()(d) - 0.5 * marker.h()(d);
    }}
    patch.size           = marker.h()(0);
    patch.volumesPerAxis = n;
    patch.values.resize(n * n * n * fields);
    int currentDoF = 0;
    dfor(k, n) {{
      const int target = ((k(2) * n + k(1)) * n + k(0)) * fields;
      for (int q = 0; q < fields; q++) {{
        patch.values[target + q] = fineGridCell{patch.name}.value[currentDoF + selected[q]];
      }}
      currentDoF += unknowns;
    }}
    ::exagrype::horizons::RegionBuffer::getInstance().add(std::move(patch));
  }}
"""

    def get_guard_of_operation(self, operation_name):
        if (
            operation_name
            == peano4.api.solversteps.ActionSet.OPERATION_TOUCH_CELL_FIRST_TIME
        ):
            return (
                "("
                + self._plotter.create_is_active_predicate()
                + ") and ("
                + self._solver.grid_selector.createCellGuard()
                + ") and ::exagrype::horizons::RegionBuffer::getInstance().overlaps("
                + "marker.x(), marker.h())"
            )
        return "true"

    def get_action_set_name(self):
        return __name__.replace(".py", "").replace(".", "_")

    def user_should_modify_template(self):
        return False

    def get_attributes(self):
        return ""

    def get_includes(self):
        return """
#include "exagrype/horizons/HorizonTracker.h"
#include "exagrype/horizons/RegionBuffer.h"
#include <limits>
#include "peano4/utils/Loop.h"
#include "../repositories/SolverRepository.h"
"""


class CollectRegion(Solver.Plotter):
    """!

    Find apparent horizons on a region of the mesh in memory, without writing
    any snapshot

    The collector is a plotter: in the plot sweep, it copies the fourteen
    fields which the apparent-horizon finder needs (G, K, Kex = trace K and
    phi) of all cells overlapping a box into
    exagrype::horizons::RegionBuffer. At the end of the sweep,
    exagrype::horizons::HorizonTracker gathers the region on the global
    master, tracks the punctures (minimum of phi), moves and resizes the box
    for the next collection and runs the finder of src/exagrype/ahf on the
    data. Each collection appends one line per horizon to
    output_file_prefix() + ".csv" and one line to output_file_prefix() +
    "-timing.csv", which records how long the collection blocked the
    simulation.

    A simulation which continues from a checkpoint
    (@ref exahype2.api.blockstructured.LoadCheckpoint) continues the
    collections as well: the tracker takes the punctures, the surfaces and
    the box of the last collection up to the checkpoint from
    output_file_prefix() + "-state.txt", which every collection extends, and
    appends to the output files (exagrype::horizons::HorizonTracker::restore()).

    With one black hole, the finder looks for its horizon. With two or more,
    it runs its N-hole workflow, i.e. individual plus common horizons.
    Punctures closer than two volumes have merged and count as one black hole
    from then on.

    The box is read at runtime, so it can move without regenerating the code.
    The punctures of the last collection are also the points around which a
    refinement criterion can refine to follow the black holes, see
    RegionBuffer::refinementPoint() and the single-black-hole benchmark.

    There is one RegionBuffer per program, so a project can have one
    CollectRegion only. The design decisions are written down in
    src/exagrype/horizons/adrs.

    """

    QUANTITIES = ["G", "K", "Kex", "phi"]

    def __init__(
        self,
        solver: Solver,
        first_time_stamp: float = 0.0,
        time_in_between: float = 1.0,
        black_holes: Sequence[Sequence[float]] = ((0.0, 0.0, 0.0, 1.0),),
        half_width: float = 2.0,
        centre: Sequence[float] = None,
        lmax: int = 4,
        support_in_volumes: float = None,
        follow: bool = False,
        max_puncture_speed: float = 0.0,
        common_always: bool = False,
        auto_size: bool = False,
        max_half_width: float = 4.0,
        min_margin_in_volumes: float = 0.0,
        retry: bool = False,
        max_retries: int = 3,
        async_search: bool = False,
        output_path: str = ".",
        filename: str = "horizons",
        name: str = None,
    ):
        """!

        @param solver: exahype2.api.Solver
          A CCZ4 solver with a numerical scheme which stores patches.

        @param first_time_stamp: float
          Time of the first collection.

        @param time_in_between: float
          Time between two collections. Has to be positive.

        @param black_holes: sequence of (x, y, z, mass)
          Position and mass of each black hole at the start. The masses scale
          the initial guesses and the tolerances of the finder.

        @param half_width: float
          Half width of the box at the first collection.

        @param centre: 3-tuple of float or None
          Centre of the box at the first collection. None: the middle of the
          black holes.

        @param lmax: int
          Highest spherical harmonic degree of the horizon surfaces. Close
          binaries of unequal masses need more than 4: the horizon of the
          heavier black hole stretches towards the other one, and the finder
          rejects the surface as aliased, e.g. at mass ratio 4 and separation
          0.3, where it reaches 0.7 of the way. 6 resolves it.

        @param support_in_volumes: float or None
          Support radius of the finder's interpolation in volume widths of
          the finest collected patch. None: 2.5 for one black hole and 3.6
          for several, the values the finder's own tests use.

        @param follow: bool
          Move the box with the black holes: after each collection, centre it
          at the puncture position (several black holes: the centre of the
          positions) predicted for the next collection.

        @param max_puncture_speed: float
          One black hole: reject a new puncture position which is further from
          the predicted one than this speed allows since the last collection
          (plus two volumes), and look for the puncture near the prediction
          instead. 0 switches the check off.

        @param common_always: bool
          Several black holes: look for a common horizon of all black holes at
          every collection, not only when the finder plans one.

        @param auto_size: bool
          After each search, resize the box to what the horizons need: 1.3
          times their largest radius plus the interpolation support plus the
          distance the black holes move until the next collection plus
          min_margin_in_volumes volumes, at most max_half_width.

        @param max_half_width: float
          Upper bound of the half width for auto_size and retry.

        @param min_margin_in_volumes: float
          auto_size and retry: distance in volume widths which the box keeps
          beyond the horizon and the interpolation support.

        @param retry: bool
          One black hole, blocking search: if the finder needs data beyond the
          box, grow the box and collect again right after the next time step
          instead of at the next output time, at most max_retries times in a
          row.

        @param max_retries: int
          See retry.

        @param async_search: bool
          Run the finder of the global master in a background thread, i.e.
          the simulation does not wait for it.

        @param output_path: str
          Directory of the output files.

        @param filename: str
          The output files are output_path/filename-solvername.csv and
          output_path/filename-solvername-timing.csv.

        @param name: str or None
          @see exahype2.api.Solver.Plotter

        """
        super().__init__(solver, name)
        if not _finite(first_time_stamp):
            raise ValueError("first_time_stamp has to be finite")
        if not _finite(time_in_between) or time_in_between <= 0.0:
            raise ValueError("time_in_between has to be positive and finite")
        if len(black_holes) < 1:
            raise ValueError("CollectRegion needs at least one black hole")
        if any(len(bh) != 4 for bh in black_holes):
            raise ValueError("each black hole is given by x, y, z and mass")
        if len(black_holes) > 4:
            raise ValueError("CollectRegion tracks at most four black holes")
        if not _integer(lmax) or lmax < 1:
            raise ValueError("lmax has to be an integer of at least 1")
        if support_in_volumes is not None and (
            not _finite(support_in_volumes) or support_in_volumes <= 0.0
        ):
            raise ValueError("support_in_volumes has to be positive and finite")
        if not _finite(max_puncture_speed) or max_puncture_speed < 0.0:
            raise ValueError("max_puncture_speed has to be finite and not negative")
        if not _finite(min_margin_in_volumes) or min_margin_in_volumes < 0.0:
            raise ValueError("min_margin_in_volumes has to be finite and not negative")
        if not _integer(max_retries) or max_retries < 0:
            raise ValueError("max_retries has to be an integer of at least 0")
        if retry and (len(black_holes) > 1 or async_search):
            raise ValueError("retry needs a single black hole and blocking searches")
        if any(not _finite(v) for bh in black_holes for v in bh):
            raise ValueError("the positions and masses of the black holes have to be finite")
        if any(bh[3] <= 0.0 for bh in black_holes):
            raise ValueError("the masses of the black holes have to be positive")
        if not _finite(half_width) or half_width <= 0.0:
            raise ValueError("half_width has to be positive and finite")
        if centre is not None and (
            len(centre) != 3 or any(not _finite(x) for x in centre)
        ):
            raise ValueError("centre has to be three finite numbers")
        if (
            not isinstance(max_half_width, numbers.Real)
            or isinstance(max_half_width, bool)
            or math.isnan(max_half_width)
            or max_half_width <= 0.0
        ):
            raise ValueError("max_half_width has to be positive (infinity: no limit)")
        self._first_time_stamp = first_time_stamp
        self._time_in_between = time_in_between
        self._black_holes = [[float(v) for v in bh] for bh in black_holes]
        self._half_width = half_width
        if centre is None:
            centre = [
                0.5
                * (min(bh[d] for bh in black_holes) + max(bh[d] for bh in black_holes))
                for d in range(3)
            ]
        self._centre = [float(x) for x in centre]
        if support_in_volumes is None:
            support_in_volumes = 2.5 if len(black_holes) == 1 else 3.6
        self._output_path = output_path
        self._filename = filename
        self._configuration = [
            ("blackHoles", self._black_holes),
            ("interval", float(time_in_between)),
            (
                "search",
                {
                    "lMax": int(lmax),
                    "supportInVolumes": float(support_in_volumes),
                },
            ),
            ("follow", bool(follow)),
            ("maxPunctureSpeed", float(max_puncture_speed)),
            ("tryCommonAlways", bool(common_always)),
            ("autoSize", bool(auto_size)),
            ("maxHalfWidth", float(max_half_width)),
            ("minMarginInVolumes", float(min_margin_in_volumes)),
            ("retry", bool(retry)),
            ("maxRetries", int(max_retries)),
            ("async", bool(async_search)),
        ]

    def output_file_prefix(self):
        return os.path.join(self._output_path, self._filename + "-" + self._solver.name)

    def create_restore_from_checkpoint(self):
        """!
        Continue the collections from the state of the last one up to the
        checkpoint, see exagrype::horizons::HorizonTracker::restore()
        """
        return (
            "  ::exagrype::horizons::HorizonTracker::getInstance().restore(\n"
            f'    getMinTimeStamp(), "{self.output_file_prefix()}"\n'
            "  );\n"
        )

    def create_finish_after_restore(self):
        """!
        A retry keeps the collector active after its plot phase, and so it
        does after a restart from a checkpoint between the collection and its
        retry, see exagrype::horizons::HorizonTracker::restore()
        """
        return (
            "  if (not ::exagrype::horizons::RegionBuffer::getInstance().retryRequested()) {\n"
            f"    finish{self.name}();\n"
            "  }\n"
        )

    def construct_output(self, exahype2_project, peano_project, plot):
        assert hasattr(self._solver, "_patch"), (
            f"Solver {self._solver.name} has no attribute _patch, i.e. no "
            "numerical scheme which stores patches"
        )
        other = getattr(exahype2_project, "_exagrype_collect_region", self)
        if other is not self:
            raise ValueError(
                "A project can have one CollectRegion only, as they would share "
                "the one exagrype::horizons::RegionBuffer"
            )
        exahype2_project._exagrype_collect_region = self
        header = '#include "exagrype/horizons/HorizonTracker.h"\n'
        if header not in self._solver.user_solver_includes:
            self._solver.add_user_solver_includes(header)
        self._add_time_interval_bookkeeping_to_solver(
            self._first_time_stamp, self._time_in_between
        )
        task = peano4.api.taskgraph.Task(
            name=f"{self._solver.name}_{self.name}_Collect region",
            entity=peano4.api.taskgraph.Task.GridEntity.CELL,
            may_spawn_background_tasks=False,
        )
        plot.add_task(task)
        configuration = self._configuration + [
            ("outputFilePrefix", self.output_file_prefix())
        ]
        task.add_action_set(
            _CollectPatchesIntoRegionBuffer(
                solver=self._solver,
                quantities=resolve_quantities(self._solver, self.QUANTITIES),
                plotter=self,
                configuration=configuration,
            )
        )
        task.use_cell(
            self._solver._patch, peano4.api.taskgraph.Task.DataAccess.READ_AND_WRITE
        )
