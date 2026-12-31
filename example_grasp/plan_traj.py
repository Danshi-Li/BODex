"""Single entry point of the G3 trajectory pipelines.

    python example_grasp/plan_traj.py batch  [flags]   one pass over grasps or saved trajectories (plan_mogen_mixed.py)
    python example_grasp/plan_traj.py stream [flags]   archive results from the sampler or a saved run (plan_mogen_stream.py)
    python example_grasp/plan_traj.py cpu    [flags]   serial CPU reference planner (plan_mogen_cpu.py)

Clutter squeeze regrasp and post-lift motion read saved traj_data / succ_traj pairs directly.
Pass the saved directory as the batch input or the stream --stream-succ-dir.
All entries accept the mode flags of g3_cli.py (--side, --scene-mode, --neighbor-clearance-mm, --closed-loop, --eval-override,
--hard-list, --succ-count-cache) next to their own flags; run a mode with --help for the full list. See README_TRAJOPT.md.
"""

import runpy
import sys
from pathlib import Path

MODES = {"batch": "plan_mogen_mixed.py", "stream": "plan_mogen_stream.py", "cpu": "plan_mogen_cpu.py"}


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in MODES:
        print(__doc__)
        raise SystemExit(0 if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help") else 2)
    script = Path(__file__).resolve().parent / MODES[sys.argv[1]]
    sys.argv = [str(script)] + sys.argv[2:]
    sys.path.insert(0, str(script.parent))
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
