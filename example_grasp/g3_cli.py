"""Command-line switches that select the G3 trajectory pipeline mode.

bodex-ump, bodex-ump-clutter and bodex-ump-clutter-joint were configured through environment variables
(G3_SIDE, BODEX_SCENE_MODE, G3_EVAL_OVERRIDES, ...). This module turns them into flags. It must run BEFORE the modules that read the
environment at import time (g3_side, cpu_g3, curobo.util.world_cfg_generator), so every entry script starts with::

    import g3_cli; g3_cli.apply_early()

A flag that is not given leaves the corresponding environment variable alone (old launch scripts keep working); a flag that is given
wins over the environment. Child processes (planner pools, eval workers) inherit the resulting environment.
"""

import argparse
import os
import sys
from pathlib import Path

# Bodies of the mobile base that never touch the tabletop scene: excluded from the table collision body of the eval robot.
_SKIP_BODIES = ["omni_chassis_base_link"] + [f"wheel_{i}" for i in range(1, 5)] + [
    f"wheel_{i}_passive_{j}" for i in range(1, 5) for j in range(10)
]
SKIP_TABLE_CBODY = "[" + ",".join(_SKIP_BODIES) + "]"

CLOSED_LOOP = "traj_closed_loop=true traj_closed_loop_smooth.enable=true traj_closed_loop_mode=inloop"


def _bool(value):
    return str(value).lower() in ("1", "true", "yes", "on")


def add_arguments(parser):
    g = parser.add_argument_group("G3 pipeline mode (see example_grasp/g3_cli.py and README_TRAJOPT.md)")
    g.add_argument("--side", choices=("right", "left"), help="arm/hand side planned by this process stack (env G3_SIDE; default right)")
    g.add_argument("--scene-mode", choices=("tabletop", "clutter"),
                   help="tabletop: one object on the table (bodex-ump). clutter: every object of the scene is built, the grasped one is the "
                        "target, the others are static obstacles (bodex-ump-clutter[-joint]) (env BODEX_SCENE_MODE)")
    g.add_argument("--clutter-container", default=None, help="clutter container: pile (default), scatter, cluster ... (env G3_CLUTTER_CONTAINER)")
    g.add_argument("--clutter-clearance", type=float, help="clutter object spacing in m (env BODEX_CLUTTER_CLEARANCE; default 0.0)")
    g.add_argument("--clutter-edge-margin", type=float, help="clutter margin to the table edge in m (env BODEX_CLUTTER_EDGE_MARGIN; default 0.06)")
    g.add_argument("--clutter-base-forward", type=float, help="clutter base offset in m (env BODEX_CLUTTER_BASE_FORWARD; default 0.02)")
    g.add_argument("--neighbor-clearance-mm", type=float, help="planning clearance to the surrounding objects in mm (env G3_NEIGHBOR_CLEARANCE_MM; default 1.0)")
    g.add_argument("--closed-loop", choices=("on", "off"), help="Dexonomy closed-loop approach (D/A/C/S, in-loop, smooth) in the lift evaluation")
    g.add_argument("--eval-override", action="append", default=None, metavar="KEY=VALUE",
                   help="extra hydra-style override of the Dexonomy eval config, repeatable (appended to env G3_EVAL_OVERRIDES)")
    g.add_argument("--hard-list", choices=("on", "off"),
                   help="stream mode: record grasps whose hand model alone violates the clearance at the grasp pose (grasp_blacklist.json/.txt) and never "
                        "draw them again (env G3_HARD_LIST; default on)")
    g.add_argument("--succ-count-cache", choices=("on", "off"),
                   help="stream mode: start from the saved per-scene succ_traj counts instead of walking the output tree (env SUCC_COUNT_CACHE; default on)")
    return parser


def _dexonomy_root():
    # <root>/third_party/bodex-trajopt/example_grasp/g3_cli.py
    here = Path(__file__).resolve()
    for p in here.parents:
        if (p / "dexonomy").is_dir() and (p / "assets").is_dir():
            return p
    return None


def apply(args):
    env = os.environ
    if args.side:
        env["G3_SIDE"] = args.side
    if args.neighbor_clearance_mm is not None:
        env["G3_NEIGHBOR_CLEARANCE_MM"] = str(args.neighbor_clearance_mm)
    if args.hard_list:
        env["G3_HARD_LIST"] = "1" if args.hard_list == "on" else "0"
    if args.succ_count_cache:
        env["SUCC_COUNT_CACHE"] = "1" if args.succ_count_cache == "on" else "0"
    overrides = env.get("G3_EVAL_OVERRIDES", "").split()
    if args.scene_mode == "clutter":
        container = args.clutter_container or env.get("G3_CLUTTER_CONTAINER", "pile")
        clearance = 0.0 if args.clutter_clearance is None else args.clutter_clearance
        env.update(
            BODEX_SCENE_MODE="clutter", BODEX_RAISE_MIN_FORCE="0", DISABLE_GRASP_SYN="true", BODEX_FINITE_TABLE="g3",
            G3_CLUTTER_CONTAINER=container, BODEX_CLUTTER_CONTAINER=container, BODEX_CLUTTER_CLEARANCE=str(clearance),
        )
        env.setdefault("BODEX_CLUTTER_EDGE_MARGIN", "0.06")
        env.setdefault("BODEX_CLUTTER_BASE_FORWARD", "0.02")
        root = _dexonomy_root()
        if root is not None:
            obj = root / "assets/object"
            env.setdefault("BODEX_G3_TABLE_ASSET_DIR", str(obj / "table_3dgs"))
            env.setdefault("BODEX_G3_TABLE_MESH_DIR", str(obj / "table_mesh"))
            env.setdefault("BODEX_G3_TABLE_SCALE_FILE", str(obj / "table_scales.json"))
        keys = {o.split("=", 1)[0] for o in overrides}
        for o in (f"traj_scene_mode=clutter", f"traj_clutter_container={container}", f"traj_clutter_clearance={clearance}",
                  f"hand.arm_hand.skip_table_cbody={SKIP_TABLE_CBODY}"):
            if o.split("=", 1)[0] not in keys:
                overrides.append(o)
    elif args.scene_mode == "tabletop":
        env["BODEX_SCENE_MODE"] = "tabletop"
    for flag, name in ((args.clutter_edge_margin, "BODEX_CLUTTER_EDGE_MARGIN"), (args.clutter_base_forward, "BODEX_CLUTTER_BASE_FORWARD")):
        if flag is not None:
            env[name] = str(flag)
    if args.closed_loop:
        loop = CLOSED_LOOP.split() if args.closed_loop == "on" else ["traj_closed_loop=false"]
        drop = {o.split("=", 1)[0] for o in loop} | {"traj_closed_loop"}
        overrides = [o for o in overrides if o.split("=", 1)[0] not in drop] + loop
    for o in args.eval_override or []:
        key = o.split("=", 1)[0]
        overrides = [x for x in overrides if x.split("=", 1)[0] != key] + [o]
    if overrides:
        env["G3_EVAL_OVERRIDES"] = " ".join(overrides)


def apply_early(argv=None):
    """Parse only the mode flags out of argv (the rest is the entry script's business) and export them to the environment."""
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    add_arguments(parser)
    args, _ = parser.parse_known_args(sys.argv[1:] if argv is None else argv)
    apply(args)
    return args
