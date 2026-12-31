# bodex-trajopt (branch `lds_prodv1`)

BODex fork with the G3 arm+hand trajectory pipeline (TrajOpt + VAMP seed + Dexonomy lift evaluation), unifying four earlier working copies
behind command-line switches:

| old copy | what it was | now |
|---|---|---|
| `bodex-ump` (git, `feature/g3-unified-motion-planning`) | base: unified G3 TrajOpt, CPU/GPU parallel planning, tabletop, left/right via `g3_side.py`, stream mode | the git base of this branch + its uncommitted left-hand/stream work |
| `bodex-ump-clutter` | clutter scene support (12-25) | `--scene-mode clutter` |
| `bodex-ump-clutter-joint` | production code: joint arm+finger TrajOpt, VAMP seed, neighbours as static world, stream planner, hard list, count cache | `plan_traj.py stream` / `plan_mogen_stream.py`, `--hard-list`, `--succ-count-cache` |
| `bodex-ump-deps` | native build deps (`sco_cpu.so`, `native_geo.so`, `vamp_g3.so`, ...) | **not part of this repo**; put it on `PYTHONPATH`; sources of `vamp_g3` are in `example_grasp/g3_s/native` |

Driver/supervisor/patrol scripts of the production runs are not part of this repo.

## Entry point

```
python example_grasp/plan_traj.py batch  ...   # plan_mogen_mixed.py : one pass over succ_grasp files
python example_grasp/plan_traj.py stream ...   # plan_mogen_stream.py: long-lived planner + sampler (production mode)
python example_grasp/plan_traj.py cpu    ...   # plan_mogen_cpu.py   : serial CPU reference
```
The three scripts can also be called directly. Planner flags (`--closure s|joint|profile`, `--schedule`, `--max-attempts`, `--cpu-workers`, `--gpu-workers`, `--eval-workers`, `--stream-*`, ...) are documented by `--help`.

## Mode switches (`example_grasp/g3_cli.py`)

A switch that is not given leaves the corresponding environment variable untouched (old env-based launch scripts keep working); a given switch overrides it.

| flag | effect |
|---|---|
| `--side right\|left` | hand side (`G3_SIDE`) |
| `--scene-mode tabletop\|clutter` | clutter = target object only + neighbours as static obstacles, finite table, lift evaluation in clutter scene |
| `--clutter-container`, `--clutter-clearance`, `--clutter-edge-margin`, `--clutter-base-forward` | clutter scene geometry (defaults: pile, 0.0, 0.06, 0.02) |
| `--neighbor-clearance-mm` | planning clearance to neighbours (`G3_NEIGHBOR_CLEARANCE_MM`) |
| `--closed-loop on\|off` | Dexonomy closed-loop approach in the lift evaluation |
| `--eval-override KEY=VALUE` | extra Dexonomy eval config override, repeatable (e.g. `approach_filter.enable=true`) |
| `--hard-list on\|off` | stream: skip grasps that fail hard hand-only checks (`goal_table_clearance`, `goal_neighbor`) at the lifted grasp pose and record them in `<side_dir>/grasp_blacklist.{json,txt}` |
| `--succ-count-cache on\|off` | stream: cache per-scene succ_traj counts in `<dest>/succ_counts.json` (startup ~1 min instead of ~4 min on JuiceFS) |

Example (production-like right hand, clutter):
```
python example_grasp/plan_traj.py stream --side right --scene-mode clutter --closed-loop off \
  --closure s --schedule cpu-first --max-attempts 3 --gpu-workers 0 --cpu-workers 89 --eval-workers 3 \
  --stream-index .../traj_index.pkl --stream-succ-dir .../succ_traj --stream-dest ... -o ...
```

## Verification status

- Argument parsing and the env mapping were checked; a short stream run (120 inputs) through `plan_traj.py stream` with CLI switches only was run in a temp copy (120 inputs: failure mix start_clearance ~75%, goal_neighbor ~10%, same as env-based production; clutter mode confirmed via flags only).
- Not re-verified in this merged tree: the old cuRobo-only (non-joint) clutter flow, the `batch` and `cpu` entries on real data, GPU scheduling paths.
- Binaries (`*.so`) are not committed. Put the native deps (`sco_cpu.so`, `native_geo.so`, `vamp_g3.so`, mink, ompl, ...) in `<repo>/moplan-deps` (git-ignored; on the dev machine a copy of the former `bodex-ump-deps/moplan-deps`) and put it first on `PYTHONPATH`: `PYTHONPATH=<repo>/moplan-deps:<repo>/src:<repo>/example_grasp:<Dexonomy-private>`.
- `src/curobo/content/assets/object` is a symlink to `Dexonomy-private/assets/object` that is not tracked; create it on a new machine.

- `traj_require_clean` (Dexonomy push gate) now keeps its config default (on), as in the clutter-joint production. Former bodex-ump runs forced it off: pass `--eval-override traj_require_clean=false` (or `G3_EVAL_OVERRIDES=traj_require_clean=false`) to reproduce them.
