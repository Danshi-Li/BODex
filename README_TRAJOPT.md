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
python example_grasp/plan_traj.py batch  ...   # process grasps or saved trajectories once
python example_grasp/plan_traj.py stream ...   # archive results from the sampler or saved successes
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
  --stream-index .../traj_index.pkl --stream-succ-dir .../succ_traj --stream-dest ... --stream-stop /path/to/stop-file -o ...
```

## Regrasp and motion after a successful grasp

Both features are opt-in for `batch` and `stream` with `--closure s`.
Run regrasp and post-lift motion in separate jobs. The CLI rejects any
active `--post-lift` mode together with `--regrasp` or `--regrasp-mode`.
This lets the squeeze branch start from a verified ordinary grasp even if
a separate transport run on the same input fails. Both paths use
the upstream tabletop or clutter scene, hand side and target instance. Each
input retains its own `scene_path` and `target_index`. The evaluator reads the
active free joint even when the target is in the middle of a clutter scene.

Build the native extensions from this checkout for arbitrary target ordering.
Set `G3_BUILD_DEPS` to the directory containing `c4_cpu_2b44` and `vamp_f2d7`
(default `../runs`). Keep the new binary ahead of older copies on `PYTHONPATH`.
An older VAMP build can give `vamp_needs_rebuild` on a non-first target.

```bash
PYTHON="$(command -v python)" G3_NATIVE_DIR="$PWD/moplan-deps" bash example_grasp/g3_s/native/build.sh
export PYTHONPATH="$PWD/moplan-deps:$PWD/src:$PWD/example_grasp:$DEXONOMY_PRIVATE:$PYTHONPATH"
```

With `--scene-mode clutter`, squeeze recovery and post-lift motion read
existing successful S trajectories directly. Give batch the hand directory
containing `traj_data` and `succ_traj`, either of those directories, a single
NPY file or a text list of paths. A directory scan starts at `succ_traj`.
Both files must share the same relative path and describe the same scene.
An explicit `succ_grasp` file can only select a saved pair for that exact grasp.
Missing pairs and replay mismatches fail the input without sampling a new
table, placing objects or running the G3 approach planner.

The saved controls and positions omit velocities and contact solver state.
Replay restores that state in MuJoCo and checks the recorded prefix before
branching. Squeeze changes the grip after approach. Transport starts from
the verified hold. Only the recovery or transport segment is newly planned.
Use the original hand, evaluation settings and assets. Each CPU worker
handles its own replay. The GPU planner and separate evaluation pool are idle.

Use the same list of saved files and seed to compare branches, with a fresh
output directory for each job.

```bash
common=(--side right --scene-mode clutter --closure s --seed 123 --cpu-workers 2)
python example_grasp/plan_traj.py batch saved.txt "${common[@]}" -o run-recovery --regrasp-mode squeeze
python example_grasp/plan_traj.py batch saved.txt "${common[@]}" -o run-hover --post-lift above
python example_grasp/plan_traj.py stream "${common[@]}" --stream-succ-dir /path/to/right_sharpa/succ_traj \
    --stream-stop /path/to/stop-file --stream-dest archive -o run-stream --post-lift random
```

The saved stream reads the specified successes once and needs no sampler
index. Use an archive directory separate from the input run. For these
two saved modes, the main acceptance count requires a verified recovery or
the complete transport. The recovery job writes just the new recovery
rollout. Each result identifies the original `saved_input` and `saved_rollout`.
Natural recovery needs failed attempts and still runs during fresh planning.

| Option | Behaviour |
|---|---|
| `--regrasp-mode natural` | On a confirmed miss or slip, brake, wait for settling and try another grasp in the same input directory. Candidates must match the scene, target instance and hand. The default limit is four. |
| `--regrasp-mode squeeze` or `--regrasp` | After acceptance, reuse the squeeze checkpoint with reduced grip to produce a slip at 20–60 mm of lift. Try to grasp the landed object again. |
| `--post-lift mink` | Rotate by 15° about world Z by default. Request a translation with `--post-lift-offset-mm DX DY DZ` or hover over a world point with `--post-lift-above-m X Y Z`. |
| `--post-lift random` | Sample translation, rotation or a combined motion, seeded by the input and run seed. |
| `--post-lift above` | Hover over another object in the measured scene, with a default final vertical gap of 50–150 mm. Container walls only block motion. No valid neighbour means the motion fails. |

Use `--post-lift-yaw-deg 0` to disable rotation for random or above, or
set a fixed yaw. Both modes support `--post-lift-rise-mm MIN MAX` and
`--post-lift-rotation-candidates N`. See `--help` for clearance and endpoint
tolerances.

The standard lift test must pass before transport is simulated from the
squeeze checkpoint. When transport is enabled, publication also requires
the continuous motion to pass validation. A transport failure ends that
input. Accepted `traj_data` records include `post_lift` and `post_lift_qpos`.
In `succ_traj`, the full state and control tapes include the continuation
starting at `post_lift.start_frame`.

Recovery is a separate branch ending in a verified second lift. It restores
the settled physics state, including neighbouring objects. In fresh planning,
recovery counts remain separate from the original grasp count. Read `regrasp/results.jsonl` in the run
directory for each attempted recovery. Successful `regrasp/rollouts/*.npz`
files contain 300 Hz `states`, `controls`, event indices and target metadata.
Natural recovery also stores the failed command in `regrasp/first_attempt`.
Stream mode archives these files under `--stream-dest` with a unique suffix.
Batch mode writes `regrasp/summary.json`.

To generate squeeze recoveries offline from a fresh S planning run, keep
`options.json`, `results.jsonl` and the accepted trajectories available.
Use the same Dexonomy environment and assets.

```bash
python example_grasp/generate_regrasp.py original-run -o recovery-left --workers 1
```

## Verification status

The CPU test suite for these changes covers the S planner, multi-object
target selection, simulation validation, scheduling and stream archiving.

```bash
python -m unittest tests.s_{saved,clutter,drop,joint_drop,natural,post_lift,retry,trajopt,validation}_test tests.{mixed_parallel,motion_policy,cpu_paths}_test
```

The `--draws` option only affects fresh scene placement and defaults to three.
Tabletop checks covered natural
recovery in a stream and offline squeeze generation from a batch. These are
small functional checks. GPU scheduling, the serial CPU entry and the legacy
cuRobo-only clutter flow remain unverified for these changes.

- Binaries (`*.so`) are not committed. Put the native deps (`sco_cpu.so`, `native_geo.so`, `vamp_g3.so`, mink, ompl, ...) in `<repo>/moplan-deps` (git-ignored; on the dev machine a copy of the former `bodex-ump-deps/moplan-deps`) and put it first on `PYTHONPATH`: `PYTHONPATH=<repo>/moplan-deps:<repo>/src:<repo>/example_grasp:<Dexonomy-private>`.
- `src/curobo/content/assets/object` is a symlink to `Dexonomy-private/assets/object` that is not tracked; create it on a new machine.

- `traj_require_clean` (Dexonomy push gate) now keeps its config default (on), as in the clutter-joint production. Former bodex-ump runs forced it off: pass `--eval-override traj_require_clean=false` (or `G3_EVAL_OVERRIDES=traj_require_clean=false`) to reproduce them.
