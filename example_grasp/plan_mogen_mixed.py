"""Plan G3 approaches with first verified success and at most three S attempts."""

import g3_cli  # noqa: E402  (mode flags -> environment, before g3_side/cpu_g3 read it at import)

g3_cli.apply_early()

import argparse
import json
import multiprocessing as mp
import os
import shutil
import sys
import time
import zlib
from collections import Counter
from concurrent.futures import (
    FIRST_COMPLETED,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    wait,
)
from contextlib import ExitStack
from pathlib import Path
from queue import Queue
from g3_pipeline import BatchQueue, generate_batch

import numpy as np
import torch
import yaml
from cpu_g3 import Failure
from cpu_paths import seed_ompl
from g3_fingers import grasp_collision_enabled
from g3_side import MANIP, SIDE
from g3_s import continuations
from motion_policy import Policy, path_lengths
from plan_mogen_cpu import (
    arm_setup,
    config,
    configure_tables,
    evaluate,
    inputs,
    prepare,
    relative_name,
    trajectory_record,
)
from traj_detour import _fk_wrist, _origins, is_arm_detour

DEFAULT_CONFIG = Path(__file__).with_name("mixed_planning.yaml")


def load_curobo(target, batch_size=1, *, joint=False, table_clearance=0.0):
    # Same trajectory-only mode as Dexonomy's gen_traj.py (no grasp synthesis).
    os.environ["DISABLE_GRASP_SYN"] = "true"
    if not torch.cuda.is_available():
        raise RuntimeError(
            "cuRobo has positive weight but CUDA is unavailable. Use a GPU or set curobo: 0."
        )
    import plan_mogen_dexonomy as gpu

    flag = "--approach-to-grasp" if target == "grasp" else "--no-approach-to-grasp"
    _, plan = gpu.build_planner(gpu.parse_args(["-c", MANIP, flag]),
                                batch_size=batch_size, joint=joint, table_clearance=table_clearance)
    if batch_size > 1:
        return plan

    def generate(item, detour):
        try:
            return plan(item=item, detour_options=detour)
        except gpu.PlanningFailureError as exc:
            raise Failure(str(exc)) from exc

    return generate


def check_lengths(scene, q, policy, attempt):
    if q.ndim != 2 or q.shape[1] != 29 or len(q) < 2 or not np.isfinite(q).all():
        raise Failure("invalid_trajectory")
    # Wrist length is invariant to the constant base and shoulder transform.
    wrist = _fk_wrist(q[:, :7], _origins(SIDE))
    xyz, quat = scene.batch_fk(torch.from_numpy(q))
    lengths = path_lengths(q, 1000 * wrist, 1000 * xyz.numpy(), quat.numpy())
    attempt["lengths"] = lengths
    failed = policy.violations(lengths)
    if failed:
        attempt["over_limit"] = failed
        raise Failure("length")
    if is_arm_detour(q, **policy.detour)[0]:
        raise Failure("detour")


def dispatch(seed, policy, execute):
    attempts = []
    for number, family in enumerate(policy.order(seed), 1):
        method = policy.ompl if family == "ompl" else family
        attempt = {"family": family, "method": method, "number": number}
        attempts.append(attempt)
        t0 = time.perf_counter()
        try:
            execute(attempt)
        except Failure as exc:
            attempt["failure"] = str(exc)
        else:
            break
        finally:
            attempt["seconds"] = time.perf_counter() - t0
    return attempts


def plan_attempt(
    source, seed, attempt, args, policy, gpu, arm, hand_cfg, prepared=None
):
    """Plan and persist a candidate. Only the serial path retains a live scene."""
    start, names, urdf = arm
    method, number = attempt["method"], attempt["number"]
    t0 = time.perf_counter()
    attempt["plan_start"] = t0
    attempt["planner_pid"] = os.getpid()
    try:
        if prepared is None:
            prepared = prepare(
                source,
                None,
                attempt["scene_seed"],
                start,
                hand_cfg,
                names,
                urdf,
                args.draws,
                args.target,
                solve_ik=False,
            )
        record, scene, draw, _ = prepared
        attempt["draw"] = draw
        if method == "curobo":
            data = gpu(record, policy.detour)
            if (
                list(data["joint_names"]) != names
                or data["approach_target"] != args.target
            ):
                raise ValueError("cuRobo target or joint order differs from G3 setup")
        elif getattr(args, "closure", None) == "joint":
            from g3_joint import joint_path
            scene.set_table_clearance(args.table_clearance_mm * 0.001)
            raw, traj, index = joint_path(method, scene, start, seed + number - 1, policy.detour)
            data = trajectory_record(record, raw, traj, index, names, method, args.target)
        else:
            pre, close = scene.endpoints(
                start, np.random.default_rng(seed + number - 1), args.target
            )
            raw, traj, index = scene.plan(
                method, start, pre, close, attempts=1, detour_options=policy.detour
            )
            data = trajectory_record(
                record, raw, traj, index, names, method, args.target, scene.close_info
            )
            if scene.close_info:
                attempt["closure"] = scene.close_info
        save_candidate(source, scene, data, attempt, args, policy)
    except Failure as exc:
        attempt["failure"] = str(exc)
    attempt["plan_seconds"] = time.perf_counter() - t0
    return prepared


def save_candidate(source, scene, data, attempt, args, policy):
    method, number = attempt["method"], attempt["number"]
    check_lengths(scene, data["robot_pose"], policy, attempt)
    if getattr(args, "closure", None) == "joint":
        from g3_joint import check_joint_path
        scene.set_table_clearance(args.table_clearance_mm * 0.001)
        data["table_clearance_mm"] = attempt["table_clearance_mm"] = args.table_clearance_mm
        check_joint_path(scene, data["robot_pose"], attempt)
        data.pop("finger_close_steps", None)
        data["finger_close_profile"] = "joint"
    data.update(planner=method, attempt=number, path_lengths=attempt["lengths"])
    path = (
        args.output / "attempts" / str(number) / "traj_data" / relative_name(source)
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, data)
    attempt["file"] = str(path)


def evaluate_attempt(path, work):
    t0 = time.perf_counter()
    lift = evaluate(path, work)
    return {
        "lift": lift,
        "eval_start": t0,
        "eval_seconds": time.perf_counter() - t0,
        "eval_pid": os.getpid(),
    }


def process(source, args, policy, gpu=None, arm=None, hand_cfg=None, *, pools=None):
    seed = zlib.crc32(str(source).encode(), args.seed)
    rel = relative_name(source)
    row = {"source": str(source), "target": args.target, "seed": seed}
    owner = None
    prepared = None
    first_draw = None

    def execute(attempt):
        nonlocal prepared, first_draw, owner
        number = attempt["number"]
        method = attempt["method"]
        # A retry on another backend must reconstruct the very same scene.
        # Only failed setup or a single-family policy may change the placement.
        reuse = first_draw is not None and len(policy.probabilities) > 1
        attempt["scene_seed"] = seed if reuse else (seed + number - 1) % (2**32)
        if pools is None:
            prepared = plan_attempt(
                source,
                seed,
                attempt,
                args,
                policy,
                gpu,
                arm,
                hand_cfg,
                prepared if reuse else None,
            )
        else:
            # Assign the first stage to an available CPU. Keep this worker's
            # MuJoCo scene alive until evaluation and any retry are complete.
            if owner is None:
                owner = pools["available"].get()
                try:
                    info, record = owner.submit(cpu_stage, source, seed, attempt, False).result()
                finally:
                    pools["available"].put(owner)
            else:
                info, record = owner.submit(cpu_stage, source, seed, attempt, reuse).result()
            attempt.update(info)
            if record is not None:
                meta, data = pools["batches"].submit(record).result()
                attempt.update(meta)
                if isinstance(data, str):
                    attempt["failure"] = data
                else:
                    attempt.update(owner.submit(finish_gpu, source, attempt, data).result())
                attempt["plan_seconds"] = time.perf_counter() - attempt["plan_start"]
        if reuse and attempt.get("draw") != first_draw:
            raise RuntimeError(f"Retry scene differs from the first draw for {source}")
        first_draw = attempt.get("draw")
        if "failure" in attempt:
            raise Failure(attempt["failure"])
        work = args.output / "attempts" / str(number)
        if args.evaluate:
            path = Path(attempt["file"])
            if pools is None:
                info = evaluate_attempt(path, work)
            else:
                info = pools["eval"].submit(evaluate_attempt, path, work).result()
            attempt.update(info)
            if not info["lift"]:
                raise Failure("lift")
        for key in ["traj_data", "succ_traj"] if args.evaluate else ["traj_data"]:
            dest = args.output / key / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(work / key / rel, dest)
        row["file"] = str(args.output / "traj_data" / rel)
        row["selected"] = method

    try:
        row["attempts"] = dispatch(seed, policy, execute)
    finally:
        if owner is not None:
            owner.submit(release_scene, source).result()
    return row


def init_worker(kind, args, policy, devices):
    global _planner
    os.environ["CUDA_VISIBLE_DEVICES"] = devices.get() if kind == "gpu" else ""
    configure_tables()
    torch.set_num_threads(1)
    if kind != "gpu":
        from g3_cache import install
        install(args.table_cache or args.output / ".table-cache")
    if kind != "eval":
        if kind == "cpu":
            seed_ompl(args.seed)
        gpu = load_curobo(
            args.target, args.batch_size, joint=args.closure == "joint",
            table_clearance=args.table_clearance_mm * 0.001,
        ) if kind == "gpu" else None
        _planner = (args, policy, gpu, arm_setup(), config().hand.arm_hand)


_scenes = {}


def release_scene(source):
    _scenes.pop(source, None)


def cpu_stage(source, seed, attempt, reuse):
    args, policy, _, arm, hand = _planner
    t = time.perf_counter()
    attempt.update(plan_start=t, planner_pid=os.getpid(), reused_scene=reuse)
    start, names, urdf = arm
    if not reuse:
        try:
            _scenes[source] = prepare(source, None, attempt["scene_seed"], start, hand,
                                      names, urdf, args.draws, args.target, solve_ik=False)
        except Failure as exc:
            attempt.update(failure=str(exc), plan_seconds=time.perf_counter()-t)
            return attempt, None
    prepared = _scenes[source]
    attempt.update(draw=prepared[2], prep_seconds=time.perf_counter()-t)
    if attempt["method"] == "curobo":
        return attempt, prepared[0]
    plan_attempt(source, seed, attempt, *_planner, prepared=prepared)
    attempt.update(plan_start=t, plan_seconds=time.perf_counter()-t)
    return attempt, None


def gpu_stage(batch_id, items):
    args, policy, gpu, *_ = _planner
    return generate_batch(batch_id, items, gpu, args.batch_size, policy.detour)


def finish_gpu(source, attempt, data):
    args, policy, _, arm, _ = _planner
    if list(data["joint_names"]) != arm[1] or data["approach_target"] != args.target:
        raise ValueError("cuRobo target or joint order differs from G3 setup")
    _, scene, *_ = _scenes[source]
    t = time.perf_counter()
    try:
        save_candidate(source, scene, data, attempt, args, policy)
    except Failure as exc:
        attempt["failure"] = str(exc)
    attempt["post_seconds"] = time.perf_counter()-t
    return attempt


def worker_counts(args, policy):
    enabled = policy.probabilities
    counts = {}
    if "curobo" in enabled:
        counts["gpu"] = args.gpu_workers
    if enabled:
        counts["cpu"] = args.cpu_workers
    if args.evaluate:
        counts["eval"] = args.eval_workers
    if min(counts.values()) < 1:
        raise ValueError("Each enabled stage needs at least one worker")
    return counts


def gpu_assignments(count):
    """Use all selected cards before placing a second worker on any card."""
    n = torch.cuda.device_count()
    if not n:
        raise RuntimeError("cuRobo needs a visible GPU or a zero sampling weight")
    mask = os.environ.get("CUDA_VISIBLE_DEVICES", ",".join(map(str, range(n))))
    ids = [s.strip() for s in mask.split(",")][:n]
    if len(ids) != n or any(not device for device in ids):
        raise RuntimeError("Invalid CUDA_VISIBLE_DEVICES for the visible CUDA devices")
    return [ids[i % n] for i in range(count)]


def parallel_rows(sources, args, policy):
    """Keep both queues fed while bounding outstanding calls on large input lists."""
    counts = worker_counts(args, policy)
    ctx = mp.get_context("spawn")
    devices = None
    if "gpu" in counts:
        devices = ctx.SimpleQueue()
        for device in gpu_assignments(counts["gpu"]):
            devices.put(device)
    # Spawned interpreters inherit these limits before importing BLAS or Torch.
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    # Share the heavy Python imports between CPU workers on large nodes.
    # Only a clean forkserver is used for these workers. GPU workers always
    # spawn independent interpreters and build their own CUDA contexts.
    cpu_ctx = ctx
    if "forkserver" in mp.get_all_start_methods():
        cpu_ctx = mp.get_context("forkserver")
        cpu_ctx.set_forkserver_preload(["plan_mogen_mixed"])
    with ExitStack() as stack:
        pools = {}
        available = pools["available"] = Queue()
        for _ in range(counts["cpu"]):
            available.put(stack.enter_context(ProcessPoolExecutor(
                1, mp_context=cpu_ctx, initializer=init_worker, initargs=("cpu", args, policy, None)
            )))
        for kind, count in counts.items():
            if kind == "cpu":
                continue
            pools[kind] = stack.enter_context(
                ProcessPoolExecutor(
                    count,
                    mp_context=ctx if kind == "gpu" else cpu_ctx,
                    initializer=init_worker,
                    initargs=(kind, args, policy, devices if kind == "gpu" else None),
                )
            )
        # These threads only coordinate a single source's dependent stages.
        # No process worker waits on a future or keeps the GPU during eval.
        if "gpu" in counts:
            batches = pools["batches"] = BatchQueue(pools["gpu"], gpu_stage,
                                                      args.batch_size, args.batch_wait)
            stack.callback(batches.close)
        window = max(4 * sum(counts.values()), min(320, 3 * args.batch_size * counts.get("gpu", 0)))
        drivers = stack.enter_context(ThreadPoolExecutor(window))
        pending = {}
        ready = {}
        submitted = emitted = 0
        while emitted < len(sources):
            while submitted < len(sources) and len(pending) < window:
                future = drivers.submit(
                    process, sources[submitted], args, policy, pools=pools
                )
                pending[future] = submitted
                submitted += 1
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                ready[pending.pop(future)] = future.result()
            while emitted in ready:
                yield ready.pop(emitted)
                emitted += 1


def serial_rows(sources, args, policy):
    seed_ompl(args.seed)
    gpu = load_curobo(
        args.target, joint=args.closure == "joint",
        table_clearance=args.table_clearance_mm * 0.001,
    ) if "curobo" in policy.probabilities else None
    arm = arm_setup()
    hand_cfg = config().hand.arm_hand
    for source in sources:
        yield process(source, args, policy, gpu, arm, hand_cfg)


def summarize(rows):
    out = {
        "inputs": len(rows),
        "accepted": sum("selected" in row for row in rows),
        "selected": Counter(row["selected"] for row in rows if "selected" in row),
    }
    reports = [r["regrasp"] for r in rows if "regrasp" in r]
    if reports:
        out["regrasp"] = continuations.summary(reports)
    names = ["first", "retry"]
    if any(len(r["attempts"]) > 2 for r in rows):
        names.append("third")
    if any("failure" in r for r in rows):
        out["setup_failures"] = Counter(r["failure"] for r in rows if "failure" in r)
    for i, name in enumerate(names):
        attempts = [r["attempts"][i] for r in rows if len(r["attempts"]) > i]
        out[name] = {
            "attempts": len(attempts),
            "accepted": sum("failure" not in a for a in attempts),
            "drawn": Counter(a["method"] for a in attempts),
            "passed": Counter(a["method"] for a in attempts if "failure" not in a),
            "failures": Counter(a["failure"] for a in attempts if "failure" in a),
            "over_limit": Counter(k for a in attempts for k in a.get("over_limit", [])),
        }
    return out


PREP_FAIL = {"start_clearance", "goal_table", "goal_table_clearance", "start_table_clearance"}


class PrepFailCache:
    """(scene, grasp) pairs already proven to fail the geometric prep checks (hand vs surrounding objects / table at the grasp pose:
    start_clearance, goal_table, goal_table_clearance) are cached in <path> (TSV: relative grasp name, failed check, absolute path - a list to review/delete later) and never drawn again.
    Opt-in with --stream-prep-gate (together with --stream-fresh-scan)."""

    def __init__(self, path):
        self.path = Path(path)
        try:
            self.s = {ln.split("\t")[0] for ln in self.path.read_text().splitlines() if ln}
        except OSError:
            self.s = set()
        print(f"[prepcache] loaded {len(self.s)} failed (scene, grasp) pairs", flush=True)
        self.fp = self.path.open("a")

    def __contains__(self, rel):
        return str(rel) in self.s

    def note(self, row):
        if row.get("failure") in PREP_FAIL:
            rel = str(relative_name(Path(row["source"])))
            if rel not in self.s:
                self.s.add(rel)
                print(f"{rel}\t{row['failure']}\t{row['source']}", file=self.fp, flush=True)


def fresh_sources(args):
    """TEMPORARY, opt-in (--stream-fresh-scan): endless source stream over a succ_grasp that is still growing.

    A background thread rescans <succ_grasp> over and over (scene key = the scene directory, its files are the candidate grasps); every
    finished scan replaces the key table, so a grasp that appeared since the last scan is fed as soon as the next scan ends (keys not yet
    fed in the current epoch go first, in random order). One random not-yet-attempted grasp per key and epoch; when every key has been
    fed, a new epoch starts. Skipped like the pass lists: stream_attempted.txt and grasps whose trajectory already exists in <dest>.
    Ends when <root>/STOP exists or after --stream-recycle-seconds."""
    import random
    import threading
    from concurrent.futures import ThreadPoolExecutor

    root, dest = args.stream_succ_grasp, args.stream_dest
    stop, t0 = args.stream_root / "STOP", time.time()
    att = args.stream_root / "stream_attempted.txt"
    attempted = set(att.read_text().split("\n")) if att.exists() else set()
    state = {"keys": None, "gen": 0}

    def over():
        return stop.exists() or time.time() - t0 > args.stream_recycle_seconds

    def names(d):
        try:
            with os.scandir(d) as it:
                return d, [e.name for e in it if e.name.endswith("_grasp.npy")]
        except OSError:
            return d, []

    def sub(p):
        try:
            with os.scandir(p) as it:
                return [e.path for e in it if e.is_dir()]
        except OSError:
            return []

    def scanner():
        while not over():
            level = [str(root)]
            for _ in range(4):   # template / object / scene type / scene
                level = [c for p in level for c in sub(p)]
            keys = {}
            with ThreadPoolExecutor(32) as ex:
                for d, files in ex.map(names, level):
                    if files:
                        keys[d] = files
            state["keys"] = keys
            state["gen"] += 1
            print(f"[fresh] scan {state['gen']}: {len(keys)} scene keys", flush=True)
            end = time.time() + getattr(args, "stream_scan_pause", 30.0)   # do not hammer the file system between scans
            while time.time() < end and not over():
                time.sleep(1)

    threading.Thread(target=scanner, daemon=True).start()
    cache = getattr(args, "_gate", None)
    rng = random.Random()
    done = set()
    while not over():
        while state["keys"] is None and not over():
            time.sleep(5)
        gen = state["gen"]
        keys = state["keys"] or {}
        todo = [k for k in keys if k not in done]
        rng.shuffle(todo)
        fed = 0
        for k in todo:
            if over():
                return
            if state["gen"] != gen:   # a newer scan arrived: recompute the todo list (new keys first)
                break
            done.add(k)
            cands = [f for f in keys[k] if "/".join(Path(k).parts[-4:] + (f,)) not in attempted]
            rng.shuffle(cands)
            for f in cands[:8]:
                source = Path(k) / f
                rel = str(relative_name(source))
                if rel in attempted or (cache is not None and rel in cache) or (dest / rel).exists():
                    continue
                attempted.add(rel)
                fed += 1
                yield source
                break
        else:
            if not todo or fed == 0:   # epoch exhausted without anything new: wait for the next scan
                while state["gen"] == gen and not over():
                    time.sleep(5)
            done.clear()


def stream_sources(args):
    """Persistent mode: one endless, lazily built source stream, so the scheduler window never drains at a chunk end.

    Passes are the same lists the chunked supervisor used (<root>/lists_p<k>, pass 0 may be <root>/lists; missing passes are built with
    build_list.py, the next one in the background). Skipped: chunks finished by an earlier chunked run (runs/<list>_<chunk>/timing.json),
    sources attempted by an earlier stream run (stream_attempted.txt) and sources whose trajectory already exists in the destination.
    Ends when <root>/STOP exists or after --stream-recycle-seconds (the supervisor then restarts the process)."""
    import subprocess

    root, dest, runs = args.stream_root, args.stream_dest, args.stream_root / "runs"
    stop, t0 = root / "STOP", time.time()
    att = root / "stream_attempted.txt"
    attempted = set(att.read_text().split("\n")) if att.exists() else set()
    building = {}

    def list_dir(k):
        d = root / f"lists_p{k}"
        if d.is_dir():
            return d
        if k == 0 and (root / "lists").is_dir():
            return root / "lists"
        return None

    def build(k):
        if k in building or list_dir(k) is not None:
            return
        tmp = root / f"lists_p{k}.building"
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)
        cmd = [sys.executable, str(args.stream_build), str(args.stream_succ_grasp), str(tmp), str(args.stream_chunk), str(k + 1)]
        building[k] = (subprocess.Popen(cmd, stdout=subprocess.DEVNULL), tmp)

    def ready(k):
        build(k)
        if k in building:
            proc, tmp = building.pop(k)
            if proc.wait() != 0:
                raise RuntimeError(f"build_list failed for pass {k}")
            os.rename(tmp, root / f"lists_p{k}")
        return list_dir(k)

    def over():
        return stop.exists() or time.time() - t0 > args.stream_recycle_seconds

    k = args.stream_start_pass
    while not over():
        lists = ready(k)
        build(k + 1)
        for chunk in sorted(lists.glob("chunk_*.txt")):
            if over():
                return
            if (runs / f"{lists.name}_{chunk.stem}" / "timing.json").exists():
                continue
            for line in chunk.read_text().split("\n"):
                if not line.strip():
                    continue
                if over():
                    return
                source = Path(os.path.abspath(line.strip()))
                rel = str(relative_name(source))
                if rel in attempted or (dest / rel).exists():
                    continue
                attempted.add(rel)
                yield source
        k += 1


def main():
    started = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    g3_cli.add_arguments(parser)
    continuations.add_arguments(parser)
    parser.add_argument(
        "input", type=Path, nargs="?", help="Directory, NPY or list. Clutter squeeze and post-lift use saved traj_data / succ_traj pairs."
    )
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--target", choices=["grasp", "pregrasp"])
    parser.add_argument("--closure", choices=["s", "joint", "profile"],
                        help="s (default) optimizes all joints with a soft via, joint and profile select legacy modes")
    parser.add_argument("--table-clearance-mm", type=float,
                        help="Minimum table clearance during joint planning (default 1 mm)")
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--draws", type=int, default=3, help="scene setup limit before planning"
    )
    parser.add_argument(
        "--evaluate", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--mode", choices=("serial", "parallel"), default="parallel")
    parser.add_argument(
        "--cpu-workers", type=int, help="CPU scene owners (default auto for S)"
    )
    parser.add_argument(
        "--gpu-workers",
        type=int,
        help="cuRobo processes (S defaults to one per visible GPU, 0 disables)",
    )
    parser.add_argument(
        "--eval-workers", type=int, help="Independent MuJoCo evaluators"
    )
    parser.add_argument("--batch-size", type=int, help="cuRobo environments per GPU call")
    parser.add_argument("--batch-wait", type=float, help="Seconds until partial batch flush")
    parser.add_argument("--table-cache", type=Path, help="Private directory for shared table assets")
    parser.add_argument("--max-attempts", type=int, choices=(1, 2, 3),
                        help="S planning attempts per grasp, stop on first verified success (default 3)")
    parser.add_argument("--schedule", choices=("auto", "cpu-first", "gpu-first"),
                        help="S planner assignment policy")
    parser.add_argument("--stream-root", type=Path, help="persistent mode: <hand>/mixed dir holding the pass lists (see stream_sources)")
    parser.add_argument("--stream-dest", type=Path, help="persistent mode: traj_data dir the accepted trajectories are written to")
    parser.add_argument("--stream-succ-grasp", type=Path, help="persistent mode: succ_grasp dir the pass lists are built from")
    parser.add_argument("--stream-build", type=Path, help="persistent mode: build_list.py")
    parser.add_argument("--stream-chunk", type=int, default=4000, help="persistent mode: list chunk size of new passes")
    parser.add_argument("--stream-start-pass", type=int, default=0)
    parser.add_argument("--stream-prep-gate", action="store_true",
                        help="TEMPORARY: with --stream-fresh-scan, never draw again a (scene, grasp) that already failed the geometric prep checks (<stream-root>/prep_fail.txt)")
    parser.add_argument("--stream-fresh-scan", action="store_true",
                        help="TEMPORARY: feed from a continuously rescanned, still growing succ_grasp instead of the pass lists (see fresh_sources)")
    parser.add_argument("--stream-recycle-seconds", type=float, default=6 * 3600.0,
                        help="persistent mode: stop feeding after this long so the process restarts and frees leaked memory")
    args = parser.parse_args()
    stream = args.stream_root is not None
    if stream:
        if not (args.stream_dest and args.stream_succ_grasp and args.stream_build):
            parser.error("--stream-root needs --stream-dest, --stream-succ-grasp and --stream-build")
    elif args.input is None:
        parser.error("input is required without --stream-root")
    if args.closure is None:
        args.closure = "profile" if args.target == "pregrasp" else "s"
    continuations.configure(parser, args)
    if args.target is None:
        args.target = "grasp" if args.closure == "s" else "pregrasp"
    if args.closure == "s":
        from g3_s.scheduler import defaults, run as s_rows
        args.max_attempts = args.max_attempts or 3
        args.schedule = args.schedule or "auto"
        if args.table_clearance_mm is None:
            args.table_clearance_mm = 1.0
        try:
            defaults(args)
        except ValueError as exc:
            parser.error(str(exc))
    else:
        if args.max_attempts is not None or args.schedule is not None:
            parser.error("--max-attempts and --schedule require --closure s")
        for key, default in dict(cpu_workers=3, gpu_workers=1, eval_workers=3,
                                 batch_size=1, batch_wait=2.0).items():
            if getattr(args, key) is None:
                setattr(args, key, default)
    if args.batch_size < 1 or not 0 <= args.batch_wait < float("inf"):
        parser.error("batch size must be positive and batch wait finite and nonnegative")
    if args.mode == "serial" and args.batch_size != 1:
        parser.error("Batched planning requires parallel mode")
    if args.closure == "joint" and args.target != "grasp":
        parser.error("--closure joint requires --target grasp")
    if args.table_clearance_mm is None:
        args.table_clearance_mm = 1.0 if args.closure == "joint" else 0.0
    elif args.closure not in ("s", "joint") or not 0 <= args.table_clearance_mm < float("inf"):
        parser.error("--table-clearance-mm requires joint mode and a finite nonnegative value")
    args.open_hand_grasp = args.closure == "profile" and args.target == "grasp" and grasp_collision_enabled()
    if args.draws < 1 or (args.limit is not None and args.limit < 1):
        parser.error("draws and limit must be positive")
    cfg = yaml.safe_load(args.config.read_text())
    policy = Policy(cfg)
    if args.mode == "parallel" and args.closure != "s":
        try:
            worker_counts(args, policy)
        except ValueError as exc:
            parser.error(str(exc))
    if stream:
        args._gate = PrepFailCache(args.stream_root / "prep_fail.txt") if args.stream_prep_gate and args.stream_fresh_scan else None
        sources = fresh_sources(args) if args.stream_fresh_scan else stream_sources(args)
    else:
        if args.use_saved:
            from g3_s.saved import sources as saved_sources
            try:
                paths = [str(p) for p in saved_sources(args.input, args.limit)]
            except (OSError, ValueError) as exc:
                parser.error(str(exc))
        else:
            paths = inputs(args.input, args.limit, args.seed)
        sources = [Path(os.path.abspath(s)) for s in paths]
        if (
            not sources
            or any("\t" in s for s in paths)
            or len(set(map(relative_name, sources))) != len(sources)
        ):
            parser.error("Expected distinct input paths without reference columns")
    configure_tables()
    torch.set_num_threads(1)
    run = parallel_rows if args.mode == "parallel" else serial_rows
    if args.closure == "s":
        run = s_rows
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    if stream:
        # accepted trajectories go straight into the destination (no per-chunk copy); each file is renamed into place when complete
        (args.output / "traj_data").symlink_to(args.stream_dest.resolve())
    else:
        (args.output / "inputs.txt").write_text("".join(f"{s}\n" for s in sources))
    options = {**vars(args), "policy": cfg, "probabilities": policy.probabilities}
    if args.closure == "s":
        options.pop("probabilities")
        options["active_policy_fields"] = ["max_lengths", "detour"]
    (args.output / "options.json").write_text(
        json.dumps(options, indent=2, default=str)
    )
    rows = []
    n_rows = n_acc = 0
    att_fp = (args.stream_root / "stream_attempted.txt").open("a") if stream else None
    gate_saved = time.time()
    with ExitStack() as stack:
        fp = stack.enter_context((args.output / "results.jsonl").open("w"))
        recovery_log = continuations.log(args, stack)
        for row in run(sources, args, policy):
            if stream:
                n_rows += 1
                n_acc += "selected" in row
                print(relative_name(Path(row["source"])), file=att_fp, flush=True)
                if args._gate is not None:
                    args._gate.note(row)
            # perf_counter uses a common monotonic clock across these processes.
            for attempt in row["attempts"]:
                for field in ("plan_start", "eval_start"):
                    if field in attempt:
                        attempt[field] -= started
            continuations.record(row, recovery_log)
            print(json.dumps(row, allow_nan=False), file=fp, flush=True)
            if not stream:
                rows.append(row)
            print(
                n_rows if stream else len(rows),
                [(a["method"], a.get("failure", "pass")) for a in row["attempts"]],
                flush=True,
            )
    if stream:
        seconds = time.perf_counter() - started
        timing = {"wall_seconds": seconds, "inputs": n_rows, "accepted": n_acc, "inputs_per_hour": n_rows * 3600 / seconds,
                  "accepted_per_hour": n_acc * 3600 / seconds, "acceptance_rate": n_acc / max(n_rows, 1)}
        (args.output / "timing_stream.json").write_text(json.dumps(timing, indent=2))
        print(json.dumps(timing))
        return
    summary = summarize(rows)
    if args.regrasp:
        counts = summary.get("regrasp", continuations.summary([]))
        (args.output / "regrasp/summary.json").write_text(json.dumps(counts, indent=2))
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
    seconds = time.perf_counter() - started
    timing = {
        "wall_seconds": seconds,
        "inputs_per_hour": len(rows) * 3600 / seconds,
        "accepted_per_hour": summary["accepted"] * 3600 / seconds,
        "acceptance_rate": summary["accepted"] / len(rows),
    }
    (args.output / "timing.json").write_text(json.dumps(timing, indent=2))
    print(json.dumps({**summary, **timing}))


if __name__ == "__main__":
    main()
